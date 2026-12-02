"""Transfer a Natural Stories intervention to Provo and Pereira."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha1
from pathlib import Path
import re
from time import perf_counter

from netCDF4 import Dataset
import numpy as np
import pandas as pd
from scipy.stats import t
import torch
from transformers import AutoTokenizer

from .alignment_impact import compare
from .backend import Backend
from .common import CHECKPOINTS, TAIL, WINDOW, digest, key, read, save, snapshot
from .predict import basis, match, params
from .prepare import features

PROVO_EYES = "38aedcb29bc9171009916eb2bcc2375729f104a2a1005c64a563da94b611b9e7"
PROVO_NORMS = "965fb72eab55f51e08fc1b5622638b85b1085976ff513e2a7bee4adbbd4e6489"
PEREIRA = "f8434b4022f5b2c862f0ff2854d5b3f5f2a7fb96"
CONTROL_DRAWS = 16
ARMS = ("clean", "full", "output", "structured", "isotropic")


def surface(word):
    return re.sub(r"^\W+|\W+$", "", str(word).casefold())


def encode_pair(tokenizer, prefix, target):
    context = tokenizer.encode(prefix, add_special_tokens=False)
    complete = tokenizer.encode(prefix + " " + target, add_special_tokens=False)
    if complete[: len(context)] != context or len(complete) <= len(context):
        return None
    if len(context) < 4:
        return None
    return context[-WINDOW:], complete[len(context) :]


def provo(root, tokenizer):
    eye, norms = root / "provo-eye.csv", root / "provo-norms.csv"
    if (digest(eye), digest(norms)) != (PROVO_EYES, PROVO_NORMS):
        raise ValueError("Provo source checksum mismatch")
    n = pd.read_csv(norms, encoding="latin1")
    e = pd.read_csv(
        eye,
        encoding="latin1",
        usecols=[
            "Text_ID",
            "Word_Number",
            "Word_Unique_ID",
            "Word",
            "IA_LABEL",
            "Participant_ID",
            "IA_FIRST_RUN_DWELL_TIME",
        ],
    ).rename(
        columns={"Text_ID": "story", "Word_Number": "zone", "Participant_ID": "reader"}
    )
    expected = n[["Text_ID", "Word_Number", "Word_Unique_ID", "Word"]].drop_duplicates()
    expected = expected.rename(columns={"Text_ID": "story", "Word_Number": "zone"})
    conflicts = expected.duplicated(["story", "zone"], keep=False)
    excluded_keys = set(
        expected.loc[conflicts, ["story", "zone"]].itertuples(index=False, name=None)
    )
    expected = expected[~conflicts]
    # Trust canonical norm ID and surface word together, then require a unique trial.
    joined = e.merge(
        expected, on=["story", "zone", "Word_Unique_ID", "Word"], validate="many_to_one"
    )
    norm_key_matches = len(joined)
    aligned_label = joined.Word.map(surface) == joined.IA_LABEL.map(surface)
    joined = joined[aligned_label]
    keys = ["story", "zone", "reader"]
    ambiguous = joined.duplicated(keys, keep=False)
    joined = joined[~ambiguous].copy()
    joined["gaze"] = pd.to_numeric(joined.IA_FIRST_RUN_DWELL_TIME, errors="coerce")
    trials = joined[joined.gaze.between(80, 2000, inclusive="both")]
    rows = []
    invalid = 0
    ambiguous_passages = 0
    for story, data in n.groupby("Text_ID"):
        texts = data.Text.unique()
        if len(texts) != 1:
            ambiguous_passages += 1
            continue
        word_rows = data.drop_duplicates("Word_Number").set_index("Word_Number")
        matches = list(re.finditer(r"\S+", texts[0]))
        for zone in sorted(word_rows.index):
            if zone < 3 or zone > len(matches) or (story, zone) in excluded_keys:
                continue
            current, previous = matches[zone - 1], matches[zone - 2]
            word = str(word_rows.loc[zone, "Word"])
            if surface(current.group()) != surface(word):
                invalid += 1
                continue
            pair = encode_pair(
                tokenizer, texts[0][: current.start()].rstrip(), current.group()
            )
            lag = encode_pair(
                tokenizer, texts[0][: previous.start()].rstrip(), previous.group()
            )
            if pair is None or lag is None or len(pair[0]) <= TAIL:
                continue
            rows.append(
                {
                    "id": f"provo:{story}:{zone}",
                    "story": int(story),
                    "zone": int(zone),
                    "pair": pair,
                    "lag": lag,
                    "lexical": features(current.group())
                    + features(previous.group())
                    + [
                        np.log(zone),
                        int(word_rows.loc[zone, "Word_In_Sentence_Number"] == 1),
                    ],
                }
            )
    return (
        rows,
        trials[["story", "zone", "reader", "gaze"]],
        {
            "source_trials": len(e),
            "norm_key_matches": norm_key_matches,
            "conflicting_norm_positions": len(excluded_keys),
            "ambiguous_passages_excluded": ambiguous_passages,
            "fixation_label_mismatches": int((~aligned_label).sum()),
            "ambiguous_trials_excluded": int(ambiguous.sum()),
            "text_word_mismatches": invalid,
            "source_sha256": [PROVO_EYES, PROVO_NORMS],
        },
    )


def pereira(root, tokenizer):
    file = root / "pereira.nc"
    if sha1(file.read_bytes()).hexdigest() != PEREIRA:
        raise ValueError("Pereira source checksum mismatch")
    with Dataset(file) as data:
        ix = np.where(np.asarray(data["experiment"][:]) == "243sentences")[0]
        responses = data["data"][ix].filled(np.nan)
        subjects = np.asarray(data["subject"][:])
        stories, stimuli, labels = (
            np.asarray(data[k][ix]) for k in ("story", "stimulus", "stimulus_id")
        )
    if len(ix) != 243 or len(set(labels)) != 243:
        raise ValueError("Pereira experiment IDs invalid")
    rows = []
    for i, (story, text) in enumerate(zip(stories, stimuli, strict=True)):
        prefix, _, target = text.strip().rpartition(" ")
        pair = encode_pair(tokenizer, prefix, target)
        if pair is not None:
            words = text.split()
            rows.append(
                {
                    "id": f"pereira:{labels[i]}",
                    "story": str(story),
                    "pair": pair,
                    "source_index": i,
                    "lexical": [
                        len(words),
                        len(text),
                        np.mean([features(w)[1] for w in words]),
                        *features(target),
                    ],
                }
            )
    return rows, responses, subjects


@torch.no_grad()
def infer(model, rows, source, d, axes, limit):
    u, v = (axis.to(model.device) for axis in axes)
    projection = torch.linalg.qr(
        torch.randn(
            model.head.shape[1], 32, generator=torch.Generator().manual_seed(781)
        )
    ).Q.to(model.device)
    donor_bank = [r["models"][model.alias]["donor"][: WINDOW - TAIL] for r in source]
    groups = defaultdict(list)
    for row in rows:
        context, target = row["pair"]
        groups[len(context), len(target)].append(row)
    predictions = {}
    for (length, n), group in groups.items():
        for start in range(0, len(group), limit):
            slab = group[start : start + limit]
            c = model.tensor([r["pair"][0] + r["pair"][1] for r in slab])
            tail = TAIL if "lag" in slab[0] else min(3, length - 1)
            alt = [
                donor_bank[key("external-donor", r["id"]) % len(source)][
                    : length - tail
                ]
                + r["pair"][0][-tail:]
                + r["pair"][1]
                for r in slab
            ]
            assert all(len(ids) == length + n for ids in alt)
            tape, _ = model.capture(c, n, length - 1)
            donor, _ = model.capture(model.tensor(alt), n, length - 1)
            difference = donor.hidden[:, length - 1] - tape.hidden[:, length - 1]
            dose = ((difference @ u) @ u.T).norm(dim=-1)
            out, valid = match((difference @ v) @ v.T, dose)
            edits = {
                "clean": [None],
                "full": [difference],
                "output": [out],
                "structured": [],
                "isotropic": [],
            }
            for draw in range(CONTROL_DRAWS):
                index = [
                    key("external-structured", r["id"], draw) % len(source)
                    for r in slab
                ]
                structured, ok = match(d[index].to(model.device), dose)
                valid &= ok
                random = torch.stack(
                    [
                        torch.randn(
                            d.shape[1],
                            generator=torch.Generator().manual_seed(
                                key("external-iso", r["id"], draw)
                            ),
                        )
                        for r in slab
                    ]
                )
                isotropic, ok = match(random.to(model.device), dose)
                valid &= ok
                edits["structured"].append(structured)
                edits["isotropic"].append(isotropic)
            bits, latents = {}, {}
            for arm, changes in edits.items():
                ss, hh = [], []
                for change in changes:
                    states = tape.states(change)
                    lp = model.logp(states[:, length - 1 : length - 1 + n])
                    ss.append(model.nll(lp, c[:, length:]).sum(-1))
                    hh.append(states[:, -1] @ projection)
                bits[arm] = torch.stack(ss, -1).cpu().numpy()
                latents[arm] = torch.stack(hh, 1).cpu().numpy()
            donor_bits = (
                model.nll(model.logp(donor.terminal()), c[:, length:]).sum(-1).tolist()
            )
            for i, r in enumerate(slab):
                if valid[i]:
                    predictions[r["id"]] = {
                        "bits": {k: v[i] for k, v in bits.items()},
                        "hidden": {k: v[i] for k, v in latents.items()},
                        "donor_bits": donor_bits[i],
                    }
    return predictions


@torch.no_grad()
def lag_bits(model, rows):
    groups = defaultdict(list)
    for row in rows:
        prefix, target = row["lag"]
        groups[len(prefix), len(target)].append((row["id"], prefix + target))
    values = {}
    for (length, n), items in groups.items():
        for i in range(0, len(items), 32):
            slab = items[i : i + 32]
            ids = model.tensor([v for _, v in slab])
            result = model.model(**model.encoding(ids)).last_hidden_state
            bits = model.nll(
                model.logp(result[:, length - 1 : length - 1 + n]), ids[:, length:]
            )
            values.update(zip((k for k, _ in slab), bits.sum(-1).tolist(), strict=True))
    return values


def ci(values):
    values = np.asarray(values)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Finite paired units required")
    m = float(values.mean())
    e = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": m, "ci95": [m - e, m + e], "units": len(values)}


def contrasts(costs, metric):
    rows = list(costs.values())
    return {
        f"{a}_minus_{b}_{metric}": ci([row[a] - row[b] for row in rows])
        for a, b in (
            ("lexical", "clean"),
            ("full", "clean"),
            ("output", "clean"),
            ("output", "structured"),
            ("output", "isotropic"),
        )
    }


def computational(rows, native):
    groups = defaultdict(list)
    for r in rows:
        value = native[r["id"]]
        groups[r["story"]].append(
            [
                value["donor_bits"] - value["bits"]["clean"][0],
                *[
                    float(
                        np.mean(value["bits"]["output"]) - np.mean(value["bits"][arm])
                    )
                    for arm in ("clean", "structured", "isotropic")
                ],
            ]
        )
    summary = np.array([np.mean(group, axis=0) for group in groups.values()])
    return {
        name: ci(summary[:, i])
        for i, name in enumerate(
            (
                "donor_minus_clean",
                "output_minus_clean",
                "output_minus_structured",
                "output_minus_isotropic",
            )
        )
    }


def eye_score(rows, trials, native, lag):
    loc = pd.DataFrame(
        [{"story": r["story"], "zone": r["zone"], "row": i} for i, r in enumerate(rows)]
    )
    matched = trials.merge(
        loc, on=["story", "zone"], validate="many_to_one"
    ).reset_index(drop=True)
    x = np.array(
        [
            r["lexical"] + [native[r["id"]]["bits"]["clean"][0], lag[r["id"]]]
            for r in rows
        ]
    )
    readers = pd.factorize(matched.reader)[0]
    y = np.log(matched.gaze.to_numpy())
    index = matched.row.to_numpy()
    parts, reader_parts = {}, {}
    from .score import crossfit

    for held in sorted(matched.story.unique()):
        test = matched.story.to_numpy() == held
        train = ~test
        counts = matched.loc[train, "story"].value_counts()
        weights = matched.loc[train, "story"].map(1 / counts).to_numpy()
        costs = {}
        for label, columns in (("lexical", x[:, :-2]), ("clean", x)):
            b, u, pop = crossfit(
                columns[index[train]], y[train], readers[train], weights
            )
            fit = (
                columns[index[test]] @ b
                + np.r_[u, pop][np.minimum(readers[test], len(u))]
            )
            costs[label] = (fit - y[test]) ** 2
        for arm in ARMS[1:]:
            bits = np.stack([native[r["id"]]["bits"][arm] for r in rows])[index[test]]
            delta = (bits - x[index[test], -2, None]) * b[-2]
            costs[arm] = np.mean((fit[:, None] + delta - y[test, None]) ** 2, axis=1)
        parts[int(held)] = {k: float(v.mean()) for k, v in costs.items()}
        counts = np.bincount(readers[test], minlength=len(set(readers)))
        reader_parts[int(held)] = (
            counts,
            {
                k: np.bincount(readers[test], weights=v, minlength=len(counts))
                for k, v in costs.items()
            },
        )
    rng = np.random.default_rng(1897)
    n = len(set(readers))
    a = [("lexical", "clean"), ("output", "structured"), ("output", "isotropic")]
    boot = []
    for _ in range(2000):
        weights = rng.multinomial(n, np.full(n, 1 / n))
        sample = rng.choice(list(parts), size=len(parts))
        boot.append(
            np.mean(
                [
                    [
                        (reader_parts[h][1][i] - reader_parts[h][1][j])
                        @ weights
                        / (reader_parts[h][0] @ weights)
                        for i, j in a
                    ]
                    for h in sample
                ],
                axis=0,
            )
        )
    lexical_sensitivity = compare(
        matched,
        x[index],
        ("gaze",),
        {"lexical": list(range(x.shape[1] - 2)), "both": list(range(x.shape[1]))},
    )
    assert all(
        np.isclose(lexical_sensitivity[h]["gaze/both"], parts[h]["clean"])
        for h in parts
    )
    return {
        "trials": len(matched),
        "readers": n,
        "word_ids": int(matched.row.nunique()),
        "held_out_text_mse": parts,
        "contrasts": contrasts(parts, "mse"),
        "joint_text_reader_bootstrap_ci95": {
            f"{i}_minus_{j}": bounds.tolist()
            for (i, j), bounds in zip(
                a, np.quantile(boot, [0.025, 0.975], axis=0).T, strict=True
            )
        },
    }


def neural_score(rows, native, responses, subjects):
    y = responses[[r["source_index"] for r in rows]]
    complete = np.isfinite(y).all(axis=0)
    y, subjects = y[:, complete], subjects[complete]
    if not y.shape[1]:
        raise ValueError("No complete fMRI voxels after alignment")
    story = np.array([r["story"] for r in rows])
    x = np.array([r["lexical"] + [native[r["id"]]["bits"]["clean"][0]] for r in rows])
    h = {arm: np.stack([native[r["id"]]["hidden"][arm] for r in rows]) for arm in ARMS}
    parts, by_subject = {}, defaultdict(list)
    for held in sorted(set(story)):
        test = story == held
        train = ~test
        centered = y[train].mean(axis=0)
        z = y[train] - centered
        denom = ((y[test] - centered) ** 2).sum(axis=0)
        costs = {}
        for label, values in (
            ("lexical", x),
            ("clean", np.column_stack((x, h["clean"][:, 0]))),
        ):
            mean = values[train].mean(axis=0)
            sd = np.maximum(values[train].std(axis=0), 1e-6)
            train_x = (values[train] - mean) / sd
            b = np.linalg.solve(
                train_x.T @ train_x + np.eye(train_x.shape[1]) * 32, train_x.T @ z
            )
            pred = (values[test] - mean) / sd @ b + centered
            costs[label] = ((pred - y[test]) ** 2).sum(axis=0)
        for arm in ARMS[1:]:
            delta = (h[arm][test] - h["clean"][test]) / sd[-32:] @ b[-32:]
            costs[arm] = (
                ((pred[:, None, :] + delta - y[test, None, :]) ** 2)
                .mean(axis=1)
                .sum(axis=0)
            )
        for subject in sorted(set(subjects)):
            mask = subjects == subject
            by_subject[subject].append(
                {k: float(v[mask].sum() / denom[mask].sum()) for k, v in costs.items()}
            )
        parts[held] = {
            k: float(np.mean([v[-1][k] for v in by_subject.values()])) for k in costs
        }
    subject_means = {
        str(i): {k: float(np.mean([row[k] for row in vals])) for k in vals[0]}
        for i, vals in enumerate(by_subject.values())
    }
    return {
        "complete_voxels": int(complete.sum()),
        "participants": len(by_subject),
        "sentences": len(rows),
        "held_out_stories": len(parts),
        "held_out_story_normalized_sse": parts,
        "participant_normalized_sse": subject_means,
        "story_contrasts": contrasts(parts, "normalized_sse"),
        "participant_contrasts": contrasts(subject_means, "normalized_sse"),
    }


def run(root, pilot, alias, output, device):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(snapshot(alias), local_files_only=True)
    source = read(pilot / "manifest.json.gz")["rows"]
    eye, trials, alignment = provo(root, tokenizer)
    neural, responses, subjects = pereira(root, tokenizer)
    start = perf_counter()
    model = Backend(alias, device)
    d, g = params(model, source, alias, 24)
    u, v, fit = basis(d, g, torch.tensor([r["story"] for r in source]), -1)
    p = infer(model, eye, source, d, (u, v), 24)
    q = infer(model, neural, source, d, (u, v), 24)
    eye, neural = (
        [r for r in rows if r["id"] in native]
        for rows, native in ((eye, p), (neural, q))
    )
    lag = lag_bits(model, eye)
    result = {
        "checkpoint": CHECKPOINTS[alias],
        "source_manifest_sha256": digest(pilot / "manifest.json.gz"),
        "basis": fit,
        "control_draws": CONTROL_DRAWS,
        "seconds": perf_counter() - start,
        "provo": {
            "alignment": alignment,
            "native": computational(eye, p),
            "behavior": eye_score(eye, trials, p, lag),
        },
        "pereira": {
            "assembly_sha1": PEREIRA,
            "native": computational(neural, q),
            "encoding": neural_score(neural, q, responses, subjects),
        },
    }
    save(output, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("data", "pilot", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--alias", choices=CHECKPOINTS, default="gpt2")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.data, args.pilot, args.alias, args.output, args.device)
