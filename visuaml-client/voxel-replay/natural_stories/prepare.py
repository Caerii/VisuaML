"""Audit the corrected source and register RT-blind, matched stimuli."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from wordfreq import zipf_frequency

from .common import (
    CHECKPOINTS,
    CORPUS,
    PER_STORY,
    TAIL,
    WINDOW,
    digest,
    key,
    save,
    snapshot,
)

KEYS = ["item", "zone"]
TRIAL = ["WorkerId", *KEYS, "RT"]
LATE = 230


def reading_times(root, words):
    raw = pd.concat(
        [pd.read_csv(root / f"batch{b}_pro.csv") for b in (1, 2)], ignore_index=True
    )
    raw["raw_trial"] = np.arange(len(raw))
    blank = (raw.item == 3) & (raw.zone == LATE + 1)
    data = raw.loc[~blank].copy()
    data["zone"] -= np.where((data.item == 3) & (data.zone > LATE), 2, 1)
    joined = data.merge(words, on=KEYS, validate="many_to_one", how="left")
    eligible = joined.word.notna() & (joined.correct > 4) & (joined.RT > 0)
    actual = joined[eligible & joined.RT.gt(100) & joined.RT.lt(3000)]
    pinned = pd.read_csv(root / "processed_RTs.tsv", sep="\t", usecols=TRIAL + ["word"])
    sort = TRIAL + ["word"]
    pd.testing.assert_frame_equal(
        actual[sort].sort_values(sort).reset_index(drop=True),
        pinned[sort].sort_values(sort).reset_index(drop=True),
        check_dtype=False,
    )
    counts = {
        "raw": len(raw),
        "blank_story3": int(blank.sum()),
        "not_in_displayed_word_table": int(joined.word.isna().sum()),
        "comprehension_or_nonpositive": int((joined.word.notna() & ~eligible).sum()),
        "trimmed_after_quality": int(eligible.sum() - len(actual)),
        "official_corrected_trials": len(actual),
    }
    out = joined[eligible][TRIAL + ["raw_trial"]].copy()
    exclusions = {
        "story3_blank": raw.loc[blank, "raw_trial"].tolist(),
        "no_displayed_word": joined.loc[joined.word.isna(), "raw_trial"].tolist(),
        "quality_or_nonpositive": joined.loc[
            joined.word.notna() & ~eligible, "raw_trial"
        ].tolist(),
        "primary_rt_bounds": joined.loc[
            eligible & ~(joined.RT.gt(100) & joined.RT.lt(3000)), "raw_trial"
        ].tolist(),
    }
    out["reader"] = pd.factorize(out.pop("WorkerId"))[0]
    return counts, out, exclusions


def sentence_starts(repo):
    tree = (repo / "parses/penn/all-parses-aligned.txt.penn").read_text(encoding="utf8")
    starts = set()
    for sentence in re.split(r"(?m)^\(ROOT\b", tree)[1:]:
        loc = re.search(r"/(\d+)\.(\d+)(?:\.\d+)?(?=\s|\))", sentence)
        if loc:
            starts.add(tuple(map(int, loc.groups())))
    if len(starts) < 200:
        raise ValueError("Natural Stories sentence boundaries did not parse.")
    return starts


def token_windows(words, tokenizer, alias, story):
    text = " ".join(words)
    lengths = np.cumsum([len(w) + 1 for w in words])
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    ids, offsets = encoded.input_ids, encoded.offset_mapping
    ends = [end for _, end in offsets]
    if ends != sorted(ends):
        raise ValueError("Token offsets are not ordered.")
    rows, reasons, excluded = {}, Counter(), {}
    for i, word in enumerate(words):
        stop = int(lengths[i] - 1)
        boundary = stop - len(word) - int(i > 0)
        first = bisect_right(ends, boundary)
        end = bisect_right(ends, stop)
        if first < WINDOW:
            reasons["prefix_too_short"] += 1
            excluded[i + 1] = "prefix_too_short"
            continue
        if (
            end <= first
            or end >= len(ids)
            and stop != len(text)
            or offsets[first][0] < boundary
            or offsets[end - 1][1] != stop
        ):
            reasons["unstable_offset"] += 1
            excluded[i + 1] = "unstable_offset"
            continue
        prefix = tokenizer.encode(
            text[:boundary], add_special_tokens=False, verbose=False
        )
        whole = tokenizer.encode(text[:stop], add_special_tokens=False, verbose=False)
        if prefix != ids[:first] or whole != ids[:end]:
            reasons["unstable_standalone_prefix"] += 1
            excluded[i + 1] = "unstable_standalone_prefix"
            continue
        start = first - WINDOW
        row = {"clean": ids[start:end], "n": end - first, "prefix_token_start": start}
        length = WINDOW - TAIL
        if start >= length:
            donor_start = key("donor", story, i + 1, alias) % (start - length + 1)
            row["donor"] = (
                ids[donor_start : donor_start + length] + ids[first - TAIL : end]
            )
            row["donor_token_start"] = donor_start
            assert (
                len(row["clean"]) == len(row["donor"])
                and row["donor"][-(TAIL + row["n"]) :]
                == row["clean"][-(TAIL + row["n"]) :]
            )
        else:
            reasons["donor_span_too_short"] += 1
            excluded[i + 1] = "donor_span_too_short"
        rows[i + 1] = row
    return rows, reasons, excluded


def features(word):
    return [
        len(word),
        zipf_frequency(word.casefold().strip(".,!?;:\"'“”‘’()"), "en"),
        int(any(c in word for c in '.,!?;:"()')),
    ]


def prepare(repo, output, full=False):
    if (
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        != CORPUS
    ):
        raise ValueError("Unexpected Natural Stories revision.")
    rt_dir = repo / "naturalstories_RTS"
    words = pd.read_csv(rt_dir / "all_stories.tok", sep="\t", keep_default_na=False)
    assert not words.duplicated(KEYS).any()
    starts = sentence_starts(repo)
    tokenizers = {
        a: AutoTokenizer.from_pretrained(snapshot(a), local_files_only=True)
        for a in CHECKPOINTS
    }
    collected, report, exclusions = [], {}, {}
    for story, rows in words.sort_values(KEYS).groupby("item"):
        names = rows.word.tolist()
        assert list(rows.zone) == list(range(1, len(names) + 1))
        split = {a: token_windows(names, t, a, story) for a, t in tokenizers.items()}
        candidate = []
        for zone in range(2, len(names) + 1):
            if all(
                zone in states and "donor" in states[zone] and zone - 1 in states
                for states, _, _ in split.values()
            ):
                candidate.append(zone)
        selected = candidate if full else sorted(
            sorted(candidate, key=lambda z: key("sample", story, z))[:PER_STORY]
        )
        if len(selected) < PER_STORY:
            raise ValueError(f"Too few paired words in story {story}.")
        report[int(story)] = {
            "displayed": len(names),
            "common_eligible": len(candidate),
            "sampled": len(selected),
            "tokenizer_exclusions": {a: dict(v[1]) for a, v in split.items()},
        }
        candidate_set, selected_set = set(candidate), set(selected)
        exclusions[int(story)] = {
            "tokenizer_reasons": {a: rejected for a, (_, _, rejected) in split.items()},
            "common_eligible_not_sampled": sorted(candidate_set - selected_set),
            "no_common_current_and_previous": sorted(
                set(range(1, len(names) + 1)) - candidate_set
            ),
        }
        for zone in selected:
            current, previous = names[zone - 1], names[zone - 2]
            by_model = {}
            for a, (tokens, _, _) in split.items():
                by_model[a] = tokens[zone] | {
                    "previous": tokens[zone - 1]["clean"],
                    "previous_n": tokens[zone - 1]["n"],
                }
                t = tokenizers[a]
                # Keep a private verbatim token-decoded reconstruction for a seam audit.
                by_model[a]["clean_decoded"] = t.decode(
                    tokens[zone]["clean"], clean_up_tokenization_spaces=False
                )
                by_model[a]["donor_decoded"] = t.decode(
                    tokens[zone]["donor"], clean_up_tokenization_spaces=False
                )
            collected.append(
                {
                    "id": f"ns:{story}:{zone}",
                    "story": int(story),
                    "zone": zone,
                    "word": current,
                    "lexical": features(current)
                    + features(previous)
                    + [
                        float(np.log(zone)),
                        int((story, zone) in starts),
                        int((story, zone - 1) in starts),
                    ],
                    "models": by_model,
                }
            )
        print("registered", story, len(candidate), len(selected), flush=True)
    manifest = {
        "corpus": CORPUS,
        "stories": report,
        "rows": collected,
        "source_files": {
            name: digest(rt_dir / name)
            for name in (
                "all_stories.tok",
                "batch1_pro.csv",
                "batch2_pro.csv",
                "processed_RTs.tsv",
            )
        },
        "display_table_sha256": digest(rt_dir / "all_stories.tok"),
        "selection_blind_to_rt": True,
        **({"coverage": "all mutually eligible words"} if full else {}),
    }
    save(output / "manifest.json.gz", manifest)
    counts, trials, trial_exclusions = reading_times(rt_dir, words)
    trial_subset = trials.merge(
        pd.DataFrame(
            [{"item": r["story"], "zone": r["zone"], "id": r["id"]} for r in collected]
        ),
        on=KEYS,
        validate="many_to_one",
    )
    trial_subset[["id", "reader", "RT"]].to_csv(
        output / "private-trials.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    trial_exclusions["not_registered_for_model_scoring"] = sorted(
        set(trials.raw_trial) - set(trial_subset.raw_trial)
    )
    save(
        output / "eligibility-private.json.gz",
        {"stimuli": exclusions, "raw_trial_offsets": trial_exclusions},
    )
    counts["selected_positive_quality_trials"] = len(trial_subset)
    counts["selected_readers"] = int(trial_subset.reader.nunique())
    save(
        output / "alignment.json",
        {
            "stories": report,
            "trials": counts,
            "manifest_sha256": digest(output / "manifest.json.gz"),
            "story3_raw_to_displayed": {
                "230": 229,
                "231": "dropped blank",
                "232": 230,
                "233": 231,
            },
            "sentence_starts": len(starts),
        },
    )
    print(counts, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prepare(args.corpus, args.output, full=args.full)
