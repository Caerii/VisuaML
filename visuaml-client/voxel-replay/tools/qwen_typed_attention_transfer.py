"""Try teaching-only cache edits in fresh contexts through a typed commit boundary."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, generate_batch, prepare
from qwen_attention_write_transfer import context
from qwen_donor_free_attention import readouts, synthesis_cache
from qwen_reversible_attention import CAP, DISTRACTOR, cap_point, norm, solve_recipient
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import read_snapshot, write_snapshot


CONTEXTS = (
    ("same_offset", "", "clay bowl", "\nA cart rolled past the warehouse. The lights went out."),
    ("shifted_offset", "Warehouse log.\n", "paper hat", "\nThe morning train had already left the station."),
)
PLACEHOLDER = "blank entry"
COMPOSITION_QUERY = "\nFirst word of the notebook code followed by the first word of the archive code:"


@dataclass(frozen=True)
class Target:
    checkpoint: str
    prefix_hash: str
    revision: int
    records: tuple
    width: int
    storage_format: str


@dataclass(frozen=True)
class Patch:
    target: Target
    values: bytes
    value_format: str = "float32-le"


def cache_rows(cache, records, spans):
    return tuple(getattr(cache.layers[site.layer], site.fields[0])[0, site.head, spans[site.region].start]
                 for site in records)


class CacheSession:
    """Own the current cache reference and admit patches against its exact version."""

    def __init__(self, exp, cache, records, case, checkpoint):
        self.exp, self.records, self.case = exp, tuple(records), case
        spans = case[-1]
        slots = tuple((site.layer, site.head, spans[site.region].start, site.fields[0])
                      for site in self.records)
        vectors = cache_rows(cache, self.records, spans)
        width = vectors[0].numel()
        dtype = vectors[0].dtype
        if len(slots) != len(set(slots)) or any(v.shape != (width,) or v.dtype != dtype for v in vectors):
            raise ValueError("Editable cache slots must be distinct, with one common representation.")
        target = Target(checkpoint, sha256(json.dumps(case[1][0]).encode()).hexdigest(),
                        0, slots, width, str(dtype))
        self._active = (cache, target)
        self._lock = Lock()

    def snapshot(self):
        """Read the cache and its revision as one published pair."""
        with self._lock:
            return self._active

    @property
    def cache(self):
        return self.snapshot()[0]

    @property
    def target(self):
        return self.snapshot()[1]

    def apply(self, patch):
        start = perf_counter()
        saved = self.snapshot()
        base, target = saved
        if patch.target != target:
            return {"committed": False, "reason": "target_or_revision", "seconds": perf_counter() - start}
        shape = (len(target.records), target.width)
        if patch.value_format != "float32-le" or len(patch.values) != 4 * shape[0] * shape[1]:
            return {"committed": False, "reason": "format_or_shape", "seconds": perf_counter() - start}
        values = np.frombuffer(patch.values, dtype="<f4").copy().reshape(shape)
        if not np.isfinite(values).all() or norm(values) > CAP + 1e-5:
            return {"committed": False, "reason": "norm_or_nonfinite", "seconds": perf_counter() - start}
        candidate = synthesis_cache(base, self.records, self.case[-1], torch.from_numpy(values).to(self.exp.device))
        score = readouts(self.exp, candidate, self.case)
        verdict = all(score[key]["exact"] for key in ("notebook", "archive", "country"))
        if verdict:
            with self._lock:
                if self._active is not saved:
                    return {"committed": False, "reason": "revision_changed_during_probe",
                            "reads": score, "seconds": perf_counter() - start}
                self._active = (candidate, replace(target, revision=target.revision + 1))
        return {"committed": verdict, "reason": "exact_recall" if verdict else "behavioral_probe",
                "reads": score, "seconds": perf_counter() - start}


def as_patch(target, values):
    return Patch(target, values.astype("<f4", copy=False).tobytes())


def composition(exp, cache, case, desired, archive):
    expected = exp.ids(" " + desired.split()[0] + " " + archive.split()[-1])
    return generate_batch(exp, exp.ids(COMPOSITION_QUERY), exp.repeat_cache(cache, 1), expected, 1)[0]


@torch.no_grad()
def train_output_adapter(exp, base, case):
    """Fit a small output-only adapter from the same teach request and guards."""
    _, _, (archive, desired), country, queries, _ = case
    hidden, labels, margins = [], [], []
    head = exp.model.lm_head

    def capture(_, args):
        hidden.append(args[0][0, -1].detach().float().clone())

    for query, tokens in zip(queries, (desired, archive, country), strict=True):
        cache = exp.repeat_cache(base, 1)
        for token in query[:-1]:
            cache = exp.step([[token]], cache).past_key_values
        previous = query[-1]
        for target in tokens:
            with head.register_forward_pre_hook(capture):
                result = exp.step([[previous]], cache)
            cache, previous = result.past_key_values, target
            output = result.logits[0, -1].float()
            top = output.topk(2).indices
            rival = top[1] if int(top[0]) == target else top[0]
            labels.append(target)
            margins.append(float(output[target] - output[rival]))
    directions = torch.stack(hidden).double()
    columns = sorted(set(desired))
    wanted = torch.zeros((len(hidden), len(columns)), dtype=torch.float64, device=exp.device)
    for i, token in enumerate(labels[:len(desired)]):
        wanted[i, columns.index(token)] = max(0., .5 - margins[i])
    # Ridge regression in the small sample Gram matrix, rather than a vocabulary-sized update.
    gram = directions @ directions.T
    gram.diagonal().add_(gram.diagonal().mean() * 1e-6)
    update = (directions.T @ torch.linalg.solve(gram, wanted)).float()
    return torch.tensor(columns, device=exp.device), update


@contextmanager
def output_adapter(exp, adapter):
    columns, update = adapter

    def adapt(_, inputs, logits):
        correction = (inputs[0].float() @ update).to(logits.dtype)
        return logits.index_add(-1, columns, correction)

    with exp.model.lm_head.register_forward_hook(adapt):
        yield


def transfer(exp, source, learned, saved_vectors, records, fixture, condition, checkpoint, adapter):
    label, header, archive, distractor = condition
    row = {"context": label, "archive": archive}
    subject, old, answer = fixture
    target = context(exp, (subject, archive, PLACEHOLDER, answer), header, distractor)
    if target is None:
        return {**row, "excluded": "tokenization"}
    case, _ = target
    row["prefix"] = case[0][0]
    row["offset_change"] = case[-1]["first"].start - source[-1]["first"].start
    if old in case[0][0] or answer in case[0][0]:
        raise ValueError("Independent context contains the taught code or the original notebook code.")
    if any(exp.ids(text + COMPOSITION_QUERY) != ids + exp.ids(COMPOSITION_QUERY)
           for text, ids in zip(case[0], case[1], strict=True)):
        return {**row, "excluded": "composition_tokenization"}
    with torch.no_grad():
        base = exp.prefill(case[1][0])
    row["clean"] = readouts(exp, base, case)
    if row["clean"]["notebook"]["exact"] or not all(row["clean"][key]["exact"] for key in ("archive", "country")):
        return {**row, "excluded": "fresh_context_baseline"}
    native = np.stack([x.detach().float().cpu().numpy() for x in cache_rows(base, records, case[-1])])
    transport = {"relative": learned, "materialized": cap_point(saved_vectors - native, CAP)}
    row["unclipped_materialized_norm"] = norm(saved_vectors - native)
    row["arms"] = {}
    for name, values in transport.items():
        session = CacheSession(exp, base, records, case, checkpoint)
        record = as_patch(session.target, values)
        row["arms"][name] = session.apply(record)
        row["arms"][name]["dose"] = norm(values)
        row["arms"][name]["revision"] = session.target.revision
        row["arms"][name]["composed"] = composition(exp, session.cache, case, answer, archive)

    with torch.no_grad():
        start = perf_counter()
        rebuilt_cache = exp.prefill(case[1][1])
        row["arms"]["rebuild"] = {"reads": readouts(exp, rebuilt_cache, case),
                                   "composed": composition(exp, rebuilt_cache, case, answer, archive),
                                   "seconds": perf_counter() - start}
        corrected = case[0][0] + f"\nFrom the verified notebook record, the current notebook code is {answer}."
        start = perf_counter()
        retrieval = exp.prefill(exp.ids(corrected))
        row["arms"]["retrieval"] = {"reads": readouts(exp, retrieval, case),
                                     "composed": composition(exp, retrieval, case, answer, archive),
                                     "seconds": perf_counter() - start}
    start = perf_counter()
    with output_adapter(exp, adapter):
        row["arms"]["output_adapter"] = {"reads": readouts(exp, base, case),
                                        "composed": composition(exp, base, case, answer, archive),
                                        "seconds": perf_counter() - start}
    row["symbolic"] = {"exact_lookup": {"notebook": answer, "archive": archive, "country": subject},
                       "composition": answer.split()[0] + " " + archive.split()[-1]}
    return row


def run(args):
    raw = args.footprint.read_bytes()
    footprint = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (footprint["checkpoint"], footprint["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer changed.")
    earlier = json.loads(args.sweep.read_bytes())
    if earlier["footprint_sha256"] != sha256(raw).hexdigest() or earlier["checkpoint"] != args.checkpoint.name:
        raise ValueError("Sweep and transfer identity disagree.")
    if len(earlier["rows"]) != 8:
        raise ValueError("Complete the fixed sweep before choosing transfer cases.")
    selected = [row for row in earlier["rows"] if row.get("committed")][:2]
    answer = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "selection": "first two commits in fixed sweep order", "rows": []}
    if not selected:
        return answer
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in footprint["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim

    for row in selected:
        fixture = row["subject"], row["original"], row["requested"]
        teach = prepare(exp, *fixture, DISTRACTOR)
        with torch.no_grad():
            base = exp.prefill(teach[1][0])
        session = CacheSession(exp, base, records, teach, args.checkpoint.name)
        start = perf_counter()
        values, _, trace = solve_recipient(exp, base, records, teach, np.zeros((len(records), width), np.float32))
        patch = as_patch(session.target, values)
        checks = (
            session.apply(replace(patch, target=replace(patch.target, revision=1))),
            session.apply(replace(patch, target=replace(patch.target, prefix_hash="wrong_request"))),
            session.apply(replace(patch, target=replace(patch.target, storage_format="torch.float16"))),
            session.apply(replace(patch, target=replace(patch.target, records=patch.target.records[::-1]))),
            session.apply(replace(patch, values=patch.values[:-4])),
            session.apply(replace(patch, value_format="float16-le")),
            session.apply(as_patch(session.target, np.full_like(values, np.nan))),
            session.apply(as_patch(session.target, np.full_like(values, CAP))),
        )
        assert all(not a["committed"] for a in checks) and session.cache is base and session.target.revision == 0
        outcome = session.apply(patch)
        again = session.apply(patch) if outcome["committed"] else None
        entry = {"subject": fixture[0], "edit_seconds": perf_counter() - start, "admission_controls": checks,
                 "teach": outcome, "replay_of_same_version": again, "trace": trace, "contexts": []}
        answer["rows"].append(entry)
        if not outcome["committed"]:
            continue
        assert again["reason"] == "target_or_revision"
        vectors = np.stack([x.detach().float().cpu().numpy() for x in cache_rows(session.cache, records, teach[-1])])
        file = args.snapshots / f"{fixture[0].lower()}.vms"
        identity = {"checkpoint_id": args.checkpoint.name, "tokenizer_id": tokenizer, "request_version": 1}
        entry["snapshot_bytes"] = write_snapshot(file, {"delta": values, "materialized": vectors}, **identity)
        entry["snapshot_sha256"] = sha256(file.read_bytes()).hexdigest()
        stored, _ = read_snapshot(file, **identity)
        start = perf_counter()
        adapter = train_output_adapter(exp, base, teach)
        entry["adapter_fit_seconds"] = perf_counter() - start
        entry["adapter_parameter_bytes"] = sum(x.numel() * x.element_size() for x in adapter)
        with output_adapter(exp, adapter):
            entry["adapter_teach"] = readouts(exp, base, teach)
        del session, base, values, vectors
        for condition in CONTEXTS:
            entry["contexts"].append(transfer(exp, teach, stored["delta"], stored["materialized"],
                                              records, fixture, condition, args.checkpoint.name, adapter))
        temporary = args.output.with_suffix(".next.json")
        temporary.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(args.output)
        print(fixture[0], [x.get("arms", {}).get("relative", {}).get("committed") for x in entry["contexts"]], flush=True)
    return answer


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.snapshots.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
