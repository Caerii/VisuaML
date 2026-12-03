"""Compare position-aware sparse transport with versioned cache continuation."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import ARCHIVE, COUNTRY, NOTEBOOK, Site, code_records, generate_batch, prepare
from qwen_attention_write_transfer import context, timed
from qwen_donor_free_attention import readouts, synthesis_cache
from qwen_reversible_attention import CAP, DISTRACTOR, cap_point, norm
from qwen_typed_attention_transfer import CacheSession, as_patch, cache_rows
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import StaleSnapshotError, read_snapshot, write_snapshot


FIELDS = ("conv_states", "recurrent_states", "keys", "values")
BLANK = "blank entry"
REQUESTS = (
    ("same_offset", "", "cotton ribbon", "\nA lantern hung by the door. The evening shift had started."),
    ("shifted_offset", "Registry inspection note.\n", "glass bowl", "\nA small truck idled by the gate."),
    ("longer_shift", "A new report was filed for the evening shift.\n", "paper map",
     "\nA courier knocked twice and waited outside."),
)


def rotate_records(values, records, inv_freq, offset):
    """Translate the rotary coordinates of keys only; values and tail lanes stay fixed."""
    if not offset:
        return values.copy()
    rotated = values.copy()
    angle = np.asarray(inv_freq, dtype=np.float64) * offset
    n = len(angle)
    if not n or n * 2 > rotated.shape[1] or len(records) != len(rotated):
        raise ValueError("Rotary basis and cache record geometry differ.")
    cos, sin = np.cos(angle), np.sin(angle)
    for i, record in enumerate(records):
        if record.fields == ("keys",):
            a, b = values[i, :n], values[i, n:2*n]
            rotated[i, :n] = a * cos - b * sin
            rotated[i, n:2*n] = a * sin + b * cos
    return rotated


def named_tensors(cache):
    return {f"l{i}.{field}": value for i, layer in enumerate(cache.layers) for field in FIELDS
            if (value := getattr(layer, field, None)) is not None}


def snapshot_arrays(cache):
    arrays = {}
    for name, tensor in named_tensors(cache).items():
        value = tensor.detach().cpu().contiguous()
        # Preserve BF16 bits in an accepted snapshot integer representation.
        arrays[name] = value.view(torch.int16).numpy() if value.dtype == torch.bfloat16 else value.numpy()
    return arrays


def restore_arrays(template, arrays):
    targets = named_tensors(template)
    if set(targets) != set(arrays):
        raise ValueError("Snapshot fields differ from the continuation cache.")
    for name, target in targets.items():
        value = torch.from_numpy(arrays[name].copy())
        if target.dtype == torch.bfloat16 and value.dtype == torch.int16:
            value = value.view(torch.bfloat16)
        if value.dtype != target.dtype or value.shape != target.shape:
            raise ValueError(f"Invalid continuation tensor {name}.")
        target.copy_(value)
    return template


def registry_identity(checkpoint, tokenizer, key, revision):
    name_binding = sha256(json.dumps([tokenizer, "notebook", key]).encode()).hexdigest()
    return {"checkpoint_id": checkpoint, "tokenizer_id": name_binding, "request_version": revision}


class Registry:
    """Scope lookup is explicit metadata. The lookup validates the snapshot on read."""

    def __init__(self, checkpoint, tokenizer, root):
        self.checkpoint, self.tokenizer, self.root = checkpoint, tokenizer, root
        self.entries = {}

    def put(self, key, revision, cache, length):
        address = key, revision
        if address in self.entries:
            raise ValueError("A continuation version is immutable.")
        identity = registry_identity(self.checkpoint, self.tokenizer, key, revision)
        file = self.root / f"{sha256(key.encode()).hexdigest()[:16]}-{revision}.vms"
        elapsed = perf_counter()
        payload = snapshot_arrays(cache)
        size = write_snapshot(file, payload, **identity)
        self.entries[address] = file, length
        return {"bytes": size, "seconds": perf_counter() - elapsed,
                "sha256": sha256(file.read_bytes()).hexdigest(), "tensors": len(payload)}

    def get(self, key, revision):
        file, length = self.entries[key, revision]
        arrays, _ = read_snapshot(file, **registry_identity(self.checkpoint, self.tokenizer, key, revision))
        return arrays, length


def restore(exp, arrays, length):
    blank = exp.ids(" text")
    if len(blank) != 1 or length <= 0:
        raise ValueError("Invalid neutral cache template.")
    return restore_arrays(exp.prefill(blank * length), arrays)


def sparse_transport(exp, base, records, case, values):
    session = CacheSession(exp, base, records, case, exp.checkpoint_id)
    clipped = cap_point(values, CAP)
    result = session.apply(as_patch(session.target, clipped))
    return {**result, "norm": norm(clipped), "unclipped_norm": norm(values)}


def fresh_tests(exp, records, item, inv_freq, requests=REQUESTS):
    subject, old, desired = item["fixture"]
    teach = item["case"]
    rows = []
    for label, header, archive, distractor in requests:
        spec = context(exp, (subject, archive, BLANK, desired), header, distractor)
        row = {"context": label}
        rows.append(row)
        if spec is None:
            row["excluded"] = "tokenization"
            continue
        case, _ = spec
        if old in case[0][0] or desired in case[0][0]:
            raise ValueError("A target code is present in the fresh request.")
        offsets = {case[-1][site.region].start - teach[-1][site.region].start for site in records}
        if len(offsets) != 1:
            raise ValueError("The request does not define one aligned record span.")
        shift, = offsets
        row.update(prefix=case[0][0], offset=shift)
        base = exp.prefill(case[1][0])
        row["clean"] = readouts(exp, base, case)
        if row["clean"]["notebook"]["exact"] or not all(row["clean"][k]["exact"] for k in ("archive", "country")):
            row["excluded"] = "fresh_context_baseline"
            continue
        native = np.stack([x.float().cpu().numpy() for x in cache_rows(base, records, case[-1])])
        delta, materialized = item["delta"], item["materialized"]
        row["arms"] = {name: sparse_transport(exp, base, records, case, values) for name, values in (
            ("relative_raw", delta), ("relative_rebased", rotate_records(delta, records, inv_freq, shift)),
            ("absolute_raw", materialized - native),
            ("absolute_rebased", rotate_records(materialized, records, inv_freq, shift) - native),
        )}
        row["arms"]["rebuild"] = timed(exp, lambda: readouts(exp, exp.prefill(case[1][1]), case))
    return rows


def continued_requests(exp, registry, item, wrong, memo):
    subject, old, desired = item["fixture"]
    teach = item["case"]
    result = []
    prompts = (
        ("neutral", "\nA separate request was entered just now.", (NOTEBOOK, ARCHIVE, COUNTRY)),
        ("named", f"\nRegistry follow-up for {subject}.", (NOTEBOOK, ARCHIVE, COUNTRY)),
        ("paraphrase", f"\nPlease check the record for {subject}.", ("\nThe current notebook code is",
                         "\nThe archive code is", "\nThe country is")),
    )
    for name, intro, questions in prompts:
        if old in intro or desired in intro:
            raise ValueError("The continuation prompt leaks a code.")
        row = {"condition": name, "query_intro": intro, "questions": questions, "arms": {}}
        expected = teach[1][1]
        queries = tuple(exp.ids(intro + q) for q in questions)
        case = (*teach[:4], queries, teach[-1])
        for arm, key, revision in (
                ("edited_resume", subject, 1), ("clean_resume", subject, 0),
                ("wrong_record", wrong, 1)):
            lookup = key, revision
            if lookup not in memo:
                start = perf_counter()
                arrays, length = registry.get(key, revision)
                memo[lookup] = (restore(exp, arrays, length), perf_counter() - start)
            base, _ = memo[lookup]
            row["arms"][arm] = timed(exp, lambda: readouts(exp, base, case))
        row["arms"]["rebuild"] = timed(exp, lambda: readouts(exp, exp.prefill(expected), case))
        row["arms"]["text_only"] = timed(exp, lambda: {
            key: generate_batch(exp, q, None, want, 1)[0]
            for key, q, want in zip(("notebook", "archive", "country"), queries,
                                   (teach[2][1], teach[2][0], teach[3]), strict=True)})
        row["external_lookup"] = desired
        result.append(row)
    return result


@torch.no_grad()
def run(args):
    footprint_raw = args.footprint.read_bytes()
    footprint = json.loads(footprint_raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (footprint["checkpoint"], footprint["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint mismatch.")
    teach_record = json.loads(args.teaching.read_bytes())
    sweep = json.loads(args.sweep.read_bytes())
    if sweep["footprint_sha256"] != sha256(footprint_raw).hexdigest():
        raise ValueError("Teaching footprint mismatch.")
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in footprint["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.checkpoint_id = args.checkpoint.name
    registry = Registry(exp.checkpoint_id, tokenizer, args.output_snapshots)
    items = []
    for row in teach_record["rows"]:
        subject = row["subject"]
        if not row["teach"]["committed"]:
            continue
        metadata = next(r for r in sweep["rows"] if r["subject"] == subject)
        fixture = subject, metadata["original"], metadata["requested"]
        teach = prepare(exp, *fixture, DISTRACTOR)
        path = args.sparse_snapshots / f"{subject.lower()}.vms"
        if sha256(path.read_bytes()).hexdigest() != row["snapshot_sha256"]:
            raise ValueError("Sparse patch file digest mismatch.")
        payload, _ = read_snapshot(path, checkpoint_id=exp.checkpoint_id, tokenizer_id=tokenizer, request_version=1)
        original = exp.prefill(teach[1][0])
        edited = synthesis_cache(original, records, teach[-1], torch.tensor(payload["delta"], device=exp.device))
        if not all(r["exact"] for r in readouts(exp, edited, teach).values()):
            raise ValueError("The stored sparse write did not reproduce its teaching outcome.")
        size = len(teach[1][0])
        versions = {0: registry.put(subject, 0, original, size), 1: registry.put(subject, 1, edited, size)}
        items.append({"case": teach, "fixture": fixture, "versions": versions,
                      "delta": payload["delta"], "materialized": payload["materialized"]})
        del original, edited
    if len(items) != 2:
        raise ValueError("The two prespecified teaching keys are required.")
    first, second = [item["fixture"][0] for item in items]
    file, _ = registry.entries[first, 1]
    controls = []
    for key, rev in ((second, 1), (first, 2)):
        try:
            read_snapshot(file, **registry_identity(exp.checkpoint_id, tokenizer, key, rev))
        except StaleSnapshotError:
            controls.append({"requested_key": key, "requested_revision": rev, "rejected": True})
        else:
            raise AssertionError("A wrong cache key or version passed validation.")
    inv_freq = exp.model.model.language_model.rotary_emb.inv_freq.float().cpu().numpy()
    memo = {}
    rows = []
    for item, wrong in zip(items, (second, first), strict=True):
        who = item["fixture"][0]
        rows.append({"subject": who, "versions": item["versions"], "teaching_length": len(item["case"][1][0]),
                     "fresh": fresh_tests(exp, records, item, inv_freq),
                     "continuations": continued_requests(exp, registry, item, wrong, memo)})
        print(who, flush=True)
    return {"checkpoint": exp.checkpoint_id, "tokenizer_sha256": tokenizer, "rotary_width": 2*len(inv_freq),
            "lookup_controls": controls, "restoration_seconds": {f"{key}:{rev}": elapsed
            for (key, rev), (_, elapsed) in memo.items()}, "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "sweep", "teaching", "sparse_snapshots", "output_snapshots", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    args.output_snapshots.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
