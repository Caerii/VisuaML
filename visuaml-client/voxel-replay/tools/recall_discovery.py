"""Compile paired recall experiments into the existing VisuaML motif index."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from motif_index import MotifIndex, MotifRecord


FAMILY = "verified-recall-evidence"
SIGNATURE = ("cache-state", "proposal", "recipient", "->", "exact-answers")
SOURCES = {
    "factorial": "local-qwen2b-selective-write-factorial-cuda.json",
    "order": "local-qwen2b-distractor-order-cuda.json",
    "verification": "local-qwen2b-verify-recall-swap-cuda.json",
}
BOUNDARY_SOURCES = {
    "boundary-0.8b": "local-qwen3.5-0.8b-base-boundary-bands-cuda.json",
    "boundary-2b": "local-qwen3.5-2b-base-boundary-bands-cuda.json",
}
BOUNDARY_DOSE_SOURCES = {
    "boundary-dose-0.8b": "local-qwen3.5-0.8b-base-boundary-dose-cuda.json",
    "boundary-dose-2b": "local-qwen3.5-2b-base-boundary-dose-cuda.json",
}


@dataclass(frozen=True, slots=True)
class Observation:
    record: MotifRecord
    baseline: str
    joint: bool
    guards_lost: int
    guard_denominator: int
    target_correct: int
    margin_gain: float


def paired(old, new, targets, guards):
    for reads in (old, new):
        for label in (*targets, *guards):
            score = reads[label]
            if type(score["exact"]) is not bool or not isfinite(score["first_margin"]):
                raise ValueError(f"Invalid probe score for {label}")
    guard_denominator = sum(old[label]["exact"] for label in guards)
    lost = sum(old[label]["exact"] and not new[label]["exact"] for label in guards)
    correct = sum(new[label]["exact"] for label in targets)
    return (correct == len(targets) and lost == 0, lost, guard_denominator, correct,
            new[targets[-1]]["first_margin"] - old[targets[-1]]["first_margin"])


def compile_observations(root, *, boundary_bands=False):
    """Parse each receipt once and preserve condition, policy, and baseline scope."""
    rows, digests, exclusions = [], {}, []

    def append(receipt, digest, model, group, condition, entity, policy, baseline, candidate, locator,
               targets=("completion", "question"), guards=("archive", "country"),
               *, control, extra_tags=(), require_guards=False):
        joint, lost, denominator, correct, gain = paired(baseline, candidate, targets, guards)
        if require_guards:
            joint = joint and all(candidate[label]["exact"] for label in guards)
        key = f"{group}:{condition}:{entity}:{policy}"
        tags = (f"checkpoint:{model}", f"study:{group}", f"context:{condition}",
                f"policy:{policy}", f"joint:{str(joint).lower()}", f"guard-loss:{str(bool(lost)).lower()}",
                f"receipt-sha256:{digest}", *extra_tags)
        record = MotifRecord(key, FAMILY, SIGNATURE, ("paired-recall",), tags, f"{receipt}#{locator}")
        rows.append(Observation(record, f"{receipt}#{control}", joint, lost, denominator, correct, gain))

    sources = SOURCES | BOUNDARY_SOURCES | BOUNDARY_DOSE_SOURCES if boundary_bands else SOURCES
    for group, receipt in sources.items():
        raw = (root / receipt).read_bytes()
        digest = digests[receipt] = sha256(raw).hexdigest()
        data = json.loads(raw)
        model = data["checkpoint"]
        if group == "factorial":
            for i, cell in enumerate(data["cells"]):
                condition = "/".join(cell[field] for field in ("cohort", "template", "distractor"))
                for j, row in enumerate(cell["rows"]):
                    if "excluded" in row:
                        exclusions.append({"source": f"{receipt}#/cells/{i}/rows/{j}", "reason": row["excluded"]})
                        continue
                    outputs = row["outputs"]
                    for policy, candidate in outputs.items():
                        if policy != "old":
                            append(receipt, digest, model, group, condition, row["entity"], policy,
                                   outputs["old"], candidate, f"/cells/{i}/rows/{j}/outputs/{policy}",
                                   control=f"/cells/{i}/rows/{j}/outputs/old")
        elif group == "order":
            for context, cases in data["rows"].items():
                for i, row in enumerate(cases):
                    outputs = row["outputs"]
                    for policy, candidate in outputs.items():
                        if policy != "old":
                            append(receipt, digest, model, group, context or "none", row["entity"], policy,
                                   outputs["old"], candidate, f"/rows/{context}/{i}/outputs/{policy}",
                                   control=f"/rows/{context}/{i}/outputs/old")
        elif group in BOUNDARY_SOURCES:
            for i, trial in enumerate(data["results"]):
                if "conditions" not in trial:
                    exclusions.append({"source": f"{receipt}#/results/{i}",
                                       "reason": trial.get("excluded", "canonical controls failed")})
                    continue
                conditions = trial["conditions"]
                reference = next(j for j, arm in enumerate(conditions)
                                 if not arm["attention"] and arm["identity"] == "new" and not arm["bands"])
                control = f"/results/{i}/conditions/{reference}/reads"
                for j, arm in enumerate(conditions):
                    if arm["identity"] != "new" or j == reference:
                        continue
                    policy = "+".join(arm["bands"]) or "none"
                    dose = "half" if arm["attention"] else "zero"
                    for scope, targets, guards in (
                        ("canonical", ("target",), ("archive",)),
                        ("audited", ("target", "audit_target"), ("archive", "audit_archive")),
                    ):
                        if scope == "audited" and not trial["audit_qualified"]:
                            continue
                        append(receipt, digest, model, group, f"{scope}/{dose}", trial["entity"], policy,
                               conditions[reference]["reads"], arm["reads"], f"/results/{i}/conditions/{j}/reads",
                               targets, guards, control=control, require_guards=True,
                               extra_tags=("boundary:post-distractor", f"attention-dose:{dose}",
                                           f"bands:{policy}", "guard-mode:exact",
                                           f"split:{'discovery' if i < 6 else 'heldout'}"))
        elif group in BOUNDARY_DOSE_SOURCES:
            for i, trial in enumerate(data["results"]):
                if "observations" not in trial:
                    exclusions.append({"source": f"{receipt}#/results/{i}",
                                       "reason": trial.get("excluded", "canonical controls failed")})
                    continue
                arms = trial["observations"]
                references = {arm["dose"]: j for j, arm in enumerate(arms) if not arm["restored"]}
                for j, arm in enumerate(arms):
                    if not arm["restored"]:
                        continue
                    dose = arm["dose"]
                    baseline = references[dose]
                    for scope, targets, guards in (
                        ("canonical", ("target",), ("archive",)),
                        ("audited", ("target", "audit_target"), ("archive", "audit_archive")),
                    ):
                        if scope == "audited" and not trial["audit_qualified"]:
                            continue
                        append(receipt, digest, model, group, f"{scope}/{dose}", trial["entity"], data["band"],
                               arms[baseline]["reads"], arm["reads"], f"/results/{i}/observations/{j}/reads",
                               targets, guards, control=f"/results/{i}/observations/{baseline}/reads",
                               require_guards=True, extra_tags=("boundary:post-distractor", f"attention-dose:{dose}",
                                                               f"bands:{data['band']}", "guard-mode:exact", "split:fresh"))
        else:
            for i, row in enumerate(data["results"]):
                for scope, targets, guards in (
                    ("verification", ("completion", "question"), ("archive", "country")),
                    ("heldout", ("notebook_statement", "notebook_question"), ("archive_statement", "country_label")),
                ):
                    outputs = row[scope]
                    for policy, source in (("full", "full"), ("verified", row["selected"])):
                        append(receipt, digest, model, group, scope, row["entity"], policy, outputs["AB"],
                               outputs[source], f"/results/{i}/{scope}/{source}", targets, guards,
                               control=f"/results/{i}/{scope}/AB")
    return rows, digests, exclusions


def load_compiled_index(path):
    """Reload a compiled snapshot without reparsing native receipts."""
    result = json.loads(path.read_bytes())
    if result["format"] != "visuaml-recall-observations-v1":
        raise ValueError("Unsupported recall evidence format.")
    observations = []
    for row in result["observations"]:
        row["record"] = MotifRecord(**row["record"])
        observations.append(Observation(**row))
    index = MotifIndex(row.record for row in observations)
    if index.fingerprint() != result["index_fingerprint"] or summarize(observations) != result["summary"]:
        raise ValueError("Compiled recall evidence does not match its declared index and summary.")
    return index, tuple(observations)


def summarize(rows):
    counts = {}
    for row in rows:
        by_tag = dict(tag.split(":", 1) for tag in row.record.tags)
        group = (by_tag["study"], by_tag["context"], by_tag["policy"])
        entry = counts.setdefault(group, Counter())
        entry.update(n=1, joint=row.joint, target_correct=row.target_correct,
                     guards_lost=row.guards_lost, guard_denominator=row.guard_denominator)
    return [{"study": group[0], "context": group[1], "policy": group[2], **values}
            for group, values in counts.items()]


def benchmark(records, replicas=128, repeats=100,
              selectors=("study:verification", "context:heldout", "policy:verified")):
    """Measure native receipt lookup and a distinctly marked replicated load."""
    large = tuple(replace(row, key=f"{i}:{row.key}") for i in range(replicas) for row in records)
    start = perf_counter()
    index = MotifIndex(large)
    index_build = perf_counter() - start

    def scan():
        return tuple(row for row in large if all(tag in row.tags for tag in selectors))

    def indexed():
        return index.find(family=FAMILY, operation="paired-recall", tags=selectors)

    expected = scan()
    if indexed() != expected or not expected:
        raise RuntimeError("Indexed results differ from independent scan.")

    def time(call):
        start = perf_counter()
        call()
        return perf_counter() - start

    timings = []
    for i in range(repeats):
        if i % 2:
            scan_seconds = time(scan)
            timings.append((time(indexed), scan_seconds))
        else:
            timings.append((time(indexed), time(scan)))
    return {"replicated_records": len(large), "source_records": len(records), "query_hits": len(expected),
            "selector_tags": selectors,
            "build_seconds": index_build, "indexed_median_seconds": median(t[0] for t in timings),
            "scan_median_seconds": median(t[1] for t in timings)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--boundary-bands", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    rows, digests, exclusions = compile_observations(args.evidence_root, boundary_bands=args.boundary_bands)
    records = tuple(row.record for row in rows)
    index = MotifIndex(records)
    ingress_seconds = perf_counter() - start
    result = {"format": "visuaml-recall-observations-v1", "source_sha256": digests, "exclusions": exclusions,
              "index_fingerprint": index.fingerprint(), "ingress_seconds": ingress_seconds,
              "summary": summarize(rows), "observations": [asdict(row) for row in rows]}
    if args.benchmark:
        result["benchmark"] = (benchmark(records, selectors=("study:boundary-0.8b", "split:heldout",
                                                            "guard-mode:exact"))
                               if args.boundary_bands else benchmark(records))
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / args.output.name
        staged.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8")
        _, restored = load_compiled_index(staged)
        if restored != tuple(rows):
            raise RuntimeError("Compiled evidence failed round-trip.")
        staged.replace(args.output)


if __name__ == "__main__":
    main()
