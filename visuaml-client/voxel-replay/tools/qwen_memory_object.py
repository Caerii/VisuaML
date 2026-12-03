"""Build versioned semantic notebook objects and bind them to fresh cache slots."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from qwen_attention_code_edit import Site, code_records
from qwen_reversible_attention import CAP, norm
from qwen_typed_attention_transfer import Target, as_patch
from visuaml.fast_weights.snapshots import decode_snapshot


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class MemoryObject:
    """An external association and an authorized native instantiation contract."""

    entity: str
    field: str
    revision: int
    checkpoint: str
    tokenizer: str
    footprint: str
    target_tokens: tuple[int, ...]
    value: str
    coordinates: tuple[tuple[int, int, str, str], ...]
    width: int
    teach_receipt: str
    teach_patch: str
    dose_cap: float
    protects: tuple[str, ...] = ("archive", "country")
    required_cue: str = "Notebook code:"
    placeholder: str = "blank entry"
    storage_format: str = "torch.bfloat16"

    @property
    def object_id(self):
        return digest(canonical(asdict(self)))


@dataclass(frozen=True)
class Request:
    entity: str
    field: str
    revision: int
    checkpoint: str
    tokenizer: str
    footprint: str
    text: str
    prefix_tokens: tuple[int, ...]
    slot_tokens: tuple[int, ...]
    case: tuple


def address(memory, request):
    """Resolve a trusted single-slot marker to permitted physical records."""
    if (request.entity, request.field, request.revision) != (memory.entity, memory.field, memory.revision):
        raise ValueError("semantic_key_or_version")
    if (request.checkpoint, request.tokenizer, request.footprint) != (memory.checkpoint, memory.tokenizer, memory.footprint):
        raise ValueError("checkpoint_or_provenance")
    case = request.case
    # The normal Qwen tokenizer supplies token IDs and the host compiles this field marker.
    cue = f"\n{memory.required_cue} {memory.placeholder}."
    if request.text.count(cue) != 1 or memory.value in request.text or case[0][0] != request.text:
        raise ValueError("slot_applicability")
    if tuple(case[1][0]) != request.prefix_tokens or tuple(case[2][1]) != memory.target_tokens:
        raise ValueError("token_contract")
    first, second = (case[-1][name].start for name in ("first", "second"))
    if (second != first + 1 or first < 0 or second >= len(request.prefix_tokens)
            or request.prefix_tokens[first:second + 1] != request.slot_tokens):
        raise ValueError("slot_position")
    return tuple((layer, head, case[-1][region].start, field)
                 for layer, head, region, field in memory.coordinates)


def authorized_patch(memory, request, target, offsets):
    locations = address(memory, request)
    if target.records != locations or target.width != memory.width or target.storage_format != memory.storage_format:
        raise ValueError("write_effect_or_tensor_type")
    if target.checkpoint != memory.checkpoint or target.prefix_hash != digest(json.dumps(list(request.prefix_tokens)).encode()):
        raise ValueError("target_provenance")
    if target.revision != 0:
        raise ValueError("stale_cache_revision")
    if offsets.shape != (len(locations), memory.width) or offsets.dtype != np.float32 or not np.isfinite(offsets).all():
        raise ValueError("offset_shape_or_precision")
    if norm(offsets) > memory.dose_cap + 1e-5:
        raise ValueError("write_budget")
    return as_patch(target, offsets)


def compile_objects(footprint_path, teaching_path, sweep_path, factorial_path):
    raw, verification = footprint_path.read_bytes(), teaching_path.read_bytes()
    footprint = json.loads(raw)
    source = json.loads(sweep_path.read_bytes())
    experiment = json.loads(factorial_path.read_bytes())
    footprint_hash = digest(raw)
    if source["footprint_sha256"] != footprint_hash or experiment["footprint_sha256"] != footprint_hash:
        raise ValueError("Footprint provenance changed.")
    keys = {row["subject"]: row for row in source["rows"] if row.get("committed")}
    target_ids = {row["subject"]: tuple(row["target_tokens"]) for row in experiment["rows"] if "target_tokens" in row}
    # Match the native ordering, which groups fields and positions according to code_records.
    sites = tuple(Site(v["layer"], v["head"], v["region"], tuple(v["fields"]))
                  for v in footprint["selected_before_pruning"])
    coordinates = tuple((v.layer, v.head, v.region, v.fields[0]) for v in code_records(sites))
    lessons = json.loads(verification)
    models = (footprint["checkpoint"], footprint["tokenizer_sha256"])
    if models != (lessons["checkpoint"], lessons["tokenizer_sha256"]):
        raise ValueError("Teaching checkpoint and tokenizer differ from the footprint.")
    output = []
    for row in lessons["rows"]:
        who = row["subject"]
        if row["teach"]["committed"] and who in target_ids:
            output.append(MemoryObject(who, "notebook_code", 1, *models, footprint_hash, target_ids[who],
                                       keys[who]["requested"], coordinates, footprint["head_width"],
                                       digest(verification), row["snapshot_sha256"], CAP))
    return output


def verify_attempts(memory, row, tokenizer, teachers):
    """Bind and authorize the exact typed delta previously evaluated by Qwen."""
    prefix = row["prefix"]
    ids = lambda text: tuple(tokenizer.encode(text, add_special_tokens=False))
    stem, separator, _ = prefix.partition(f"\n{memory.required_cue}")
    if not separator:
        raise ValueError("The verified prefix lost its field marker.")
    start = len(ids(stem + separator))
    slot = ids(" " + memory.placeholder)
    tokens = ids(prefix)
    case = ((prefix, prefix), (tokens, tokens), ((), memory.target_tokens), (), (),
            {"first": slice(start, start+1), "second": slice(start+1, start+2)})
    req = Request(memory.entity, memory.field, memory.revision, memory.checkpoint,
                  memory.tokenizer, memory.footprint, prefix, tokens, slot, case)
    coords = address(memory, req)
    target = Target(memory.checkpoint, digest(json.dumps(list(tokens)).encode()), 0,
                    coords, memory.width, memory.storage_format)
    proof = row["teacher"]
    data = (teachers / f"{memory.entity.lower()}-{row['context']}.vms").read_bytes()
    if digest(data) != proof["sha256"]:
        raise ValueError("The context-specific teacher tensor changed.")
    binding = digest(json.dumps([memory.tokenizer, memory.entity, row["context"], list(tokens)]).encode())
    arrays, _ = decode_snapshot(data, checkpoint_id=memory.checkpoint, tokenizer_id=binding, request_version=1)
    offsets = arrays["delta"]
    allowed = authorized_patch(memory, req, target, offsets)
    bad_requests = (replace(req, entity="unrelated"), replace(req, revision=0), replace(req, checkpoint="foreign"),
                    replace(req, slot_tokens=(3, 3)))
    bad_targets = (replace(target, records=coords[::-1]), replace(target, revision=1))
    bad_arguments = [(x, target, offsets) for x in bad_requests]
    bad_arguments.extend((req, x, offsets) for x in bad_targets)
    bad_arguments.append((req, target, np.full_like(offsets, memory.dose_cap)))
    errors = []
    for args in bad_arguments:
        try:
            authorized_patch(memory, *args)
        except ValueError as exc:
            errors.append(str(exc))
        else:
            raise AssertionError("A malformed semantic request was admitted.")
    accepted = row["arms"]["recomputed_key_recomputed_value"]["committed"]
    if accepted != bool(arrays["joint_verified"][0]):
        raise ValueError("Native effect-verification label changed.")
    return {"context": row["context"], "physical_coordinates": coords, "rejected_controls": errors,
            "patch_sha256": digest(allowed.values), "native_receipt_commit": accepted}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "teaching", "sweep", "factorial", "teachers", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    objects = compile_objects(args.footprint, args.teaching, args.sweep, args.factorial)
    observed = json.loads(args.factorial.read_bytes())
    tokenizer_hash = digest((args.checkpoint / "tokenizer.json").read_bytes())
    if any(obj.checkpoint != args.checkpoint.name or obj.tokenizer != tokenizer_hash for obj in objects):
        raise ValueError("The resolver tokenizer or checkpoint differs from the objects.")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    entries = []
    for obj in objects:
        receipts = [verify_attempts(obj, row, tokenizer, args.teachers) for row in observed["rows"]
                    if row["subject"] == obj.entity and "arms" in row]
        entries.append({"object": asdict(obj), "id": obj.object_id, "binding_checks": receipts})
    args.output.write_text(json.dumps({"objects": entries}, indent=2, allow_nan=False) + "\n", encoding="utf8")
