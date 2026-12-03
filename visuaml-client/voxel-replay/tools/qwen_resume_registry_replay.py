"""Reopen the continuation registry in a fresh process and restore without a prefill."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import DynamicCache

from qwen_attention_code_edit import Site, code_records, generate_batch
from qwen_donor_free_attention import synthesis_cache
from qwen_portable_cache_address import named_tensors, registry_identity, restore_arrays
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import decode_snapshot


def direct_cache(exp, arrays, length):
    """Initialize the documented native cache layers from their saved tensors."""
    cache = DynamicCache(config=exp.model.config.text_config)
    fields = set()
    for i, layer in enumerate(cache.layers):
        def tensor(field):
            name = f"l{i}.{field}"
            fields.add(name)
            array = torch.from_numpy(arrays[name].copy())
            if array.dtype == torch.int16:
                array = array.view(torch.bfloat16)
            return array.to(exp.device)

        if hasattr(layer, "update_recurrent_state"):
            cache.update_conv_state(tensor("conv_states"), i)
            cache.update_recurrent_state(tensor("recurrent_states"), i)
        else:
            keys, values = tensor("keys"), tensor("values")
            if keys.shape != values.shape or keys.shape[-2] != length:
                raise ValueError("Continuation attention length differs from its version manifest.")
            cache.update(keys, values, i)
    if fields != set(arrays) or cache.get_seq_length() != length:
        raise ValueError("Continuation cache has the wrong layer layout.")
    return cache


def ablate(exp, cache, position, records, length, prompt, wanted):
    """Hold continuation positions fixed while replacing one cache subsystem."""
    neutral = exp.prefill(exp.ids(" text") * length)
    neutral_fields = named_tensors(neutral)
    recurrent_neutral = exp.repeat_cache(cache, 1)
    k_v_neutral = exp.repeat_cache(cache, 1)
    for name, value in named_tensors(recurrent_neutral).items():
        if name.endswith((".conv_states", ".recurrent_states")):
            value.copy_(neutral_fields[name])
    for name, value in named_tensors(k_v_neutral).items():
        if name.endswith((".keys", ".values")):
            value.copy_(neutral_fields[name])
    for site in records:
        attr = site.fields[0]
        offset = position + int(site.region == "second")
        getattr(k_v_neutral.layers[site.layer], attr)[0, site.head, offset].copy_(
            getattr(cache.layers[site.layer], attr)[0, site.head, offset])

    arms = {"edited_cache": cache, "neutral_recurrent_state": recurrent_neutral,
            "neutral_attention_except_edit": k_v_neutral}
    return {key: {label: generate_batch(exp, exp.ids(prompt["query_intro"] + question),
                                       exp.repeat_cache(base, 1), target, 1)[0]
                  for label, question, target in zip(("notebook", "archive", "country"),
                                                   prompt["questions"], wanted, strict=True)}
            for key, base in arms.items()}


@torch.no_grad()
def run(args):
    registry_record = json.loads(args.receipt.read_bytes())
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (registry_record["checkpoint"], registry_record["tokenizer_sha256"]):
        raise ValueError("Continuation manifest belongs to another model.")
    exp = Experiment(args.checkpoint, args.device)
    footprint_raw = args.footprint.read_bytes()
    footprint = json.loads(footprint_raw)
    sweep = json.loads(args.sweep.read_bytes())
    if sweep["footprint_sha256"] != sha256(footprint_raw).hexdigest():
        raise ValueError("Sparse overlay footprint changed.")
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in footprint["selected_before_pruning"])
    records = code_records(sites)
    teaching = {row["subject"]: row for row in json.loads(args.teaching.read_bytes())["rows"]}
    sources = {row["subject"]: row for row in sweep["rows"] if row.get("committed")}
    results = []
    for row in registry_record["rows"]:
        key = row["subject"]
        version = 1
        file = args.registry / f"{sha256(key.encode()).hexdigest()[:16]}-{version}.vms"
        start = perf_counter()
        data = file.read_bytes()
        if sha256(data).hexdigest() != row["versions"][str(version)]["sha256"]:
            raise ValueError("Requested continuation differs from the manifest.")
        arrays, _ = decode_snapshot(data, **registry_identity(args.checkpoint.name, tokenizer, key, version))
        cache = direct_cache(exp, arrays, row["teaching_length"])
        if exp.device.type == "cuda":
            torch.cuda.synchronize()
        restore_seconds = perf_counter() - start

        # Validate initialization against the slow template path once per key.
        neutral = exp.ids(" text")
        template = restore_arrays(exp.prefill(neutral * row["teaching_length"]), arrays)
        expected = named_tensors(template)
        if not all(torch.equal(value, expected[name]) for name, value in named_tensors(cache).items()):
            raise AssertionError("Direct and template restoration differ.")
        start = perf_counter()
        base_file = args.registry / f"{sha256(key.encode()).hexdigest()[:16]}-0.vms"
        base_data = base_file.read_bytes()
        if sha256(base_data).hexdigest() != row["versions"]["0"]["sha256"]:
            raise ValueError("Base version changed.")
        base_arrays, _ = decode_snapshot(base_data, **registry_identity(args.checkpoint.name, tokenizer, key, 0))
        base = direct_cache(exp, base_arrays, row["teaching_length"])
        stored = (args.sparse / f"{key.lower()}.vms").read_bytes()
        if sha256(stored).hexdigest() != teaching[key]["snapshot_sha256"]:
            raise ValueError("Sparse version changed.")
        payload, _ = decode_snapshot(stored, checkpoint_id=args.checkpoint.name, tokenizer_id=tokenizer, request_version=1)
        stem, separator, _ = sources[key]["prefix"].partition("\nNotebook code:")
        if not separator:
            raise ValueError("The checked teaching prefix has no notebook address.")
        position = len(exp.ids(stem + separator))
        spans = {"first": slice(position, position + 1), "second": slice(position + 1, position + 2)}
        overlay = synthesis_cache(base, records, spans, torch.from_numpy(payload["delta"].copy()).to(exp.device))
        expected_tensors = named_tensors(cache)
        if not all(torch.equal(value, expected_tensors[name]) for name, value in named_tensors(overlay).items()):
            raise AssertionError("Sparse-overlay restoration differs from the full edited cache.")
        overlay_seconds = perf_counter() - start
        queries = []
        for q in row["continuations"]:
            current = {}
            for label, question in zip(("notebook", "archive", "country"), q["questions"], strict=True):
                wanted = q["arms"]["edited_resume"]["reads"][label]["tokens"]
                actual = generate_batch(exp, exp.ids(q["query_intro"] + question),
                                        exp.repeat_cache(cache, 1), wanted, 1)[0]
                current[label] = actual["exact"]
            if not all(current.values()):
                raise AssertionError(f"Direct restore drifted on {key} / {q['condition']}.")
            queries.append({"condition": q["condition"], "matches_original_run": current})
        wanted = [exp.ids(" " + source) for source in
                  (sources[key]["requested"], sources[key]["original"], key)]
        ablations = ablate(exp, cache, position, records, row["teaching_length"], row["continuations"][0], wanted)
        results.append({"key": key, "restore_seconds": restore_seconds, "queries": queries,
                        "overlay_restore_seconds_including_bitwise_check": overlay_seconds,
                        "full_edited_bytes": len(data), "shared_base_bytes": len(base_data),
                        "incremental_overlay_bytes": len(stored), "overlay_bitwise_equivalent": True,
                        "neutral_state_ablation": ablations})
        print(key, flush=True)
    return {"checkpoint": args.checkpoint.name, "rows": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "registry", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--footprint", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--teaching", type=Path, required=True)
    parser.add_argument("--sparse", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
