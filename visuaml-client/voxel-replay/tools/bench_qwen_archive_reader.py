"""Test whether the localized reader mediates archive conflict in the write response."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen_archive_factorial import PROBE_STEP, patch, prepare, reading_geometry
from bench_qwen_recall_query_gate import HEAD, LAYER, NEIGHBOR
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import linear_guard_limit


CLAMPS = {"reader_query": (HEAD, (0,)), "reader_gate": (HEAD, (1,)),
          "reader_joint": (HEAD, (0, 1)), "neighbor_joint": (NEIGHBOR, (0, 1))}


def clamp_responses(exp, cache, cue, gold, rival):
    batch_size = cache.layers[LAYER].keys.shape[0]
    attn = exp.layers[LAYER].self_attn
    prefix = exp.replay(cue[:-1], exp.repeat_cache(cache, 1), batch_size).past_key_values
    reference = None

    def final_step(name, site=None):
        def intercept(module, args, output):
            nonlocal reference
            projection = output.reshape(*output.shape[:-1], -1, 2, attn.head_dim)
            if site is None:
                reference = projection[0, -1].clone()
                return
            head, parts = site
            changed = projection.clone()
            for part in parts:
                changed[:, -1, head, part] = reference[head, part]
            return changed.reshape_as(output)

        handle = attn.q_proj.register_forward_hook(intercept)
        try:
            out = exp.step([[cue[-1]]] * batch_size, exp.repeat_cache(prefix, 1))
        finally:
            handle.remove()
        origin, rows = reading_geometry(out.logits[:, -1], gold, (rival,))
        if reference is None:
            raise RuntimeError(f"Reader projection was not reached for {name}.")
        return float(origin[0]), rows[0]

    baseline = final_step("baseline")
    return dict(baseline=baseline, **{name: final_step(name, site) for name, site in CLAMPS.items()})


def measure(exp, layers, distractor, wordings, entity, old, new, condition):
    if "geometry" not in condition:
        return {"excluded": condition["excluded"]}
    case = prepare(exp, entity, old, new, distractor, archive=condition["archive"])
    _, inputs, _, _, _, spans = case
    base, donor = (exp.prefill(tokens) for tokens in inputs)
    window = slice(spans["code"].start, spans["distractor"].start)
    raw = cache_matrix(base, layers, window).cpu().double()
    delta = (cache_matrix(donor, layers, window).cpu().double() - raw).flatten(1)
    left, singular, right = torch.linalg.svd(delta, full_matrices=False)
    radius = singular[:2].norm()
    offsets = PROBE_STEP * torch.eye(4, dtype=left.dtype)
    coordinates = torch.cat((torch.zeros_like(offsets[:1]), offsets, -offsets))
    writes = [radius * (left[:, :2] @ matrix @ right[:2]) for matrix in coordinates.reshape(-1, 2, 2)]
    cache = patch(exp, base, raw, layers, window, writes)
    frozen = condition["geometry"]["frozen"]
    responses = {name: clamp_responses(exp, cache, exp.ids(wordings[name]), condition["answers"][name][0], rival)
                 for name, rival in zip(("target", "archive"), frozen["rivals"], strict=True)}
    for name in ("target", "archive"):
        # Abort if this run is not reproducing the native reference.
        margin, row = responses[name]["baseline"]
        if abs(margin - frozen[f"baseline_{name}_pair"]) > 1e-8:
            raise RuntimeError(f"Baseline margin differs for {entity}/{name}.")
        np.testing.assert_allclose(row, frozen[name], rtol=0., atol=1e-8)
    result = {}
    for arm in ("baseline", *CLAMPS):
        tm, target = responses["target"][arm]
        gm, guard = responses["archive"][arm]
        shift = [tm - responses["target"]["baseline"][0], gm - responses["archive"]["baseline"][0]]
        if max(map(abs, shift)) > 1e-8:
            raise RuntimeError(f"Clamp changed a zero-edit margin for {entity}/{arm}.")
        gain, _ = linear_guard_limit(target, guard, radius=1.)
        tn, gn = np.linalg.norm(target), np.linalg.norm(guard)
        result[arm] = {"target": target.tolist(), "archive": guard.tolist(),
                       "baseline_margin_shift": shift,
                       "target_norm": float(tn), "archive_norm": float(gn),
                       "cosine": float(target @ guard / (tn * gn)) if tn and gn else None,
                       "null_gain_fraction": float(gain / tn) if tn else None,
                       "null_gain": gain}
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    source = args.factorial.read_bytes()
    receipt = json.loads(source)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (receipt["checkpoint"], receipt["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the factorial run.")
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    for row in receipt["results"]:
        rows.append({"entity": row["entity"], "conditions": {
            name: measure(exp, receipt["layers"], receipt["distractor"], receipt["wordings"],
                          row["entity"], row["old"], row["new"], condition)
            for name, condition in row["conditions"].items()
        }})
        print(row["entity"], flush=True)
    return {"checkpoint": receipt["checkpoint"], "source_sha256": sha256(source).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "device": str(exp.device),
            "layer": LAYER, "head": HEAD, "neighbor": NEIGHBOR, "clamps": CLAMPS, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factorial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
