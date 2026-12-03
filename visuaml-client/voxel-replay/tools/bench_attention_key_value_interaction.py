"""Compare fixed-query key/value interactions in three pretrained checkpoints."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.models.gpt2 import modeling_gpt2
from transformers.models.qwen3_5 import modeling_qwen3_5

from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.attention_interaction import fixed_query_components, relocate_probability
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


PROMPTS = (
    "The office printed new forms after the committee meeting. The clerk filed the signed copy in the blue folder. The folder was",
    "Lena arrived at the station late and left her coat on the last bench. When she returned, the coat was",
    "When copper is heated in air it can react with oxygen on the exposed surface. The resulting layer is",
    "The small program restores the saved buffer before reading the next instruction. The final value is",
    "The orchard is on the southwest slope, but the river bends toward the northern gate. To reach the orchard, walk",
    "First the team weighed the empty container. Then they added the sample and weighed the full container. The sample mass is",
)
DOSES = ((.5, .25), (2., 1.))
ARMS = ("clean", "key", "value", "both")


class NativeGPT(Experiment):
    def __init__(self, path):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True,
                                                     attn_implementation="eager").eval()
        self.layers = self.model.transformer.h


@contextmanager
def capture(module, watched, intervention=None, gradient=False):
    """Intercept one native eager call. The model consumes the native result."""
    original = module.eager_attention_forward
    log = {}

    def wrapper(attention, q, k, v, mask, *args, **kw):
        if attention is not watched:
            return original(attention, q, k, v, mask, *args, **kw)
        if log:
            raise ValueError("Expected one selected attention call in a single decode step.")
        if intervention is not None:
            k, v = intervention(k, v)
        result, p = original(attention, q, k, v, mask, *args, **kw)
        if gradient:
            result = result.detach().requires_grad_(True)
        groups = getattr(attention, "num_key_value_groups", 1)
        if module is modeling_gpt2:
            scale = kw.get("scaling", attention.scaling)
        else:
            scale = kw["scaling"]
        log.update(q=q.detach(), k=k.detach(), v=v.detach(), p=p.detach(),
                   read=result, scale=float(scale), groups=groups)
        return result, p

    module.eager_attention_forward = wrapper
    try:
        yield log
    finally:
        module.eager_attention_forward = original


def candidate_slots(tokens):
    return tuple(sorted({tokens // 8, tokens // 3, 2 * tokens // 3, tokens - 1}))


def edits_for_batch(slots, doses, key, value, signs):
    """Four crossed interventions per slot and dose, with clean rows repeated."""
    def edit(k, v):
        kk, vv = k.clone(), v.clone()
        i = 0
        for slot, (key_sign, value_sign) in zip(slots, signs, strict=True):
            for log_odds, relative_value in doses:
                for arm in ARMS:
                    if arm in ("key", "both"):
                        kk[i, key[0], slot] = (k[i, key[0], slot].float() + key_sign * log_odds * key[1]).to(k.dtype)
                    if arm in ("value", "both"):
                        vv[i, key[0], slot] = (v[i, key[0], slot].float() + value_sign * relative_value * value).to(v.dtype)
                    i += 1
        return kk, vv
    return edit


def as_numpy(x):
    return x.detach().double().cpu().numpy()


def summarize_candidates(records):
    """Compare policies at the same decode site and dose, before inspecting logits."""
    totals = {}
    for i in range(len(DOSES)):
        trials = [x for x in records if x["dose_index"] == i]
        best = max(x["native_joint"] for x in trials)
        entries = {}
        for name, key in (("interaction", "predicted_joint"), ("additive", "predicted_additive")):
            selected = max(trials, key=lambda x: x[key])
            entries[name] = {"slot": selected["slot"], "regret": best - selected["native_joint"],
                             "gain": selected["native_joint"], "flips": selected["joint_wins"]}
        totals[str(i)] = entries
    return totals


def measure(exp, module, watched, tokens, polarity):
    with torch.no_grad():
        cache = exp.prefill(tokens[:-1])
    token = tokens[-1]
    with torch.enable_grad(), capture(module, watched, gradient=True) as clean:
        out = exp.step([[token]], exp.repeat_cache(cache, 1))
        logits = out.logits[0, -1].float()
        original, requested = logits.topk(2).indices.tolist()
        objective = logits[requested] - logits[original]
        gradient = torch.autograd.grad(objective, clean["read"])[0][0, 0].detach()
    grad_strength = gradient.float().norm(dim=-1)
    head = int(grad_strength.argmax().item())
    group = clean["groups"]
    kv = head // group
    affected = slice(kv * group, (kv+1) * group)
    unit = clean["q"][0, head, 0].float()
    key = (kv, unit / (float(unit.square().sum()) * clean["scale"]))
    v = gradient[head].float()
    typical = clean["v"][0, kv, :-1].float().norm(dim=-1).median()
    direction = v * typical / v.norm()
    slots = candidate_slots(len(tokens) - 1)
    n = len(slots) * len(DOSES) * len(ARMS)
    sign_pairs = ((1, 1), (-1, 1), (1, -1), (-1, -1))
    signs = ([(1, 1)] * len(slots) if polarity is None else
             [sign_pairs[(i + polarity) % len(sign_pairs)] for i in range(len(slots))])
    staged = edits_for_batch(slots, DOSES, key, direction, signs)
    with torch.no_grad(), capture(module, watched, staged) as actual:
        candidate = exp.step([[token]] * n, exp.repeat_cache(cache, n))
        scores = as_numpy(candidate.logits[:, -1, [requested, original]].float().diff(dim=-1).neg()).reshape(-1, 4)
        wins = candidate.logits[:, -1].argmax(dim=-1).reshape(-1, 4).cpu().tolist()
    # All four factorial rows must see exactly the same query in the native batch.
    ref = actual["q"][0:1].expand_as(actual["q"])
    if not torch.equal(ref, actual["q"]):
        raise AssertionError("Factorial rows did not share the same pre-attention query.")
    q = as_numpy(actual["q"][0, affected, 0])
    dk = as_numpy(actual["k"][:, kv])
    dv = as_numpy(actual["v"][:, kv])
    gradients = as_numpy(gradient[affected])
    read = as_numpy(actual["read"][:, 0, affected])
    probs = as_numpy(actual["p"][:, affected, 0])
    scale = actual["scale"]
    rows = []
    for j, (slot, di) in enumerate((s, i) for s in slots for i in range(len(DOSES))):
        i = len(ARMS) * j
        k0, v0 = dk[i], dv[i]
        if not (np.array_equal(dk[i+1], dk[i+3]) and np.array_equal(dv[i+2], dv[i+3])
                and np.array_equal(dk[i], dk[i+2]) and np.array_equal(dv[i], dv[i+1])):
            raise AssertionError("The native key/value quartet does not share its components.")
        z = q @ k0.T * scale
        p0 = np.exp(z - z.max(axis=1, keepdims=True))
        p0 /= p0.sum(axis=1, keepdims=True)
        ds = ((q @ (dk[i+1, slot] - k0[slot])) * scale)
        pk = np.stack([relocate_probability(p, slot, d) for p, d in zip(p0, ds, strict=True)])
        by_head = [fixed_query_components(pa, pb, v0, dv[i+2]-v0)
                   for pa,pb in zip(p0, pk, strict=True)]
        local = np.asarray(by_head).transpose(1, 0, 2)
        w = read[i:i+4]
        native_local = np.stack((w[1]-w[0], w[2]-w[0], w[3]-w[1]-w[2]+w[0]))
        estimate = (local * gradients).sum(axis=(1, 2))
        value_size = np.linalg.norm(dv[i+2, slot] - v0[slot])
        head_bound = np.abs(ds) * value_size / 4
        if np.any(np.linalg.norm(local[2], axis=1) > head_bound + 1e-12):
            raise AssertionError("The single-slot sigmoid bound failed.")
        margins = scores[j]
        joint = float(margins[3] - margins[0])
        additive = float(margins[1]+margins[2]-2*margins[0])
        rows.append({"slot": slot, "dose_index": di, "signs": signs[j // len(DOSES)],
                     "clean_mass": p0[:, slot].tolist(),
                     "changed_mass": pk[:, slot].tolist(),
                     "native_probability_error": float(max(np.max(np.abs(probs[i]-p0)),
                                                           np.max(np.abs(probs[i+1]-pk)))),
                     "local_error": float(np.max(np.abs(local - native_local))),
                     "local_interaction_norm": float(np.linalg.norm(local[2])),
                     "native_local_interaction_norm": float(np.linalg.norm(native_local[2])),
                     "predicted_additive": float(estimate[:2].sum()),
                     "predicted_interaction": float(estimate[2]),
                     "predicted_joint": float(estimate.sum()),
                     "native_additive": additive, "native_interaction": joint-additive,
                     "native_joint": joint, "joint_wins": wins[j][3] == requested,
                     "joint_only_win": wins[j][3] == requested and requested not in wins[j][:3]})
    return {"layer": watched.layer_idx, "kv_head": kv, "query_head": head,
            "query_group_size": group, "requested_token": requested, "original_token": original,
            "clean_margin": float(objective.detach()), "rows": rows, "policy": summarize_candidates(rows)}


def aggregate(rows, family):
    tests = [r for group in rows for r in group["rows"]]
    policy = [x for row in rows for x in row["policy"].values()]
    informative = [r for r in tests if abs(r["native_interaction"]) >= (.125 if family == "qwen" else .01)]
    return {
        "factorials": len(tests), "policy_choices": len(policy),
        "max_native_probability_error": max(r["native_probability_error"] for r in tests),
        "max_local_factorization_error": max(r["local_error"] for r in tests),
        "resolved_interaction_cells": len(informative),
        "interaction_sign_agreement": sum(r["native_interaction"]*r["predicted_interaction"] > 0 for r in informative),
        "joint_wins": sum(r["joint_wins"] for r in tests),
        "joint_only_wins": sum(r["joint_only_win"] for r in tests),
        "mean_margin_error": {
            p: float(np.mean([abs(r[key]-r["native_joint"]) for r in tests]))
            for p, key in (("interaction", "predicted_joint"), ("additive", "predicted_additive"))},
        "mean_policy_regret": {p: float(np.mean([r[p]["regret"] for r in policy]))
                               for p in ("interaction", "additive")},
        "policy_wins": {p: sum(r[p]["flips"] for r in policy) for p in ("interaction", "additive")},
    }


def run(checkpoints, device):
    torch.set_num_threads(2)
    report = {"torch": torch.__version__, "transformers": transformers.__version__,
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "algebra_sha256": sha256((Path(__file__).resolve().parents[2] / "backend" /
                                        "visuaml/fast_weights/attention_interaction.py").read_bytes()).hexdigest(),
              "doses": DOSES, "prompts": PROMPTS, "families": {}}
    index = CatalogueIndex()
    for family, path in checkpoints.items():
        exp = Experiment(path, device) if family == "qwen" else NativeGPT(path)
        exp.model.requires_grad_(False)
        if family == "qwen":
            exp.model.set_attn_implementation("eager")
            watched = [exp.layers[i].self_attn for i in (7, 19)]
            module = modeling_qwen3_5
        else:
            watched = [exp.layers[i].attn for i in (len(exp.layers)//2 - 1, len(exp.layers)-1)]
            module = modeling_gpt2
        model_id = path.name
        modes = {}
        for name in ("aligned", "balanced"):
            results = []
            for i, prompt in enumerate(PROMPTS):
                tokens = exp.ids(prompt)
                for j, attn in enumerate(watched):
                    polarity = None if name == "aligned" else i+j+1
                    results.append({"prompt": i, **measure(exp, module, attn, tokens, polarity)})
                print(family, name, i, flush=True)
            modes[name] = {"totals": aggregate(results, family), "results": results}
        report["families"][family] = {"checkpoint": model_id, "device": str(exp.device), "modes": modes}
        index = index.add(CatalogueEntry.create(f"attention.key_value_factorial.{family}", "motif",
                          "Routing change multiplies the updated value",
                          tags=("attention", "key_value", "mixed_interaction", family),
                          evidence={"checkpoint": model_id,
                                    "measurements": {name: x["totals"] for name, x in modes.items()},
                                    "scope": "one native attention layer and one decode step"}))
        del exp, watched, attn
        if family == "qwen" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {**report, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("qwen", "gpt2", "distilgpt2", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    models = {name: getattr(args, name) for name in ("qwen", "gpt2", "distilgpt2")}
    args.output.write_text(json.dumps(run(models, args.device), indent=2, allow_nan=False) + "\n",
                           encoding="utf8")
