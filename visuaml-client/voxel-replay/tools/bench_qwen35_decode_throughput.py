"""Benchmark shared-prefix prefill and batched decode on local Qwen3.5."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path
from statistics import median

import torch
import transformers

from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_shortlist import concatenate
from qwen35_warm_chunk import replay_warm, retained_linear_states
from trace_qwen_memory_edit import Experiment


LOG = """You are preparing short handoff notes from a municipal library log.
Write one practical paragraph using only the entry for the requested branch.
Mention the unresolved task and the first thing the next shift should check.

Alpha: The outdoor return slot is open and three carts have been sorted.
The scanner at the front desk missed two barcodes from the same shipment.
Keep those books in the labeled tray. The next shift should verify the
shipment list before returning the tray to circulation.

Beta: The reading room reopened after its lights were replaced. A visitor
reported a faint noise from the timer near the side door, but the alarm
panel showed no fault. Check the timer before extending the evening hours.

Gamma: The bookmobile completed its morning route and the driver recorded
extra stops at two schools. The fuel receipt has a date but no route code.
Reconcile it against the mileage sheet before submitting the report.

Delta: The returns conveyor jammed once when two large books arrived
together. It cleared after the worker removed the second book. Compare
the incident log with the maintenance work order before using the higher
speed setting.

Write the handoff for branch"""


def prepare_inputs(exp):
    full = [exp.ids(f"{LOG} {name}.\nHandoff:") for name in ("Alpha", "Beta", "Gamma", "Delta")]
    common = sum(1 for _ in takewhile(lambda values: len(set(values)) == 1, zip(*full)))
    suffixes = [tokens[common:] for tokens in full]
    if common == 0 or not suffixes[0] or len({len(tokens) for tokens in suffixes}) != 1:
        raise ValueError("The frozen request fixture requires one shared prefix and equal suffix lengths.")
    return full, full[0][:common], suffixes


def prepare_shared(exp, prefix, suffixes, batched=False):
    base = exp.prefill(prefix)
    if not batched:
        return tuple(replay_warm(exp, suffix, exp.repeat_cache(base, 1)) for suffix in suffixes)
    cache = exp.repeat_cache(base, len(suffixes))
    layers = [(index, exp.layers[index].linear_attn) for index in exp.recurrent]
    with retained_linear_states(layers, cache):
        return exp.step(suffixes, cache)


def generate(exp, scores, cache, steps):
    tokens = []
    for index in range(steps):
        token = scores[:, -1].argmax(-1, keepdim=True)
        tokens.append(token)
        if index < steps - 1:
            out = exp.step(token, cache)
            scores, cache = out.logits, out.past_key_values
    return torch.cat(tokens, dim=1).tolist()


def decode_shared(exp, outputs, steps, width):
    answers = []
    for start in range(0, len(outputs), width):
        group = outputs[start:start + width]
        if len(group) == 1:
            logits = group[0].logits
            cache = exp.repeat_cache(group[0].past_key_values, 1)
        else:
            logits = torch.cat([out.logits for out in group])
            cache = concatenate(exp, [out.past_key_values for out in group])
        answers.extend(generate(exp, logits, cache, steps))
    return answers


def cold_pipeline(exp, requests, steps):
    outputs = []
    for ids in requests:
        out = exp.step([ids])
        outputs.extend(generate(exp, out.logits, out.past_key_values, steps))
    return outputs


def shared_pipeline(exp, prefix, suffixes, steps):
    out = prepare_shared(exp, prefix, suffixes, batched=True)
    return generate(exp, out.logits, out.past_key_values, steps)


@torch.inference_mode()
def run(args):
    if args.steps < 2 or args.rounds < 2:
        raise ValueError("Use at least two output tokens and two timing rounds.")
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    full, prefix, suffixes = prepare_inputs(exp)
    prepared = prepare_shared(exp, prefix, suffixes)
    for width in (1, 2, 4):
        decode_shared(exp, prepared, 3, width)
    prep = {"cold": lambda: tuple(exp.step([ids]) for ids in full),
            "shared": lambda: prepare_shared(exp, prefix, suffixes),
            "shared_batch": lambda: prepare_shared(exp, prefix, suffixes, batched=True)}
    for setup in prep.values():
        setup()

    prep_samples = {name: [] for name in prep}
    decode_samples = {str(width): [] for width in (1, 2, 4)}
    pipelines = {"cold_serial": lambda: cold_pipeline(exp, full, args.steps),
                 "shared_batch_pipeline": lambda: shared_pipeline(exp, prefix, suffixes, args.steps)}
    pipeline_samples = {name: [] for name in pipelines}
    outputs = {}
    pipeline_outputs = {}
    for iteration in range(args.rounds):
        for mode in tuple(prep)[iteration % 3:] + tuple(prep)[:iteration % 3]:
            _, seconds = timed(exp.device, prep[mode])
            prep_samples[mode].append(seconds)
        widths = (1, 2, 4)
        for width in widths[iteration % 3:] + widths[:iteration % 3]:
            tokens, seconds = timed(exp.device, lambda: decode_shared(exp, prepared, args.steps, width))
            key = str(width)
            if key in outputs and outputs[key] != tokens:
                raise RuntimeError(f"Decode changed between repetitions at batch width {width}.")
            outputs[key] = tokens
            decode_samples[key].append(seconds)
        order = tuple(pipelines) if iteration % 2 == 0 else tuple(reversed(pipelines))
        for mode in order:
            tokens, seconds = timed(exp.device, pipelines[mode])
            if mode in pipeline_outputs and pipeline_outputs[mode] != tokens:
                raise RuntimeError(f"Pipeline output changed between repetitions for {mode}.")
            pipeline_outputs[mode] = tokens
            pipeline_samples[mode].append(seconds)
    result = {"checkpoint": args.checkpoint.name, "device": str(exp.device), "rounds": args.rounds,
              "hardware": torch.cuda.get_device_name(exp.device) if exp.device.type == "cuda" else "CPU",
              "torch": torch.__version__, "transformers": transformers.__version__,
              "prefix_tokens": len(prefix), "suffix_tokens": len(suffixes[0]), "prompt_count": len(full),
              "output_tokens_per_prompt": args.steps, "prefill_median_seconds": {
                  mode: median(samples) for mode, samples in prep_samples.items()},
              "decode_median_seconds": {width: median(samples) for width, samples in decode_samples.items()},
              "pipeline_median_seconds": {mode: median(samples) for mode, samples in pipeline_samples.items()},
              "prefill_samples_seconds": prep_samples, "decode_samples_seconds": decode_samples,
              "pipeline_samples_seconds": pipeline_samples,
              "same_requests_vs_shared_serial": {
                  key: sum(a == b for a, b in zip(outputs["1"], actual, strict=True)) for key, actual in {
                      **outputs, **pipeline_outputs,
                  }.items()},
              "decode_outputs": outputs, "pipeline_outputs": pipeline_outputs,
              "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    print(json.dumps({key: result[key] for key in ("prefix_tokens", "prefill_median_seconds",
                                                  "decode_median_seconds", "pipeline_median_seconds",
                                                  "same_requests_vs_shared_serial")}), flush=True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", default=24, type=int)
    parser.add_argument("--rounds", default=3, type=int)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
