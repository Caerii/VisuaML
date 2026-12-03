"""Compare warm cue partitions and later tokens on fresh text histories."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen35_warm_chunk import compare_terminal_state
from bench_qwen_recall_evaluation import timed
from qwen35_warm_chunk import retained_linear_states
from trace_qwen_memory_edit import Experiment


HISTORIES = (
    "The instrument case was locked after the evening lecture. In the morning the technician "
    "checked the temperature log and found that the south cabinet had warmed early. Two sensors "
    "had sent readings simultaneously, so she marked one as provisional and kept both entries "
    "in the log. The next shift would compare the traces against the calibration sheet before "
    "replacing either sensor. While waiting for the thermometer to settle, she put the spare "
    "batteries in the blue drawer near the bench and returned the borrowed keys to the front desk.",
    "At the planning meeting, the librarian described how the new book drop would work. The "
    "machine sorts returned books by branch and prints a receipt only after the tray has cleared. "
    "If a reader inserts two volumes at once, the desk worker records the exception and checks "
    "the queue before restarting the machine. The ordinary return slot remains open beside the "
    "main entrance. One volunteer asked whether the schedule would change during school holidays "
    "and another offered to put the revised hours on the notice board after the training session.",
)
CASES = (("short", 1, 18, 2), ("batched", 2, 23, 13), ("over_block_boundary", 2, 23, 65))
GUARD_MARGIN = .50


def decode(exp, logits, cache):
    tokens, margins = [], []
    for index in range(4):
        scores = logits[:, -1].float().topk(2, dim=-1).values
        token = logits[:, -1].argmax(-1)
        tokens.append(token.tolist())
        margins.append((scores[:, 0] - scores[:, 1]).tolist())
        if index < 3:
            output = exp.step(token[:, None], cache)
            logits, cache = output.logits, output.past_key_values
    return tokens, margins


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    layers = [(index, exp.layers[index].linear_attn) for index in exp.recurrent]
    histories = [exp.ids(text) for text in HISTORIES]
    rows = []
    for label, width, boundary, length in CASES:
        prefix = [tokens[:boundary] for tokens in histories[:width]]
        cue = [tokens[boundary:boundary + length] for tokens in histories[:width]]
        if any(len(tokens) != length for tokens in cue):
            raise ValueError("The tokenized history is shorter than its frozen cue length.")
        initial = exp.step(prefix).past_key_values

        def execute(sizes, block):
            cache = exp.repeat_cache(initial, 1)
            offset = 0
            for size in sizes:
                inputs = [tokens[offset:offset + size] for tokens in cue]
                if size == 1:
                    out = exp.step(inputs, cache)
                else:
                    with retained_linear_states(layers, cache, block=block):
                        out = exp.step(inputs, cache)
                cache = out.past_key_values
                offset += size
            return out

        reference, serial_seconds = timed(exp.device, lambda: execute([1] * length, False))
        methods = {"warm_scan": ([length], False), "warm_block": ([length], True),
                   "warm_split": ([length // 2, length - length // 2], True)}
        scores = {}
        # Greedy continuation mutates the cache; score every boundary
        # before allowing the serial reference to continue.
        (reference_tokens, reference_margins), decode_seconds = timed(
            exp.device, lambda: decode(exp, reference.logits, exp.repeat_cache(reference.past_key_values, 1))
        )
        for name, (sizes, block) in methods.items():
            out, seconds = timed(exp.device, lambda: execute(sizes, block))
            state_error = compare_terminal_state(reference, out)
            tokens, margins = decode(exp, out.logits, out.past_key_values)
            scores[name] = dict(state_error, seconds=seconds, same_greedy_tail=tokens == reference_tokens,
                                next_tokens=tokens, margins=margins)

        def guarded():
            out = execute([length], True)
            tokens, margins = decode(exp, out.logits, out.past_key_values)
            fallback = min(min(step) for step in margins) <= GUARD_MARGIN
            if fallback:
                out = execute([1] * length, False)
                tokens, _ = decode(exp, out.logits, out.past_key_values)
            return tokens, fallback

        (guarded_tokens, fallback), guarded_seconds = timed(exp.device, guarded)
        rows.append({"case": label, "batch": width, "cue_tokens": length, "serial_seconds": serial_seconds,
                     "serial_next_tokens": reference_tokens, "serial_margins": reference_margins,
                     "serial_total_seconds": serial_seconds + decode_seconds, "modes": scores,
                     "guarded": {"seconds": guarded_seconds, "fallback": fallback,
                                 "same_greedy_tail": guarded_tokens == reference_tokens,
                                 "next_tokens": guarded_tokens}})
        print(label, {mode: item["same_greedy_tail"] for mode, item in scores.items()}, flush=True)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device), "guard_margin": GUARD_MARGIN,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "adapter_sha256": sha256(Path(__file__).with_name("qwen35_warm_chunk.py").read_bytes()).hexdigest(),
            "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
