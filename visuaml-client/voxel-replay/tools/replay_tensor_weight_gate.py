"""Run the typed hypernetwork-weight commit inside VisuaML's frozen tensor machine."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import perf_counter
from unittest.mock import patch

import torch
import wasmtime

from replay_frozen_calls import run
from replay_frozen_recurrent import PACKED, wasmtime_run
from typed_policy_repl import DAY, DAYS
from visuaml.compiler_lab.frozen_calls_v58 import load_call_image
from visuaml.compiler_lab.frozen_recurrent_v58 import snapshot_page
from wasm_policy_program import BOOSTS


GRAPH = Path(__file__).resolve().parents[1] / "evidence/frozen-memory-selection/machine.pt"
WAT = """(module
 (memory (export "memory") 1 1)
 (func (export "run") (param i32) (result i32)
   ;; Word 0 is revision*4 + weight class. The next four words are the proposed edit.
   i32.const 12 i32.load i32.const 0 i32.lt_s if i32.const 1 return end
   i32.const 12 i32.load i32.const 536870910 i32.gt_s if i32.const 1 return end
   i32.const 16 i32.load i32.const 0 i32.lt_s if i32.const 1 return end
   i32.const 16 i32.load i32.const 2 i32.gt_s if i32.const 1 return end
   i32.const 12 i32.load i32.const 4 i32.mul i32.const 16 i32.load i32.add
   i32.const 0 i32.load i32.sub if i32.const 1 return end
   i32.const 4 i32.load i32.const 2 i32.sub if i32.const 2 return end
   i32.const 8 i32.load i32.const 0 i32.lt_s if i32.const 3 return end
   i32.const 8 i32.load i32.const 2 i32.gt_s if i32.const 3 return end
   ;; Publish the new version and weight together in one store.
   i32.const 0
   i32.const 12 i32.load i32.const 1 i32.add i32.const 4 i32.mul
   i32.const 8 i32.load i32.add
   i32.store
   i32.const 0))
"""
ADD_CHECK_WAT = """(module
 (memory (export "memory") 1 1)
 (func (export "run") (param i32) (result i32)
   ;; A duration is required on the right.
   i32.const 4 i32.load i32.const 2 i32.sub if i32.const 0 return end
   ;; Day + Days -> Day. Days + Days -> Days. Everything else is ill typed.
   i32.const 0 i32.load i32.const 1 i32.sub i32.eqz if i32.const 1 return end
   i32.const 0 i32.load i32.const 2 i32.sub i32.eqz if i32.const 2 return end
   i32.const 0))
"""


def check_add_types(step):
    raw = bytes(wasmtime.wat2wasm(ADD_CHECK_WAT))
    image = load_call_image(raw)
    result = []
    for left in range(1, 6):
        for right in range(1, 6):
            page = bytearray(65536)
            struct.pack_into("<2i", page, 0, left, right)
            expected = left if right == DAYS and left in (DAY, DAYS) else 0
            state, trace = run(step, image, 0, page, fuel=60, trace=True)
            assert int(state.vm.status) == 1 and int(state.vm.stack[0]) == expected
            assert snapshot_page(state.vm) == page and wasmtime_run(raw, 0, page) == (expected, page)
            result.append({"left": left, "right": right, "result_type": expected, "steps": len(trace)})
    return {"guest_sha256": sha256(raw).hexdigest(), "cases": result}


def replay(episodes):
    torch.set_num_threads(1)
    raw = bytes(wasmtime.wat2wasm(WAT))
    image = load_call_image(raw)
    machine = torch.jit.load(str(GRAPH))

    def step(rows, state):
        return machine(rows, state, 1)

    receipts = []
    revision, current = 0, 2
    start = perf_counter()
    with patch(PACKED, side_effect=AssertionError("Packed executor entered")):
        add_types = check_add_types(step)
        for episode in episodes:
            incoming = BOOSTS.index(episode["installed"]["boost"])
            scenarios = ((DAYS, incoming, revision - 1, current, 1),
                         (DAY, incoming, revision, current, 2),
                         (DAYS, 3, revision, current, 3),
                         (DAYS, incoming, revision, current, 0))
            for kind, new, expected, old, outcome in scenarios:
                before = bytearray(65536)
                struct.pack_into("<5i", before, 0, revision * 4 + current, kind, new, expected, old)
                state, trace = run(step, image, 0, before, fuel=150, trace=True)
                after = snapshot_page(state.vm)
                target = before.copy()
                if outcome == 0:
                    struct.pack_into("<i", target, 0, (revision + 1) * 4 + new)
                assert int(state.vm.status) == 1 and int(state.vm.stack[0]) == outcome
                assert after == target and wasmtime_run(raw, 0, before) == (outcome, after)
                # A fuel cutoff immediately before or after the only store sees one complete state.
                writes = [i for i, row in enumerate(trace) if row["opcode"] == "i32.store"]
                cuts = []
                if writes and revision == 0:
                    for fuel, expected_page in zip((writes[0], writes[0] + 1), (before, target), strict=True):
                        partial, _ = run(step, image, 0, before, fuel=fuel)
                        assert snapshot_page(partial.vm) == expected_page
                        cuts.append(fuel)
                assert len(writes) == int(outcome == 0)
                receipts.append({"status": outcome, "revision_before": revision, "class": new,
                                 "source_steps": len(trace), "boundary_fuel_checks": cuts})
                if outcome == 0:
                    revision, current = revision + 1, new
    return {"graph_sha256": sha256(GRAPH.read_bytes()).hexdigest(), "guest_sha256": sha256(raw).hexdigest(),
            "image_sha256": image.image_sha256, "seconds": perf_counter() - start, "receipts": receipts,
            "final_revision": revision, "final_boost": BOOSTS[current], "add_typecheck": add_types}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("typed_repl_receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = replay(json.loads(args.typed_repl_receipt.read_bytes())["episodes"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
