"""Replay and edit Bonsai recurrent state using the pinned Prism b12232 C API."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import random
from statistics import mean
import struct
import subprocess

# Keep the text tasks shared without requiring a PyTorch installation in Prism.
from qwen_memory_cases import DISCOVERY, FACT_SUFFIX, RECALL_SUFFIX, TRANSFER, directional, other_code, prefix


class Prism:
    def __init__(self, bridge, runtime, checkpoint):
        version = subprocess.run(
            [str(runtime / "llama-server.exe"), "--version"],
            capture_output=True, text=True, check=True,
        )
        self.version = version.stdout + version.stderr
        if "build 12232, commit f70247610" not in self.version:
            raise ValueError("The bridge and serialized-state parser are pinned to Prism b12232-f702476.")
        self.dll_path = os.add_dll_directory(str(runtime))
        self.runtime_dlls = [
            ct.WinDLL(str(runtime / name)) for name in (
                "cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll",
                "ggml.dll", "ggml-cuda.dll", "llama.dll",
            )
        ]
        self.dll = ct.CDLL(str(bridge))
        signatures = {
            "open": (ct.c_int, ct.c_wchar_p, ct.c_char_p), "close": (None,),
            "clear": (None,), "layers": (ct.c_int,),
            "metadata": (ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_int),
            "tokenize": (ct.c_int, ct.c_char_p, ct.c_int, ct.POINTER(ct.c_int), ct.c_int),
            "token_piece": (ct.c_int, ct.c_int, ct.c_char_p, ct.c_int),
            "decode": (ct.c_int, ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_int,
                       ct.POINTER(ct.c_float), ct.POINTER(ct.c_int)),
            "state_size": (ct.c_size_t, ct.c_bool),
            "state_get": (ct.c_size_t, ct.c_bool, ct.c_void_p, ct.c_size_t),
            "state_set": (ct.c_size_t, ct.c_bool, ct.c_void_p, ct.c_size_t),
        }
        for name, (result, *types) in signatures.items():
            fn = getattr(self.dll, "prism_" + name)
            fn.restype, fn.argtypes = result, types
            setattr(self, "_" + name, fn)
        status = self._open(str(runtime), str(checkpoint).encode())
        if status:
            raise RuntimeError(f"Failed to load the Prism checkpoint ({status})")

    def close(self):
        self._close()
        self.dll_path.close()

    def metadata(self, key):
        text = ct.create_string_buffer(128)
        if self._metadata(key.encode(), text, len(text)) < 0:
            raise ValueError(f"Required GGUF metadata absent: {key}")
        return text.value.decode()

    def ids(self, text):
        data = text.encode()
        out = (ct.c_int * (len(data) + 16))()
        size = self._tokenize(data, len(data), out, len(out))
        if size < 0:
            raise ValueError("Tokenization exceeded its output capacity.")
        return list(out[:size])

    def piece(self, token):
        out = ct.create_string_buffer(512)
        n = self._token_piece(token, out, len(out))
        if n < 0:
            raise ValueError("Token piece exceeded its output capacity.")
        return out.raw[:n].decode(errors="replace")

    def decode(self, tokens, candidates=(0, 0)):
        values = (ct.c_int * len(tokens))(*tokens)
        margin, best = ct.c_float(), ct.c_int()
        code = self._decode(values, len(values), *candidates, ct.byref(margin), ct.byref(best))
        if code:
            raise RuntimeError(f"llama_decode failed ({code})")
        return margin.value, best.value

    def snapshot(self, partial):
        size = self._state_size(partial)
        if not size:
            raise RuntimeError("Sequence snapshot reported an empty state.")
        out = bytearray(size)
        buffer = (ct.c_char * size).from_buffer(out)
        if self._state_get(partial, buffer, size) != size:
            raise RuntimeError("Sequence snapshot size changed while reading it.")
        return out

    def restore(self, snapshot, partial):
        size = len(snapshot)
        buffer = (ct.c_char * size).from_buffer(snapshot)
        if self._state_set(partial, buffer, size) != size:
            raise RuntimeError("Prism refused to restore the sequence state.")

    def prefill(self, tokens):
        self._clear()
        self.decode(tokens)
        return self.snapshot(False), self.snapshot(True)

    def score(self, full, partial, suffix, candidates):
        self._clear()
        self.restore(full, False)
        if partial is not None:
            self.restore(partial, True)
        for token in suffix:
            margin, best = self.decode([token], candidates)
        return margin, best

    def recall(self, full, partial, suffix, expected):
        _, best = self.score(full, partial, suffix, (0, 0))
        tokens = [best]
        for _ in range(len(expected) - 1):
            _, best = self.decode([best])
            tokens.append(best)
        return {"tokens": tokens, "text": "".join(map(self.piece, tokens)), "exact": tokens == expected}


def row_spans(snapshot, recurrent_layers, num_layers, heads, head_dim):
    # The pinned ABI serializes one cell, then convolution rows, then matrix rows.
    # Editing uses only S matrix row bytes. Headers and convolution bytes stay copied from the recipient.
    if len(snapshot) < 28:
        raise ValueError("Truncated Prism state header.")
    magic, sequence, cells, _, seq_ids, layout, layers = struct.unpack_from("<IiIiIII", snapshot)
    if (magic, sequence) != (0xAF143CD8, 0):
        raise ValueError("Unexpected Prism sequence-state magic or sequence ID.")
    if (cells, seq_ids, layout, layers) != (1, 0, 0, num_layers):
        raise ValueError(f"Unexpected Prism state header {(cells, seq_ids, layout, layers)}")
    offset = 28
    conv, matrices = {}, {}
    head_bytes = 4 * head_dim * head_dim
    for spans in (conv, matrices):
        for layer in recurrent_layers:
            if offset + 12 > len(snapshot):
                raise ValueError("Truncated Prism row header.")
            dtype, row_size = struct.unpack_from("<iQ", snapshot, offset)
            offset += 12
            wrong_matrix_size = spans is matrices and row_size != heads * head_bytes
            if dtype != 0 or row_size <= 0 or wrong_matrix_size or offset + row_size > len(snapshot):
                raise ValueError(f"Unexpected Prism row at layer {layer}: dtype={dtype}, bytes={row_size}")
            spans[layer] = (offset, offset + row_size)
            offset += row_size
    if offset != len(snapshot):
        raise ValueError("Unexpected bytes at the end of the Prism snapshot.")
    return conv, matrices, head_bytes


def patch(recipient, donor, spans, head_bytes, entries):
    result = recipient.copy()
    for layer, head in entries:
        begin = spans[layer][0] + head * head_bytes
        end = begin + head_bytes
        if head < 0 or end > spans[layer][1]:
            raise ValueError("Head range exceeded its matrix row.")
        result[begin:end] = donor[begin:end]
    return result


def prepared(engine, case, donor_code=None):
    a, b, old, new, code = case
    pa, pb = prefix(a, code), prefix(b, donor_code if donor_code is not None else code)
    before, after = engine.ids(pa), engine.ids(pb)
    suffix, recall = engine.ids(FACT_SUFFIX), engine.ids(RECALL_SUFFIX)
    answers = [engine.ids(old), engine.ids(new)]
    if (
        len(before) != len(after)
        or engine.ids(pa + FACT_SUFFIX) != before + suffix
        or engine.ids(pb + FACT_SUFFIX) != after + suffix
        or engine.ids(pa + RECALL_SUFFIX) != before + recall
        or any(len(ans) != 1 for ans in answers) or answers[0] == answers[1]
    ):
        return None
    return before, after, suffix, recall, tuple(ans[0] for ans in answers), engine.ids(" " + code)


def run(engine, args):
    if engine.metadata("general.architecture") != "qwen35":
        raise ValueError("The state parser expects a qwen35 checkpoint.")
    num_layers = engine._layers()
    interval = int(engine.metadata("qwen35.full_attention_interval"))
    layers = [i for i in range(num_layers) if (i + 1) % interval]
    heads = int(engine.metadata("qwen35.ssm.time_step_rank"))
    head_dim = int(engine.metadata("qwen35.ssm.state_size"))
    all_heads = [(i, h) for i in layers for h in range(heads)]
    q = json.loads(args.qwen.read_text(encoding="utf-8"))
    q_layers = q["layers"]
    q_depths = sorted(
        q_layers,
        key=lambda layer: mean(row["layer_shifts"][q_layers.index(layer)] for row in q["discovery"]),
        reverse=True,
    )[:3]
    mapped = [layers[round(q_layers.index(i) * (len(layers) - 1) / (len(q_layers) - 1))] for i in q_depths]
    mapped = sorted(set(mapped))

    def cached_case(case, donor_code=None):
        values = prepared(engine, case, donor_code)
        if values is None:
            return None
        before, after, suffix, recall, candidates, exact = values
        full, recipient = engine.prefill(before)
        full_donor, donor = engine.prefill(after)
        layout = row_spans(recipient, layers, num_layers, heads, head_dim)
        if row_spans(donor, layers, num_layers, heads, head_dim) != layout:
            raise ValueError("Recipient and donor have different serialized state layouts.")
        _, spans, head_bytes = layout
        return full, full_donor, recipient, donor, spans, head_bytes, suffix, recall, candidates, exact

    discovery, transfer, separate_recall, excluded = [], [], [], []
    for case in directional(DISCOVERY):
        prepared_case = cached_case(case)
        if prepared_case is None:
            excluded.append({"split": "discovery", "case": case})
            continue
        full, _, recipient, donor, spans, head_bytes, suffix, _, candidates, _ = prepared_case
        clean = engine.score(full, None, suffix, candidates)
        scores = []
        for layer in layers:
            modified = patch(recipient, donor, spans, head_bytes, [(layer, h) for h in range(heads)])
            score, _ = engine.score(full, modified, suffix, candidates)
            scores.append(score - clean[0])
        discovery.append({"case": case, "layer_shifts": scores})
        print("Bonsai discovery", case[:2], flush=True)
    if not discovery:
        raise ValueError("No valid Bonsai discovery cases.")
    learned = sorted(layers, key=lambda i: mean(row["layer_shifts"][layers.index(i)] for row in discovery), reverse=True)
    learned = learned[:len(mapped)]
    random_layers = random.Random(7712).sample([i for i in layers if i not in mapped], len(mapped))

    def transfer_case(case, alternate_code=None):
        prepared_case = cached_case(case, alternate_code)
        if prepared_case is None:
            return None
        full, full_donor, recipient, donor, spans, head_bytes, suffix, recall, candidates, exact = prepared_case
        arms = {}
        controls = {
            "clean": (full, None), "restore": (full, recipient), "full_donor": (full_donor, None),
            "all_recurrent": (full, patch(recipient, donor, spans, head_bytes, all_heads)),
        }
        for name, chosen_layers in (("qwen_depth", mapped), ("bonsai_learned", learned), ("random", random_layers)):
            group = [(i, h) for i in chosen_layers for h in range(heads)]
            controls[name] = (full, patch(recipient, donor, spans, head_bytes, group))
        for name, (whole, modified) in controls.items():
            margin, best = engine.score(whole, modified, suffix, candidates)
            answer = engine.recall(whole, modified, recall, exact)
            arms[name] = {"fact_margin": margin, "fact_top_token": engine.piece(best), "recall": answer}
        if arms["restore"] != arms["clean"]:
            raise ValueError("Unmodified partial restore did not reproduce the clean result.")
        return {"case": case, "arms": arms}

    for case in directional(TRANSFER):
        result = transfer_case(case)
        if result is None:
            excluded.append({"split": "transfer", "case": case})
            continue
        transfer.append(result)
        alternate = transfer_case(case, other_code(case[4]))
        if alternate is not None:
            separate_recall.append(alternate)
        print("Bonsai transfer", case[:2], flush=True)
    if not transfer:
        raise ValueError("No valid Bonsai transfer cases.")
    return {
        "checkpoint": args.checkpoint.name, "runtime": engine.version.strip(),
        "layers": layers, "heads_per_layer": heads, "head_dim": head_dim, "context": 512,
        "qwen_source_layers": q_depths, "qwen_mapped_layers": mapped, "bonsai_learned_layers": learned,
        "random_layers": random_layers, "discovery": discovery, "transfer": transfer, "different_donor_code": separate_recall, "excluded": excluded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bridge", "runtime", "checkpoint", "qwen", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    prism = Prism(args.bridge, args.runtime, args.checkpoint)
    try:
        args.output.write_text(json.dumps(run(prism, args), indent=2) + "\n", encoding="utf8")
    finally:
        prism.close()
