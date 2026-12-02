"""Pinned inputs and deterministic artifact helpers."""

import gzip
from hashlib import sha256
import json
from pathlib import Path

CORPUS = "4700daad696e942f5aba23c957a7423d0de66612"
LANGUAGE = "cc9f623151b5e64be1919c8a8a8b08edc317b784"
CORE = "bad94d8c69b41df53391d93045a19a1046722ceb"
PACKAGED_SHA1 = "381ccc8038fbdb31235b5f3e1d350f359b5e287f"
CHECKPOINTS = {
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", 18),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", 9),
}
WINDOW = 128
TAIL = 16
DRAWS = 16
SEED = 91734
PER_STORY = 64
ATOL = 0.0002


def digest(path):
    h = sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(*items):
    return int.from_bytes(
        sha256("|".join(map(str, (SEED, *items))).encode()).digest()[:8], "little"
    )


def save(path, value):
    raw = (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)
    temp.replace(path)


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def snapshot(alias):
    from huggingface_hub import hf_hub_download

    name, revision, _ = CHECKPOINTS[alias]
    return Path(
        hf_hub_download(
            name, "model.safetensors", revision=revision, local_files_only=True
        )
    ).parent
