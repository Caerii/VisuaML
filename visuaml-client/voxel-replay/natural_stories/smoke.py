"""Run the public benchmark and a clean injected-helper compatibility check."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from .common import CORE, LANGUAGE, PACKAGED_SHA1, save


def run(result, fixture_only=False):
    from brainscore_language import load_benchmark, load_model
    from brainscore_language.artificial_subject import ArtificialSubject
    from brainscore_language.model_helpers.huggingface import HuggingfaceSubject
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(4)
    subject = load_model("distilgpt2")
    snap = Path(
        hf_hub_download("distilgpt2", "model.safetensors", local_files_only=True)
    ).parent
    fixture = ["The", "town", "was", "quiet.", "The", "town", "was", "quiet."]
    injected = HuggingfaceSubject(
        model_id="distilgpt2",
        region_layer_mapping={},
        model=subject.basemodel,
        tokenizer=subject.tokenizer,
    )
    task = ArtificialSubject.Task.reading_times
    for s in (subject, injected):
        s.start_behavioral_task(task)
    ref = subject.digest_text(fixture)["behavior"]
    alternative = injected.digest_text(fixture)["behavior"]
    import numpy as np

    np.testing.assert_array_equal(ref.values, alternative.values)
    report = {
        "language": LANGUAGE,
        "core": CORE,
        "assembly_sha1": PACKAGED_SHA1,
        "model": "distilgpt2",
        "revision": snap.name,
        "repeated_word_fixture_rows": len(fixture),
        "injection_identity": True,
    }
    save(result.with_name("clean-helper.json"), report)
    if fixture_only:
        print(report, flush=True)
        return
    bench = load_benchmark("Futrell2018-pearsonr")
    score = bench(subject)
    report.update(
        {
            "benchmark": bench.identifier,
            "normalized": float(score),
            "raw_pearsonr": float(score.attrs["raw"]),
            "ceiling": float(bench.ceiling),
        }
    )
    save(result, report)
    print(report, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--fixture-only", action="store_true")
    a = p.parse_args()
    run(a.output, a.fixture_only)
