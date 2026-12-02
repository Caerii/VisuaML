"""Run the public benchmark and a clean injected-helper compatibility check."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from .common import CORE, LANGUAGE, PACKAGED_SHA1, save


def alignment_raw(bench, predictions, corpus):
    """Rescore the same official predictions on an identical reader/item intersection."""
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr

    data = bench.data
    story, zone = (data[k].values for k in ("story_id", "word_id"))
    values = data.values
    if values.shape != (len(story), data.sizes["subject"]):
        raise ValueError("Unexpected packaged output dimensions")
    rows, subjects = np.where(
        np.isfinite(values) & (data.word_within_sentence_id.values[:, None] != 1)
    )
    source = pd.DataFrame(
        {
            "item": story[rows],
            "zone": zone[rows],
            "WorkerId": data.subject_id.values[subjects],
            "packaged": values[rows, subjects],
            "prediction": predictions[rows],
        }
    )
    correct = pd.read_csv(
        corpus / "naturalstories_RTS/processed_RTs.tsv",
        sep="\t",
        usecols=["item", "zone", "WorkerId", "RT"],
    ).rename(columns={"RT": "corrected"})
    keys = ["item", "zone", "WorkerId"]
    common = source.merge(correct, on=keys, validate="one_to_one")
    common = common.merge(
        correct.assign(zone=correct.zone - 1).rename(columns={"corrected": "ahead"}),
        on=keys,
        validate="one_to_one",
    )
    means = common.groupby(["item", "zone"])[
        ["packaged", "corrected", "ahead", "prediction"]
    ].mean()
    return {
        "matched_trials": len(common),
        "matched_words": len(means),
        "readers": int(common.WorkerId.nunique()),
        "same_prediction_pearson": {
            v: float(pearsonr(means.prediction, means[v]).statistic)
            for v in ("packaged", "corrected", "ahead")
        },
    }


def run(result, fixture_only=False, alignment_corpus=None):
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
    captured = []
    if alignment_corpus is not None:
        digest_text = subject.digest_text

        def record(stimulus):
            response = digest_text(stimulus)
            captured.append(response["behavior"].values.copy())
            return response

        subject.digest_text = record
    score = bench(subject)
    report.update(
        {
            "benchmark": bench.identifier,
            "normalized": float(score),
            "raw_pearsonr": float(score.attrs["raw"]),
            "ceiling": float(bench.ceiling),
        }
    )
    if alignment_corpus is not None:
        if len(captured) != 1 or captured[0].shape != (len(bench.data.word),):
            raise ValueError("Unexpected public benchmark subject-call shape")
        report["alignment_sensitivity"] = alignment_raw(
            bench, captured[0], alignment_corpus
        )
    save(result, report)
    print(report, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--fixture-only", action="store_true")
    p.add_argument("--alignment-corpus", type=Path)
    a = p.parse_args()
    run(a.output, a.fixture_only, a.alignment_corpus)
