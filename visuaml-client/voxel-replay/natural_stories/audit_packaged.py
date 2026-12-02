"""Verify packaged Brain-Score assumptions without importing them into RT analysis."""

from argparse import ArgumentParser
from hashlib import sha1
from pathlib import Path

import pandas as pd
import numpy as np
from netCDF4 import Dataset

from .common import CORE, LANGUAGE, PACKAGED_SHA1, save


def packaged(repo, path):
    if sha1(path.read_bytes()).hexdigest() != PACKAGED_SHA1:
        raise ValueError("Unexpected packaged assembly checksum.")
    rt = repo / "naturalstories_RTS"
    display = pd.read_csv(rt / "all_stories.tok", sep="\t", keep_default_na=False)
    with Dataset(path) as d:
        word = np.asarray(d["word"][:]).tolist()
        story = np.asarray(d["story_id"][:])
        zone = np.asarray(d["word_id"][:])
        sid = np.asarray(d["stimulus_id"][:])
        reader = np.asarray(d["subject_id"][:])
        times = np.asarray(d["data"][:].filled(np.nan))
        sentence_start = int((d["word_within_sentence_id"][:] == 1).sum())
    assert len(set(sid)) == len(sid)
    x, y = np.where(np.isfinite(times))
    table = pd.DataFrame({"item": story, "zone": zone, "word_pack": word})
    mapped = table.merge(
        display, on=["item", "zone"], how="left", validate="one_to_one"
    )
    p = pd.DataFrame(
        {"item": story[x], "zone": zone[x], "WorkerId": reader[y], "RT": times[x, y]}
    )
    corrected = pd.read_csv(
        rt / "processed_RTs.tsv", sep="\t", usecols=["item", "zone", "WorkerId", "RT"]
    )
    assert not corrected.duplicated(["item", "zone", "WorkerId"]).any()
    report = {}
    for shift in (-2, -1, 0, 1, 2):
        compare = p.assign(zone=p.zone + shift).merge(
            corrected, on=["item", "zone", "WorkerId", "RT"]
        )
        report[str(shift)] = {
            "all": len(compare),
            "by_story": {
                int(k): int(v) for k, v in compare.item.value_counts().items()
            },
        }
    return {
        "package_sha1": PACKAGED_SHA1,
        "language": LANGUAGE,
        "core": CORE,
        "words": len(word),
        "readers": len(reader),
        "nonmissing_rt": len(x),
        "sentence_starts": sentence_start,
        "unique_ids": True,
        "exact_display_word_matches": int((mapped.word_pack == mapped.word).sum()),
        "unmatched_positions": int(mapped.word.isna().sum()),
        "corrected_trial_matches_when_package_zone_shifted": report,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("assembly", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    receipt = packaged(a.corpus, a.assembly)
    save(a.output, receipt)
    print(receipt)
