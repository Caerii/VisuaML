"""Measure boundary overlap after an independently specified rule update."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from visuaml.fast_weights.monotone_audit import compose_boundaries, conjunction_boundary


def run(width=20):
    if width < 4 or width % 4:
        raise ValueError("Width must be a positive multiple of four.")
    part = width // 4
    first = (1 << (2 * part)) - 1
    second = first << part
    updated = second | (1 << (3 * part))
    a, b, changed = (conjunction_boundary(width, mask) for mask in (first, second, updated))
    result = {}
    for operation in ("and", "or"):
        old = compose_boundaries(a, b, width, operation)
        new = compose_boundaries(a, changed, width, operation)
        old_labels = {**dict.fromkeys(old.minimal_true, True), **dict.fromkeys(old.maximal_false, False)}
        new_labels = {**dict.fromkeys(new.minimal_true, True), **dict.fromkeys(new.maximal_false, False)}
        shared = old_labels.keys() & new_labels.keys()
        matched = sum(old_labels[row] == new_labels[row] for row in shared)
        # These are the exact candidate outputs. Reuse of external labels also
        # requires an independently established invariant across the update.
        masked = []
        for row in shared:
            stable = row & first == first
            if (operation == "and" and not stable) or (operation == "or" and stable):
                masked.append(row)
                old_authority = (stable and row & second == second) if operation == "and" else (stable or row & second == second)
                new_authority = (stable and row & updated == updated) if operation == "and" else (stable or row & updated == updated)
                assert old_authority == new_authority == old_labels[row] == new_labels[row]
        result[operation] = {"old_boundary": len(old.rows), "new_boundary": len(new.rows),
                             "shared_rows": len(shared), "shared_same_candidate_label": matched,
                             "shared_changed_candidate_label": len(shared) - matched,
                             "new_rows": len(new_labels) - len(shared),
                             "masked_shared_rows": len(masked),
                             "masked_rows": sorted(masked),
                             "remaining_authority_checks": len(new.rows) - len(masked)}
    return {"width": width, "old_components": [first, second], "updated_component": updated,
            "results": result, "scope": "reuse conditional on verified stable component and unchanged composition"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
