"""Measure causal band interactions and identity-specific recall."""

from argparse import ArgumentParser
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import median


def score(condition, positive=1, negative=0):
    logits = condition["reads"]["target"]["logits"]
    return logits[positive] - logits[negative]


def canonical(condition):
    return all(condition["reads"][name]["exact"] for name in ("target", "archive"))


def summarize(receipt):
    rows = [row for row in receipt["results"] if "conditions" in row]
    bands = tuple(receipt["recurrent_bands"])
    lookup = [{(c["attention"], c["identity"], tuple(c["bands"])): c for c in row["conditions"]} for row in rows]
    arms, interactions, foil = {}, {}, {}
    for attention in (False, True):
        label = "half_attention" if attention else "no_attention"
        arms[label] = {}
        for size in range(len(bands) + 1):
            for group in combinations(bands, size):
                selected = [table[attention, "new", group] for table in lookup]
                strong = [cond for row, cond in zip(rows, selected, strict=True) if row["audit_qualified"]]
                arms[label]["+".join(group) or "none"] = {
                    "joint": sum(map(canonical, selected)),
                    "target_exact": sum(cond["reads"]["target"]["exact"] for cond in selected),
                    "archive_exact": sum(cond["reads"]["archive"]["exact"] for cond in selected),
                    "four_cue_joint": sum(all(read["exact"] for read in cond["reads"].values()) for cond in strong),
                    "median_target_shift": median(score(c) - score(table[attention, "new", ()])
                                                  for c, table in zip(selected, lookup, strict=True))
                                           if selected else None,
                }
        # If layer effects add, the full score would be the sum of
        # singleton changes. Pairwise interactions are a second-order
        # correction to that prediction, with no fitted coefficients.
        residuals = []
        for table in lookup:
            f = {group: score(table[attention, "new", group])
                 for n in range(len(bands) + 1) for group in combinations(bands, n)}
            additive = sum(f[(band,)] for band in bands) - 2 * f[()]
            pairwise = sum(f[pair] for pair in combinations(bands, 2)) - sum(f[(band,)] for band in bands) + f[()]
            residuals.append((abs(f[bands] - additive), abs(f[bands] - pairwise)))
        interactions[label] = {
            "mean_abs_additive_error": sum(a for a, _ in residuals) / len(residuals) if residuals else None,
            "mean_abs_pairwise_error": sum(b for _, b in residuals) / len(residuals) if residuals else None,
        }
    moderation = {}
    for group in [(band,) for band in bands] + [bands]:
        differences = [
            (score(table[True, "new", group]) - score(table[True, "new", ()]))
            - (score(table[False, "new", group]) - score(table[False, "new", ()]))
            for table in lookup
        ]
        moderation["+".join(group)] = {"median": median(differences) if differences else None,
                                       "positive": sum(value > 0. for value in differences)}
        contrast, two_way, foil_exact = [], 0, 0
        for row, table in zip(rows, lookup, strict=True):
            if not row["foil_qualified"]:
                continue
            base = score(table[True, "new", ()], 1, 2)
            desired = score(table[True, "new", group], 1, 2)
            other = table[True, "foil", group]
            opposite = score(other, 1, 2)
            contrast.append(desired - opposite)
            two_way += desired > base > opposite
            foil_exact += (other["reads"]["target"]["tokens"] == row["answer_ids"]["foil"]
                           and other["reads"]["archive"]["exact"])
        foil["+".join(group)] = {"cases": len(contrast), "positive": sum(value > 0 for value in contrast),
                                 "two_way_shift": two_way, "median_identity_contrast": median(contrast) if contrast else None,
                                 "foil_joint": foil_exact}
    warm_diff = sum(read["tokens"] != cond["warm"][name]["tokens"]
                    for row in rows for cond in row["conditions"] for name, read in cond["reads"].items())
    warm_gaps = [abs((cond["reads"]["target"]["logits"][1] - cond["reads"]["target"]["logits"][0])
                     - (cond["warm"]["target"]["logits"][1] - cond["warm"]["target"]["logits"][0]))
                 for row in rows for cond in row["conditions"]]
    norm_errors = [abs(foil_norm - new_norm) / new_norm for row in rows
                   for new_norm, foil_norm in row["recurrent_norms"].values() if new_norm]
    return {"checkpoint": receipt["checkpoint"], "attempted": len(receipt["results"]), "qualified": len(rows),
            "audit_qualified": sum(row["audit_qualified"] for row in rows),
            "foil_qualified": sum(row["foil_qualified"] for row in rows),
            "arms": arms, "interactions": interactions, "attention_modulation": moderation,
            "foil": foil, "warm_token_differences": warm_diff,
            "total_readbacks": sum(len(cond["reads"]) for row in rows for cond in row["conditions"]),
            "max_warm_target_gap_error": max(warm_gaps, default=None),
            "max_relative_foil_norm_error": max(norm_errors, default=None),
            "seconds": {mode: sum(row["seconds"][mode] for row in rows) for mode in ("serial", "warm")}}


def transfer_summary(receipts):
    discovery = receipts[0]
    candidates = tuple(discovery["recurrent_bands"])

    def plans(row):
        return {(item["identity"], tuple(item["bands"])): item for item in row["conditions"] if item["attention"]}

    def effect(table, band):
        return score(table["new", (band,)], 1, 2) - score(table["foil", (band,)], 1, 2)

    # Split on declared order, before exclusions. The second checkpoint
    # never participates in band selection.
    training = [plans(row) for row in discovery["results"][:6]
                if "conditions" in row and row["foil_qualified"]]
    if not training:
        return {"selected": None, "training": 0}
    training_scores = {band: median(effect(table, band) for table in training) for band in candidates}
    selected = max(candidates, key=training_scores.__getitem__)
    evaluation = []
    for receipt in receipts:
        holdout = [row for row in receipt["results"][6:] if "conditions" in row]
        tables = [plans(row) for row in holdout]
        effects = [effect(table, selected) for row, table in zip(holdout, tables, strict=True)
                   if row["foil_qualified"]]
        evaluation.append({
            "checkpoint": receipt["checkpoint"], "cases": len(tables), "foil_cases": len(effects),
            "positive_identity": sum(value > 0. for value in effects),
            "median_identity_effect": median(effects) if effects else None,
            "attention_only": sum(canonical(table["new", ()]) for table in tables),
            "selected_band": sum(canonical(table["new", (selected,)]) for table in tables),
            "all_bands": sum(canonical(table["new", candidates]) for table in tables),
        })
    return {"selected": selected, "training": len(training), "training_median_scores": training_scores,
            "heldout": evaluation}


def dose_summary(receipt):
    scopes = {}
    for label, metric, qualified in (("canonical", "joint", "canonical_qualified"),
                                     ("audited", "four_cue", "audit_qualified")):
        rows = [row for row in receipt["results"] if row.get(qualified)]
        minimum = []
        nonmonotone = {"attention_only": 0, "with_band": 0}
        for row in rows:
            before, after = (min((entry["dose"] for entry in row["observations"]
                                  if entry["restored"] == restored and entry[metric]), default=None)
                             for restored in (False, True))
            minimum.append({"entity": row["entity"], "attention_only": before, "with_band": after})
            for name, restored in (("attention_only", False), ("with_band", True)):
                outcomes = [entry[metric] for entry in row["observations"] if entry["restored"] == restored]
                nonmonotone[name] += any(a and not b for a, b in pairwise(outcomes))
        curves = [{"dose": dose,
                   "attention_only": sum(entry[metric] for row in rows for entry in row["observations"]
                                         if entry["dose"] == dose and not entry["restored"]),
                   "with_band": sum(entry[metric] for row in rows for entry in row["observations"]
                                    if entry["dose"] == dose and entry["restored"])}
                  for dose in receipt["doses"]]
        scopes[label] = {"cases": len(rows), "grid": curves, "minimum": minimum, "nonmonotone": nonmonotone}
    return {"checkpoint": receipt["checkpoint"], "band": receipt["band"], "scopes": scopes}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    parser.add_argument("--dose", action="store_true")
    args = parser.parse_args()
    receipts = [json.loads(path.read_text(encoding="utf8")) for path in args.receipts]
    result = ([dose_summary(receipt) for receipt in receipts] if args.dose else
              {"cohorts": [summarize(receipt) for receipt in receipts], "transfer": transfer_summary(receipts)})
    print(json.dumps(result, indent=2))
