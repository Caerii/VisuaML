"""Score fixed, learned and program-derived audit plans on fresh authored rules."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from bench_compile_written_rules import instances
from collect_rule_audit_transfer import fresh_cases
from visuaml.fast_weights.boolean_rule import BooleanRule
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex
from visuaml.fast_weights.rule_audit import MASK_COUNT, ROWS, counterfactual_errors, optimal_audit, run_audit


BUDGETS = (1, 2, 4, 8)
FIXED = (7, 0, 1, 2, 4, 3, 5, 6)
SINGLETON = (0, 1, 2, 4, 7, 3, 5, 6)


def mask_for(answers):
    return sum((label == "A") << row for row, label in enumerate(answers))


def a_mask(program):
    return program.mask if program.positive_label == "A" else program.mask ^ 0xFF


def load_training(path):
    raw = path.read_bytes()
    source = json.loads(raw)
    bindings = {name: lits for name, _, _, lits, *_ in instances()}
    old_targets = {tuple(read["expected"] for read in sorted(entry["reads"], key=lambda r: r["valuation"]))
                   for group in source.values() for entry in group["direct"]}
    training = {}
    for model, evidence in source.items():
        for examples, mode in ((True, "infix_example"), (False, "infix_no_example")):
            errors = Counter()
            targets = {r["rule"]: mask_for([read["expected"] for read in sorted(
                r["reads"], key=lambda read: read["valuation"])]) for r in evidence["direct"]}
            for item in evidence["modes"][mode]["rows"]:
                if item["compile"]["error"] is not None:
                    continue
                program = BooleanRule.compile(json.loads(item["compile"]["text"]), notation="infix")
                if program.codes == bindings[item["rule"]]:
                    errors[a_mask(program) ^ targets[item["rule"]]] += 1
            training[model, examples] = errors
    return training, old_targets, sha256(raw).hexdigest()


def empirical_weights(errors):
    # The total uniform pseudocount equals one past candidate and gives every
    # unseen error support without letting the prior certify a program.
    return tuple(1 + MASK_COUNT * errors[i] for i in range(MASK_COUNT))


def mutant_weights(candidate):
    mutations = counterfactual_errors(candidate)
    return empirical_weights(Counter(mutations))


def pooled_ablations(weights):
    def covered_weight(row, checked):
        return sum(weight for error, weight in enumerate(weights)
                   if error & (1 << row) and not error & checked)

    marginal = tuple(sorted(range(ROWS), key=lambda row: (-covered_weight(row, 0), row)))
    greedy = []
    checked = 0
    while len(greedy) < ROWS:
        chosen = min((row for row in range(ROWS) if not checked & (1 << row)),
                     key=lambda row: (-covered_weight(row, checked), row))
        checked |= 1 << chosen
        greedy.append(chosen)
    return {"pooled_marginal": marginal, "pooled_greedy": tuple(greedy)}


def record(counts, error, spent, rejected):
    correct = error == 0
    counts.update(eligible=1, wrong_before=int(not correct), right_before=int(correct),
                  labels=spent, rejected=rejected, false_admitted=(int(not correct) - rejected))


def uniform(counts, error, budget):
    bad = error.bit_count()
    survivor = [comb(ROWS - bad, n) / comb(ROWS, n) for n in range(budget + 1)]
    record(counts, error, sum(survivor[:-1]), 1 - survivor[-1])


def evaluate(training_path, candidates):
    training, old_targets, training_hash = load_training(training_path)
    fresh = {item["id"]: item for item in fresh_cases()}
    assert not ({tuple(item["expected"]) for item in fresh.values()} & old_targets)
    result = {}
    for model, path in candidates.items():
        other = "9b" if model == "4b" else "4b"
        raw = path.read_bytes()
        receipt = json.loads(raw)
        by_group, rows = {}, []
        for examples in (True, False):
            cases = [item for item in receipt["rows"] if item["include_example"] == examples]
            assert len(cases) == len(fresh) and set(fresh) == {item["id"] for item in cases}
            own, cross = training[model, examples], training[other, examples]
            plans = {name: {b: optimal_audit(empirical_weights(hist), b) for b in BUDGETS}
                     for name, hist in (("learned_own", own), ("learned_cross", cross),
                                        ("learned_pool", own + cross))}
            ablations = pooled_ablations(empirical_weights(own + cross))
            strategies = (*plans, *ablations, "counterfactual", "all_match_first", "singletons_first", "uniform")
            totals = {b: {policy: Counter() for policy in strategies} for b in BUDGETS}
            excluded = Counter()
            for item in cases:
                reference = fresh[item["id"]]
                assert reference["expected"] == item["expected"] and reference["prompt"] == item["prompt"]
                candidate = item["candidate"]
                if candidate is None:
                    excluded["ill_typed"] += 1
                    continue
                if candidate["codes"] != item["codes"]:
                    excluded["binding_error"] += 1
                    continue
                predicted = a_mask(BooleanRule(tuple(candidate["codes"]), candidate["mask"],
                                               candidate["positive_label"]))
                # The planner sees the proposal and frozen historical priors.
                # Only the evaluator and the audit callback can see fresh labels.
                error = predicted ^ mask_for(reference["expected"])
                mutant_orders = {}
                for b in BUDGETS:
                    orders = {name: by_budget[b].order for name, by_budget in plans.items()}
                    orders.update({name: order[:b] for name, order in ablations.items()})
                    orders.update(counterfactual=optimal_audit(mutant_weights(predicted), b).order,
                                  all_match_first=FIXED[:b], singletons_first=SINGLETON[:b])
                    mutant_orders[b] = orders["counterfactual"]
                    for policy, order in orders.items():
                        spent, witness = run_audit(order, lambda row: bool(error & (1 << row)))
                        record(totals[b][policy], error, spent, int(witness is not None))
                    uniform(totals[b]["uniform"], error, b)
                rows.append({"id": item["id"], "example": examples, "candidate_a_mask": predicted,
                             "error_mask": error, "seen_in_own": error in own, "seen_in_cross": error in cross,
                             "counterfactual_orders": mutant_orders})
            assert all(total["false_admitted"] == 0 for total in totals[ROWS].values())
            by_group[str(examples)] = {"excluded": excluded, "train_own": own, "train_cross": cross,
                                       "learned_orders": {name: {b: p.order for b, p in group.items()}
                                                          for name, group in plans.items()},
                                       "ablation_orders": ablations,
                                       "totals": totals}
        result[model] = {"model": receipt["model"], "fresh_sha256": sha256(raw).hexdigest(),
                         "collector_sha256": receipt["source_sha256"], "groups": by_group,
                         "authors": receipt["rows"], "audit_rows": rows}
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"rules.audit_transfer.{model}", "motif",
                              "Prospective counterexamples for compiled Boolean rules",
                              tags=("versioned_rules", "counterexample_search", "transfer"),
                              evidence={"measurements": {
                                  flag: {str(b): counts for b, counts in group["totals"].items()}
                                  for flag, group in item["groups"].items()},
                                  "training_artifact": training_hash})
        for model, item in result.items()
    ])
    return {"training_sha256": training_hash, "evaluation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "models": result, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("fresh_4b", type=Path)
    parser.add_argument("fresh_9b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.training, {"4b": args.fresh_4b, "9b": args.fresh_9b})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
