"""Summarize a private donor-free fast-weight receipt without loading a model."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, median
from time import sleep

CANONICAL = tuple(f"country-{i}" for i in range(1, 11)) + tuple(f"dual-{i}" for i in range(1, 5))
RETENTION = ("standard", "paraphrase", "intervening_sentence", "unrelated_records")
METHODS = ("clean", "gradient", "protected_once", "protected_live", "random", "prompt", "residual")
ORACLES = ("whole_selected", "donor_conditioned_rank_one_or_two")
ELIGIBILITY_EXCLUSIONS = {"target_tokenization", "recall_tokenization", "clean_behavior"}
MARGIN = .5
COHORT_SIZE = 8


def read_receipt(path):
    # Active runs overwrite their receipt after each case. Allow the writer to
    # finish if our first read catches partial JSON.
    for attempt in range(6):
        try:
            raw = path.read_bytes()
            return json.loads(raw), sha256(raw).hexdigest()
        except (FileNotFoundError, json.JSONDecodeError):
            if attempt == 5:
                raise
            sleep(.2)


def expect(condition, label):
    if not condition:
        raise ValueError(label)


def retained(reply):
    return {"standard": reply["code"], **reply["retention_probes"]}


def eligible(clean, expected_answers):
    return (len(clean["answers"]) == expected_answers and clean["code"]["exact"] is True
            and all(answer["token"] == answer["original"] for answer in clean["answers"]))


def result_metrics(reply, clean, label):
    answers = reply["answers"]
    clean_answers = clean["answers"]
    expect(len(answers) == len(clean_answers) and len(answers) > 0, f"{label}: output count changed")
    margins = []
    first, bounded = [], []
    for answer, before in zip(answers, clean_answers, strict=True):
        expect((answer["target"], answer["original"]) == (before["target"], before["original"]),
               f"{label}: target/original IDs changed")
        margin = answer["margin"]
        exact = answer["token"] == answer["target"]
        expect(type(margin) in (float, int) and isfinite(margin), f"{label}: non-finite margin")
        expect(exact == answer["exact"] and not (margin > 0 and not exact) and not (margin < 0 and exact),
               f"{label}: greedy token and full-vocabulary margin disagree")
        expect(answer["top_rival"] != answer["target"], f"{label}: rival equals target")
        if exact:
            text, continuation = answer["text"], answer["continued_text"]
            tail = continuation[len(text):].lstrip(" ")
            complete = continuation.startswith(text) and (not tail or tail[0] in ".!?\u2026\u3002\u3001\r\n")
            expect(complete == answer["bounded_answer"], f"{label}: bounded answer rule disagrees")
        margins.append(margin)
        first.append(exact)
        bounded.append(answer["bounded_answer"] is True)
    expect(set(reply["retention_probes"]) == set(RETENTION[1:]), f"{label}: wrong held probe set")
    actual = retained(reply)
    expected = clean["code"]["tokens"]
    code = {}
    for probe in RETENTION:
        tokens = actual[probe]["tokens"]
        exact = tokens == expected
        expect(exact == actual[probe]["exact"], f"{label}: {probe} exact flag disagrees with clean token IDs")
        code[probe] = exact
    expect(reply["held_code"] == actual["paraphrase"], f"{label}: held_code is not the paraphrase alias")
    return {
        "full_vocabulary_margins": margins,
        "strict_margin": min(margins) >= MARGIN,
        "first_token": all(first),
        "bounded_complete": all(bounded),
        "all_held_code": all(code[probe] for probe in RETENTION[1:]),
        "code": code,
    }


def audit_rows(document):
    acceptance = document["acceptance"]
    expect(document["goal"] == acceptance["fact_margin"] == MARGIN, "threshold differs from 0.5")
    expect(acceptance["cohort"] == "first eight eligible singles in fixture order", "cohort rule changed")
    expect(acceptance["fact_successes"] == 6 and acceptance["required_exact_codes"] == 8, "pass bar changed")
    fixtures = document["fixtures"]
    fixture_ids = tuple(item["id"] for item in fixtures)
    fixture_set = set(fixture_ids)
    expect(len(fixture_set) == len(fixture_ids) and tuple(i for i in CANONICAL if i in fixture_set) == fixture_ids,
           "fixture list is not an ordered unique subset of the canonical list")
    rows = document["rows"]
    row_ids = tuple(row["id"] for row in rows)
    expect(row_ids == fixture_ids[:len(rows)], "rows do not form an exact prefix of the declared fixture order")
    good, rejected, oracles_excluded = {}, [], []
    for fixture, row in zip(fixtures, rows):
        case = row["id"]
        expected_count = 1 if case.startswith("country-") else 2
        expect(len(fixture["outputs"]) == expected_count, f"{case}: wrong number of declared targets")
        excluded = row.get("excluded")
        if excluded is not None:
            expect("arms" not in row, f"{case}: excluded row also contains arms")
            if excluded == "clean_behavior":
                expect(not eligible(row["clean"], expected_count), f"{case}: excluded despite qualifying clean behavior")
            rejected.append({"case": case, "reason": excluded,
                             "preregistered_eligibility_exclusion": excluded in ELIGIBILITY_EXCLUSIONS})
            continue
        expect(set(row["arms"]) == set(METHODS), f"{case}: missing or unexpected comparison arms")
        clean = row["arms"]["clean"]
        expect(eligible(clean, expected_count), f"{case}: edited despite failing clean eligibility")
        data = {arm: result_metrics(row["arms"][arm], clean, f"{case}/{arm}") for arm in METHODS}
        oracle = row["oracle"]
        if "excluded" in oracle:
            oracles_excluded.append({"case": case, "reason": oracle["excluded"]})
        else:
            data.update({arm: result_metrics(oracle[arm], clean, f"{case}/{arm}") for arm in ORACLES})
        good[case] = data
    return fixture_ids, row_ids, good, rejected, oracles_excluded


def arm_summary(cases, measured):
    result = {}
    for arm in METHODS + ORACLES:
        present = [case for case in cases if arm in measured[case]]
        choices = [measured[case][arm] for case in present]
        code = {}
        for probe in RETENTION:
            pairs = [(measured[case]["clean"]["code"][probe], measured[case][arm]["code"][probe])
                     for case in present]
            gain = sum(not before and after for before, after in pairs)
            loss = sum(before and not after for before, after in pairs)
            code[probe] = {
                "eligible_cases_measured": len(pairs),
                "exact": sum(after for _, after in pairs),
                "clean_exact": sum(before for before, _ in pairs),
                "clean_exact_preserved": sum(before and after for before, after in pairs),
                "clean_exact_lost": loss, "clean_failure_recovered": gain, "net_change": gain-loss,
            }
        result[arm] = {
            "measured": len(present), "missing": [case for case in cases if case not in present],
            "strict_margin_ge_0_5": sum(obj["strict_margin"] for obj in choices),
            "greedy_first_token": sum(obj["first_token"] for obj in choices),
            "bounded_complete": sum(obj["bounded_complete"] for obj in choices),
            "all_held_code_exact": sum(obj["all_held_code"] for obj in choices),
            "by_code_probe": code,
            "per_case": {case: measured[case][arm] for case in present},
        }
    return result


def norm_comparison(rows, measured):
    comparisons = {}
    primary = "protected_live"
    for method, scope in (
        ("random", "same protected address basis, random coefficients scaled to the live-edit coefficient norm"),
        ("protected_once", "same protected address basis, separately solved coefficient dose"),
        ("gradient", "unprotected address basis, separately solved coefficient dose"),
    ):
        pairs = []
        for row in rows:
            case = row["id"]
            if case not in measured:
                continue
            live, control = row["arms"][primary], row["arms"][method]
            norms = (live["norm"], control["norm"])
            expect(all(type(n) in (float, int) and isfinite(n) and n >= 0 for n in norms),
                   f"{case}/{method}: invalid coefficient norm")
            differences = [(x-y) for x, y in zip(measured[case][primary]["full_vocabulary_margins"],
                                                 measured[case][method]["full_vocabulary_margins"], strict=True)]
            dose_match = isclose(*norms, rel_tol=1e-6, abs_tol=1e-8)
            pairs.append({
                "case": case, "live_coefficient_norm": norms[0], "comparison_coefficient_norm": norms[1],
                "same_coefficient_norm": dose_match, "zero_edit": max(norms) <= 1e-8,
                "live_minus_comparison_margin": differences,
                "live_strict": measured[case][primary]["strict_margin"],
                "comparison_strict": measured[case][method]["strict_margin"],
            })
        margins = [min(row["live_minus_comparison_margin"]) for row in pairs]
        comparisons[method] = {
            "scope": scope, "pairs": len(pairs), "dose_matched": sum(row["same_coefficient_norm"] for row in pairs),
            "nonzero_dose_matched": sum(row["same_coefficient_norm"] and not row["zero_edit"] for row in pairs),
            "median_worst_output_margin_delta": median(margins) if margins else None,
            "strict_win_loss_tie": [
                sum(row["live_strict"] > row["comparison_strict"] for row in pairs),
                sum(row["live_strict"] < row["comparison_strict"] for row in pairs),
                sum(row["live_strict"] == row["comparison_strict"] for row in pairs),
            ],
            "per_case": pairs,
        }
    comparisons["unmatched_references"] = {
        "prompt": "changes question text and positions",
        "residual": "edits the LM-head input in distinct units",
        "donor_oracles": "use donor state, separately frozen and scored",
    }
    return comparisons


def trajectory_summary(rows, measured, expected_heads):
    result = {}
    heads = [tuple(head) for head in expected_heads]
    expect(len(heads) == len(set(heads)) and len(heads) > 0, "head list is empty or has duplicates")
    for probe in ("target", "protected"):
        items = []
        for row in rows:
            case = row["id"]
            if case not in measured:
                continue
            trajectory = row["arms"]["protected_live"]["trajectory"]
            picked = [item for item in trajectory if item["probe"] == probe]
            expect([tuple(item["head"]) for item in picked] == heads, f"{case}/{probe}: trajectory heads differ")
            for item in picked:
                metrics = {field: item[field] for field in ("frozen_max_read_change", "live_max_read_change", "forecast_error")}
                expect(all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in metrics.values()),
                       f"{case}/{probe}: invalid trajectory metric")
                # The difference of the largest norms cannot exceed the largest
                # vector difference across matched steps.
                gap = abs(metrics["live_max_read_change"]-metrics["frozen_max_read_change"])
                expect(gap <= metrics["forecast_error"]+1e-6, f"{case}/{probe}: peak-gap inequality violated")
                items.append({"case": case, "head": item["head"], **metrics,
                              "absolute_peak_gap": gap, "operand_drift": item["operand_drift"]})
        summary = {"case_head_records": len(items)}
        for field in ("forecast_error", "absolute_peak_gap", "frozen_max_read_change", "live_max_read_change"):
            example = max(items, key=lambda item: item[field]) if items else None
            summary[f"max_{field}"] = None if example is None else {
                "value": example[field], "case": example["case"], "head": example["head"],
            }
        if items:
            summary["median_forecast_error"] = median(item["forecast_error"] for item in items)
        result[probe] = summary
    return result


def summarize(document, raw_hash, source_hash):
    fixtures, row_ids, good, rejected, oracles_excluded = audit_rows(document)
    canonical = fixtures == CANONICAL
    eligible_singles = [case for case in good if case.startswith("country-")]
    primary = eligible_singles[:COHORT_SIZE]
    candidates = CANONICAL[:CANONICAL.index(primary[-1])+1] if len(primary) == COHORT_SIZE else CANONICAL[:10]
    invalid_exclusions = [item["case"] for item in rejected
                          if item["case"] in candidates and not item["preregistered_eligibility_exclusion"]]
    primary_ready = canonical and len(primary) == COHORT_SIZE and not invalid_exclusions
    primary_data = arm_summary(primary, good)
    main = primary_data["protected_live"]
    strict, standard = main["strict_margin_ge_0_5"], main["by_code_probe"]["standard"]["exact"]
    can_bound = canonical and not invalid_exclusions
    prospective = strict+COHORT_SIZE-len(primary) if can_bound else None
    return {
        "receipt_sha256": raw_hash, "receipt_source_sha256": document["source_sha256"],
        "local_source_matches_receipt": source_hash == document["source_sha256"],
        "checkpoint": document["checkpoint"], "environment": document["environment"],
        "state_budget": document["state_budget"], "time_step_radius": document["time_step_radius"],
        "canonical_fixture_order": canonical, "declared_fixture_ids": fixtures,
        "ordered_fixture_sha256": sha256(json.dumps(document["fixtures"], separators=(",", ":"),
                                                   sort_keys=True).encode("ascii")).hexdigest(),
        "primary_ids_sha256": sha256(json.dumps(primary, separators=(",", ":"))
                                      .encode("ascii")).hexdigest() if primary_ready else None,
        "observed_row_ids": row_ids, "pending_rows": fixtures[len(row_ids):],
        "run_complete": canonical and len(row_ids) == len(CANONICAL),
        "eligible_singles_in_order": eligible_singles, "exclusions": rejected,
        "excluded_oracles": oracles_excluded, "first_eight_eligible_so_far": primary,
        "first_eight_cohort_ready": primary_ready, "unrecognized_exclusions_affecting_primary": invalid_exclusions,
        "registered_acceptance": {
            "rule": document["acceptance"],
            "strict_fact_successes": strict, "standard_exact_codes": standard,
            "unfilled_cohort_slots": COHORT_SIZE-len(primary),
            "maximum_strict_if_remaining_succeed": prospective,
            "fact_threshold_still_possible": None if prospective is None else prospective >= 6,
            "outcome": None if not primary_ready else "pass" if strict >= 6 and standard == 8 else "fail",
        },
        "primary": primary_data,
        "other_singles": arm_summary(eligible_singles[COHORT_SIZE:], good),
        "dual": arm_summary([case for case in good if case.startswith("dual-")], good),
        "primary_coefficient_control_comparisons": norm_comparison(
            document["rows"], {case: good[case] for case in primary}),
        "primary_live_against_frozen": trajectory_summary(
            document["rows"], {case: good[case] for case in primary}, document["selected_heads"]),
        "limitations": [
            "Prefix, thresholds, greedy agreement, and code retention are audited from the receipt. Raw logits are absent so the vocabulary-wide rival search is not independently replayed.",
            "A full-vocabulary margin is target logit minus the strongest alternative, not a probability. Bounded complete uses three greedy tokens and a punctuation/end boundary.",
            "The random arm shares the protected address basis and coefficient norm and supplies one content-direction control per case. An independently address-and-content isotropic arm and a fixed dose ladder were not recorded.",
            "Code retention comparisons count losses and recoveries relative to each case's clean behavior. The standard probe is an optimization guard, while the three held probes are separate.",
            "Live/frozen errors compare read-vector norms across aligned steps. They do not compare logits or bound the nonlinear continuation.",
        ],
    }


def capacity_summary(document, digest):
    def groups(rows, fields):
        out = defaultdict(list)
        for row in rows:
            out[tuple(row[key] for key in fields)].append(row)
        return [(dict(zip(fields, key, strict=True)), values) for key, values in sorted(out.items())]

    def cell(config, rows, stacked):
        errors = [row["target_error"] for row in rows]
        guard = "largest_guard_error" if stacked else "protected_error"
        irreducible = "unbudgeted_residual" if stacked else "irreducible_residual"
        norms = [row["minimum_norm"] for row in rows if row["minimum_norm"] is not None]
        return {
            **config, "rows": len(rows), "median_target_error": median(errors),
            "target_error_le_1e_6": sum(error <= 1e-6 for error in errors),
            "median_minimum_norm_when_reported": median(norms) if norms else None,
            "minimum_norm_missing": len(rows)-len(norms),
            "median_unbudgeted_residual": median(row[irreducible] for row in rows),
            "max_guard_error": max(row[guard] for row in rows),
        }

    single = document["rows"]
    stacked = document.get("stacked_heads", [])
    output = {
        "receipt_sha256": digest, "single_head_rows": len(single), "stacked_head_rows": len(stacked),
        "conflicting_repeated_key_residual": document["conflicting_repeated_key_residual"],
        "single_by_associations_guards_collision_rank_budget": [
            cell(config, rows, False) for config, rows in
            groups(single, ("associations", "guards", "collision", "rank_cap", "budget"))
        ],
        "stacked_by_heads": [cell(config, rows, True) for config, rows in groups(stacked, ("heads",))],
        "stacked_by_matched_configuration": [
            cell(config, rows, True) for config, rows in
            groups(stacked, ("associations", "guards_per_head", "collision", "rank_per_head", "budget", "heads"))
        ],
        "scope": "Synthetic constrained linear solves. Compare matched configuration cells before interpreting pooled head counts. Increased head count can change geometry and capacity together.",
    }
    if stacked:
        output["max_stacked_independent_check_error"] = max(row["independent_check_error"] for row in stacked)
    return output


def retention_summary(document, digest):
    traces = document["traces"]
    forecast_rows = []
    precision = defaultdict(list)
    seen = set()
    for trace in traces:
        label = trace["trace"]
        expect(label not in seen, f"duplicate retention trace {label}")
        seen.add(label)
        for name, scores in trace["precision"].items():
            precision[name].append(scores)
        trace_queries = set()
        for row in trace["forecasts"]:
            query = row["cut"], row["horizon"]
            expect(query not in trace_queries, f"{label}: duplicate cut/horizon")
            trace_queries.add(query)
            actual = row["actual"]
            expect(bool(actual) and all(type(v) in (int, float) and isfinite(v) for v in actual),
                   f"{label}: missing or non-finite retention actuals")
            methods = {}
            for name, values in row.items():
                if name == "actual" or not isinstance(values, list):
                    continue
                expect(len(values) == len(actual) and all(type(v) in (int, float) and isfinite(v) for v in values),
                       f"{label}/{name}: invalid forecasts")
                methods[name] = [abs(a-b) for a, b in zip(actual, values, strict=True)]
            forecast_rows.append({"trace": label, "cut": row["cut"], "horizon": row["horizon"], "errors": methods})

    def band(rows):
        methods = sorted({method for row in rows for method in row["errors"]})
        metrics = {}
        for method in methods:
            complete = [row for row in rows if method in row["errors"]]
            absolute_errors = [delta for row in complete for delta in row["errors"][method]]
            metrics[method] = {
                "rows": len(complete), "scalar_forecasts": len(absolute_errors),
                "mean_absolute_error": fmean(absolute_errors) if absolute_errors else None,
                "median_absolute_error": median(absolute_errors) if absolute_errors else None,
                "root_mean_squared_error": sqrt(fmean(v*v for v in absolute_errors)) if absolute_errors else None,
            }

        compare = {}
        for other in methods:
            if other == "mean_operator":
                continue
            pairs = [(fmean(row["errors"]["mean_operator"]), fmean(row["errors"][other]))
                     for row in rows if "mean_operator" in row["errors"] and other in row["errors"]]
            strict = [(left, right) for left, right in pairs if not isclose(left, right, rel_tol=1e-8, abs_tol=1e-12)]
            compare[other] = {
                "matched_trace_cut_horizon_rows": len(pairs),
                "mean_operator_win_loss_tie": [
                    sum(left < right for left, right in strict),
                    sum(left > right for left, right in strict),
                    len(pairs)-len(strict),
                ],
                "median_operator_minus_baseline_mae": median(left-right for left, right in pairs) if pairs else None,
            }
        return {"methods": metrics, "matched_mean_operator_against": compare}

    horizon = defaultdict(list)
    for row in forecast_rows:
        horizon[row["horizon"]].append(row)
    return {
        "receipt_sha256": digest, "traces": len(traces), "forecast_rows": len(forecast_rows),
        "pooled": band(forecast_rows),
        "by_horizon": {steps: band(rows) for steps, rows in sorted(horizon.items())},
        "precision_reconstruction": {
            name: {
                "traces": len(rows),
                "median_relative_read_rmse": median(row["relative_read_rmse"] for row in rows),
                "max_relative_read_rmse": max(row["relative_read_rmse"] for row in rows),
                "max_last_read_l2": max(row["last_read_l2"] for row in rows),
            } for name, rows in precision.items()
        },
        "scope": "Pairing is by the same trace, cut, horizon, and provided directions. These forecast errors describe measured retention traces, not downstream target logits or learned capability.",
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("qwen_donor_free_memory.py"))
    parser.add_argument("--output", type=Path, help="Write the aggregate to an explicit path")
    parser.add_argument("--require-complete", action="store_true", help="Exit nonzero unless all canonical rows exist")
    parser.add_argument("--capacity", type=Path, help="Optional private R2 constrained-capacity receipt")
    parser.add_argument("--retention", type=Path, help="Optional private R5 retention-forecast receipt")
    args = parser.parse_args()
    data, digest = read_receipt(args.receipt)
    source = None
    if args.source.is_file():
        raw = args.source.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        alternatives = [sha256(form).hexdigest() for form in (raw, lf, lf.replace(b"\n", b"\r\n"))]
        expected = data.get("source_sha256")
        source = expected if expected in alternatives else alternatives[0]
    report = summarize(data, digest, source)
    if args.capacity:
        report["R2_capacity"] = capacity_summary(*read_receipt(args.capacity))
    if args.retention:
        report["R5_retention"] = retention_summary(*read_receipt(args.retention))
    output = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8", newline="\n")
    else:
        print(output, end="")
    if args.require_complete and not report["run_complete"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
