"""Summarize exact recall, cache error, and warm replay costs."""

from argparse import ArgumentParser
import json
from pathlib import Path


def summarize_recall(data):
    summary = {}
    for route in ("own", "direct"):
        rows = [row["routes"][route] for row in data["results"]]
        route_summary = {}
        for mode in rows[0]:
            changed = [row["entity"] for row in data["results"]
                       if row["routes"][route][mode]["exact"] != row["routes"][route]["serial"]["exact"]]
            route_summary[mode] = {
                "accepted": sum(row[mode]["exact"] for row in rows),
                "acceptance_changes": changed,
                "token_differences": sum(row[mode]["token_differences"] for row in rows),
                "max_margin_error": max((row[mode]["max_margin_error"] for row in rows
                                         if row[mode]["max_margin_error"] is not None), default=None),
                "seconds": sum(row[mode]["seconds"] for row in rows),
            }
        summary[route] = route_summary
    return {"cases": len(data["results"]), "routes": summary,
            "terminal_state": {row["entity"]: row["terminal_state"] for row in data["results"]
                               if "terminal_state" in row}}


def summarize_partitions(data):
    rows = []
    for item in data["results"]:
        modes = {name: {"same_greedy_tail": mode["same_greedy_tail"], "seconds": mode["seconds"],
                        "max_logit_error": mode["max_logit_error"],
                        "max_relative_cache_error": max(mode["relative_cache_error"].values())}
                 for name, mode in item["modes"].items()}
        rows.append({"case": item["case"], "serial_seconds": item["serial_seconds"],
                     "modes": modes, "guarded": item["guarded"], "serial_total_seconds": item["serial_total_seconds"]})
    return {"checkpoint": data["checkpoint"], "cases": rows}


def summarize_guarded(data):
    routes = {}
    for route in ("own", "direct"):
        rows = [(row["entity"], row["routes"][route]) for row in data["results"]]
        routes[route] = {
            "accepted": sum(arm["exact"] for _, arm in rows),
            "acceptance_changes": [entity for entity, arm in rows if arm["exact"] != arm["serial_exact"]],
            "fallbacks": [entity for entity, arm in rows if arm["fallback"]],
            "token_differences": sum(arm["token_differences"] for _, arm in rows),
            "guarded_seconds": sum(arm["actual_seconds"] for _, arm in rows),
            "serial_seconds": sum(arm["serial_seconds"] for _, arm in rows),
        }
    return {"checkpoint": data["checkpoint"], "guard_margin": data["guard_margin"], "routes": routes}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--partitions", action="store_true")
    modes.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    report = summarize_partitions if args.partitions else summarize_guarded if args.guarded else summarize_recall
    print(json.dumps([report(json.loads(path.read_text(encoding="utf8"))) for path in args.receipts], indent=2))
