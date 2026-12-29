"""Score a recorded run from its files, without a network. An error counts as a wrong answer."""

import json
import statistics
from itertools import combinations
from pathlib import Path

from .adapters import cost_bounds
from .core import read_jsonl, write_json
from .uncertainty import cluster_mean_interval

NOT_ATTEMPTED = {"status": "not_attempted", "prediction": None, "calls": []}


def report(root):
    """Write summary.json and report.md next to the records and return the summary."""
    root = Path(root)
    cases = json.loads((root / "cases.json").read_text())
    jobs = json.loads((root / "manifest.json").read_text())["jobs"]
    records = _read(root / "records.jsonl")
    calls = {c["call_id"]: c for c in _read(root / "calls.jsonl")}
    by_key = {(r["model"], r["arm"], r["id"]): r for r in records}
    if len(by_key) != len(records):
        raise ValueError("Duplicate evaluation record")

    arms, answers = {}, {}
    for name, arm in sorted({(j["model"], j["arm"]) for j in jobs}):
        rows = [by_key.get((name, arm, c["id"]), NOT_ATTEMPTED) for c in cases]
        right = [
            int(r["status"] == "ok" and r["prediction"] == c["gold"])
            for r, c in zip(rows, cases, strict=True)
        ]
        arms[f"{name}/{arm}"] = _score(cases, rows, right, calls)
        answers[f"{name}/{arm}"] = right, [r["prediction"] for r in rows]

    pages = [c["source_url"] for c in cases]
    summary = {
        "arms": arms,
        "paired_comparisons": {
            f"{a} -> {b}": _compare(answers[a], answers[b], pages) for a, b in combinations(arms, 2)
        },
        "unique_actual_requests": len(calls),
        "missing_records": len(jobs) - len(records),
        "note": "All failures incorrect; one page/table per case. Paired page bootstrap, 10000 resamples; exploratory unadjusted intervals. Service latency sums requests and excludes queues.",
    }
    if any(key.endswith("/hybrid") for key in arms):
        summary["note"] += " Hybrid totals include shared planning; actual requests count it once."
    write_json(root / "summary.json", summary)
    (root / "report.md").write_text(_markdown(summary))
    return summary


def _read(path):
    return read_jsonl(path) if path.exists() else []


def _score(cases, rows, right, calls):
    used = [calls[call_id] for r in rows for call_id in r["calls"]]
    bounds = [cost_bounds(c) for c in used]
    seconds = [sum(calls[call_id]["latency_s"] for call_id in r["calls"]) for r in rows]
    channels = {}
    for case, ok in zip(cases, right, strict=True):
        channel = channels.setdefault(case["channel"], {"correct": 0, "n": 0})
        channel["correct"] += ok
        channel["n"] += 1
    return {
        "correct": sum(right),
        "n": len(cases),
        "valid": sum(r["status"] == "ok" for r in rows),
        "accuracy": cluster_mean_interval(right, [c["source_url"] for c in cases]),
        "attributed_requests": len(used),
        "known_cost_lower_usd": sum(low for low, _ in bounds if low is not None),
        "known_cost_upper_usd": sum(high for _, high in bounds if high is not None),
        "unknown_cost_calls": sum(low is None for low, _ in bounds),
        "median_service_latency_s": statistics.median(seconds),
        "p95_service_latency_s": sorted(seconds)[min(len(seconds) - 1, int(0.95 * len(seconds)))],
        "by_channel": dict(sorted(channels.items())),
    }


def _compare(a, b, pages):
    """How often b is right where a is wrong, and the reverse, on the same claims."""
    (right_a, answers_a), (right_b, answers_b) = a, b
    delta = [y - x for x, y in zip(right_a, right_b, strict=True)]
    return {
        **cluster_mean_interval(delta, pages),
        "b_wins": delta.count(1),
        "a_wins": delta.count(-1),
        "valid_prediction_disagreements": sum(
            x is not None and y is not None and x != y
            for x, y in zip(answers_a, answers_b, strict=True)
        ),
    }


def _markdown(summary):
    lines = [
        "# TabFact direct / SGR comparison",
        "",
        summary["note"],
        "",
        "| Model / mode | Correct | Valid | Cost USD bounds (known calls) | Unknown cost calls | Median service s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, s in summary["arms"].items():
        lines.append(
            f"| {key} | {s['correct']}/{s['n']} | {s['valid']}/{s['n']} | {s['known_cost_lower_usd']:.4f}–{s['known_cost_upper_usd']:.4f} | {s['unknown_cost_calls']} | {s['median_service_latency_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"
