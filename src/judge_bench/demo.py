"""The offline demo: score the recorded answers again and write a page with all claims."""

import csv
import gzip
import html
import json
import tempfile
from pathlib import Path

from .core import write_json, write_jsonl
from .review import render
from .score import report

RECORDED = (
    "jev/direct",
    "luna/direct_guided",
    "luna/sgr",
    "terra/direct_guided",
    "terra/sgr",
    "deepseek-json/direct_guided",
    "deepseek-json/sgr",
)
# The page compares the judges with one call. The files hold all seven configurations.
PRIMARY = tuple(key for key in RECORDED if not key.endswith("/sgr"))

LABELS = {"jev/direct": "Jev / Native decision"}
for model, name in (("luna", "Luna"), ("terra", "Terra"), ("deepseek-json", "DeepSeek Flash")):
    LABELS[f"{model}/direct_guided"] = f"{name} / Direct"
    LABELS[f"{model}/sgr"] = f"{name} / SGR"

INTRODUCTION = """<p><strong>Jev versus one-call structured-output LLM judges.</strong>
Each judge receives the same full table, caption and claim, with comparable fixed instructions to check every condition against the evidence.
Jev returns Choice probabilities; code selects the most likely label. The LLMs return one JSON label with thinking disabled.
Neither path receives a separately generated plan or a prompt written for an individual case.</p>
<h2>The dataset</h2>
<p>TabFact contains human-written claims about Wikipedia tables. The input is a table, its caption and one claim.
The answer is ENTAILED if the whole claim follows from that source, or REFUTED if it is false. There is no unknown option.
Claims may require a cell lookup, counting rows, comparing values or checking several conditions together.
The supplied reference label is used only for scoring.</p>
<p>This sample contains 120 distinct tables: 60 entailed and 60 refuted claims, with 50 simple and 70 complex cases.
The evidence is bounded and inspectable, making it useful for comparing decision APIs without requiring generated explanations.
It does not represent every kind of evaluation.</p>
<h2>Recorded comparison</h2>
<p>{scores}.
{valid} Jev has the lowest measured cost and latency.
The sample was already observed; the results are exploratory, not a fresh holdout.</p>"""

LIMITS = """## Interpretation and limits

Each displayed judge makes one call against the full table and claim. Both interfaces receive comparable detailed instructions for decomposition, evidence checks and coverage. Equal call count does not imply equal internal computation. The LLMs return labels without explanations; Jev returns probabilities without findings.

Jev gets eight more claims right than Luna and ten more than DeepSeek, and two fewer than Terra. Paired 95% bootstrap intervals for Jev minus Luna and DeepSeek are positive; the interval against Terra crosses zero. The intervals are exploratory, unadjusted for multiple comparisons, and establish neither equivalence nor a validated replacement policy.

The 120 cases were already observed. Public-data exposure during training is unknown, and reference labels are retained even where ambiguous. This is table-claim verification, not a general test of answer quality. The LLM calls were interleaved; Jev ran separately. No retries, repairs or per-model prompt tuning were used.

Costs use recorded September 20, 2026 rates and usage, not invoices. Ranges reflect cache-accounting uncertainty. Service times exclude scheduling queues. All displayed configurations returned valid decisions on this run; that does not establish production reliability.

## Reproducibility

The page and report show 480 one-call evaluations across four configurations. The unchanged replay archive and machine-readable exports retain all 840 recorded evaluations and 1,200 calls, including additional workflows outside this comparison. No predictions, failures or measured results are removed from those exports.

The compact replay omits raw HTTP and provider request identifiers while preserving predictions, usage, costs and service timings. Future model calls require explicit live mode, keys and a budget.
"""


def build(out):
    """Write the page and the files to a new folder and return the path of the page."""
    out = Path(out)
    if out.exists():
        raise ValueError("Refusing to overwrite a demo; choose a new output directory")
    bundle = json.loads(gzip.decompress(Path(__file__).with_name("article.json.gz").read_bytes()))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        summary = replay(bundle, root)
        comparisons = jev_comparisons(summary)
        render(
            root,
            out,
            introduction=_introduction(summary, bundle["prompts"]),
            appendix=_appendix(comparisons),
            primary=PRIMARY,
            labels=LABELS,
        )
    _write_files(out, bundle, summary, comparisons)
    return str(out / "review.html")


def replay(bundle, root):
    """Score the recorded answers with the code of the live run."""
    for name in ("cases", "manifest"):
        write_json(root / f"{name}.json", bundle[name])
    for name in ("records", "calls"):
        write_jsonl(root / f"{name}.jsonl", bundle[name])
    summary = report(root)
    if summary != bundle["summary"]:
        raise ValueError("Bundled replay differs from the recorded summary")
    return summary


def jev_comparisons(summary):
    """Jev against every other configuration. A positive difference means that Jev is better."""
    jev = summary["arms"]["jev/direct"]
    result = {}
    for key in RECORDED[1:]:
        other = summary["arms"][key]
        # The summary compares in alphabetical order, so Jev can be on either side.
        a, b = sorted(("jev/direct", key))
        pair = summary["paired_comparisons"][f"{a} -> {b}"]
        jev_is_b = b == "jev/direct"
        low, high = pair["ci95"]
        known = not (other["unknown_cost_calls"] or jev["unknown_cost_calls"])
        result[key] = {
            "jev_minus_comparator": pair["estimate"] if jev_is_b else -pair["estimate"],
            "ci95": [low, high] if jev_is_b else [-high, -low],
            "jev_only_correct": pair["b_wins" if jev_is_b else "a_wins"],
            "comparator_only_correct": pair["a_wins" if jev_is_b else "b_wins"],
            "comparator_cost_over_jev": [
                other["known_cost_lower_usd"] / jev["known_cost_upper_usd"],
                other["known_cost_upper_usd"] / jev["known_cost_lower_usd"],
            ]
            if known and jev["known_cost_lower_usd"] > 0
            else None,
            "comparator_median_latency_over_jev": other["median_service_latency_s"]
            / jev["median_service_latency_s"],
        }
    return result


def _introduction(summary, prompts):
    arms = [summary["arms"][key] for key in PRIMARY]
    names = [LABELS[key].split(" / ")[0] for key in PRIMARY]
    order = [0, 1, 3, 2]  # The text names DeepSeek before Terra.
    scores = [f"{names[i]} {arms[i]['correct']}/{arms[i]['n']}" for i in order]
    text = f"{scores[0].replace(' ', ' scores ', 1)}, {', '.join(scores[1:3])} and {scores[3]}"
    valid = "All four configurations return 120 valid decisions."
    if any(arm["valid"] != 120 for arm in arms):
        raise ValueError("The introduction says that all answers are valid")
    page = INTRODUCTION.format(scores=text, valid=valid)
    page += "<details><summary>Inspect the frozen prompts</summary>"
    for stage, title in (("direct_guided", "Direct"), ("jev", "Jev: native decision")):
        page += f"<h3>{title}</h3><pre>{html.escape(prompts[stage])}</pre>"
    return page + "</details>"


def _difference(comparison):
    """Percentage points with the interval, for example `+6.67 [+0.83, +12.50]`."""
    low, high = comparison["ci95"]
    return f"{comparison['jev_minus_comparator'] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def _appendix(comparisons):
    page = "<h2>Native Jev: paired accuracy differences</h2><div class='scroll'><table><tr><th>Comparator</th><th>Jev − comparator, pp [95% CI]</th><th>Jev-only / comparator-only correct</th></tr>"
    for key in PRIMARY[1:]:
        c = comparisons[key]
        page += f"<tr><td>{html.escape(LABELS[key])}</td><td>{_difference(c)}</td><td>{c['jev_only_correct']} / {c['comparator_only_correct']}</td></tr>"
    page += "</table></div><details><summary>Interpretation and evidence limits</summary>"
    for paragraph in LIMITS.strip().split("\n\n"):
        tag = "h2" if paragraph.startswith("## ") else "p"
        page += f"<{tag}>{html.escape(paragraph.removeprefix('## '))}</{tag}>"
    return page + "</details>"


def _markdown(summary, comparisons):
    lines = [
        "# Jev versus structured-output LLM judges",
        "",
        "Recorded September 20, 2026. Offline replay of 120 cases; failures remain incorrect.",
        "",
        "| Model / mode | Correct | Valid | USD / 1,000 | Median service s |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in PRIMARY:
        s = summary["arms"][key]
        low, high = (s[f"known_cost_{side}_usd"] * 1000 / s["n"] for side in ("lower", "upper"))
        lines.append(
            f"| {LABELS[key]} | {s['correct']}/{s['n']} | {s['valid']}/{s['n']} | {low:.3f}–{high:.3f} | {s['median_service_latency_s']:.2f} |"
        )
    lines += [
        "",
        "## Native Jev versus each comparator",
        "",
        "Positive delta means Jev is more accurate. Intervals are exploratory paired page bootstrap (10,000 resamples), unadjusted for multiple comparisons.",
        "",
        "| Comparator | Jev accuracy delta, pp [95% CI] | Jev-only / comparator-only correct | Comparator cost / Jev | Comparator median latency / Jev |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in PRIMARY[1:]:
        c = comparisons[key]
        ratio = c["comparator_cost_over_jev"]
        cost = f"{ratio[0]:.1f}–{ratio[1]:.1f}×" if ratio else "unknown"
        lines.append(
            f"| {LABELS[key]} | {_difference(c)} | {c['jev_only_correct']} / {c['comparator_only_correct']} | {cost} | {c['comparator_median_latency_over_jev']:.1f}× |"
        )
    return "\n".join(lines) + "\n\n" + LIMITS


def _write_files(out, bundle, summary, comparisons):
    (out / "report.md").write_text(_markdown(summary, comparisons))
    write_json(out / "summary.json", summary)
    write_json(out / "jev-comparison.json", comparisons)
    for name in ("hypothesis", "prompts", "provenance", "cases"):
        write_json(out / f"{name}.json", bundle[name])
    gold = {c["id"]: c["gold"] for c in bundle["cases"]}
    fields = ["id", "model", "arm", "gold", "prediction", "status"]
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows({**r, "gold": gold[r["id"]]} for r in bundle["records"])
    license_file = Path(__file__).with_name("TABFACT_LICENSE.txt")
    (out / license_file.name).write_bytes(license_file.read_bytes())
