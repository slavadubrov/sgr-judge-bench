"""Replay the recorded answers of four judges on 120 table claims, or run judges yourself."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .core import load_models


def main():
    if sys.argv[1:2] == ["groundedness"]:
        try:
            from .groundedness.cli import main as groundedness
        except ModuleNotFoundError as error:
            sys.exit(f"{error}. Install the extra: uv sync --locked --extra groundedness")
        return groundedness(sys.argv[2:])

    parser = argparse.ArgumentParser(prog="judge-bench", description=__doc__)
    sub = parser.add_subparsers(required=True, metavar="command")

    p = sub.add_parser("demo", help="write a page with all recorded answers (offline, free)")
    p.add_argument("--out", default="work/demo", help="a new folder (default: work/demo)")
    p.set_defaults(command=_demo)

    p = sub.add_parser("run", help="ask real models (needs API keys and a budget)")
    p.add_argument("--live", action="store_true", required=True, help="confirms a paid run")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--cases", help="a JSON file with claims, for example cases.json of the demo"
    )
    source.add_argument(
        "--canaries", action="store_true", help="three small claims, to test the keys"
    )
    p.add_argument("--out", required=True, help="a new folder")
    p.add_argument(
        "--budget-usd", type=float, required=True, help="the run stops asking at this limit"
    )
    p.add_argument("--models", default="config/article.json", help="model settings and prices")
    p.add_argument("--hybrid", action="store_true", help="also give Jev the checks of the planner")
    p.add_argument("--planner", default="terra", help="who writes the checks for --hybrid")
    p.add_argument("--short-prompt", action="store_true", help="also ask with a shorter prompt")
    p.set_defaults(command=_run)

    p = sub.add_parser("report", help="score a finished or interrupted run again (offline)")
    p.add_argument("--run", required=True)
    p.set_defaults(command=_report)

    p = sub.add_parser("prepare", help="draw a new sample from a clone of the TabFact repository")
    p.add_argument("--upstream", required=True)
    p.add_argument("--exclude", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20260925)
    p.add_argument("--simple-per-label", type=int, default=25)
    p.add_argument("--complex-per-label", type=int, default=35)
    p.set_defaults(command=_prepare)

    sub.add_parser("groundedness", help="an older experiment on RAGTruth and ANLI")

    args = parser.parse_args()
    args.command(parser, args)


def _demo(parser, args):
    from .demo import build

    print(build(args.out))


def _run(parser, args):
    from .tabfact import canaries, load_cases, missing_keys, run

    models = load_models(args.models)
    load_dotenv(Path.cwd() / ".env", override=False)
    if missing := missing_keys(models):
        parser.error(f"Set these variables in .env or in the shell: {', '.join(missing)}")
    summary = asyncio.run(
        run(
            canaries() if args.canaries else load_cases(args.cases),
            models,
            args.out,
            args.budget_usd,
            planner=args.planner,
            include_hybrid=args.hybrid,
            include_prompt_control=args.short_prompt,
            phase="preflight" if args.canaries else "test",
        )
    )
    for name, arm in summary["arms"].items():
        print(f"{name}: {arm['correct']} of {arm['n']} right")
    print(f"Details: {Path(args.out) / 'summary.json'}")


def _report(parser, args):
    from .score import report

    print(json.dumps(report(args.run), indent=2))


def _prepare(parser, args):
    from .tabfact_data import prepare

    prepare(
        Path(args.upstream),
        Path(args.out),
        args.exclude,
        args.seed,
        args.simple_per_label,
        args.complex_per_label,
    )


if __name__ == "__main__":
    main()
