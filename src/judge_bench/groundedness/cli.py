"""Commands of the older groundedness experiment. Live runs need --live, keys and a budget."""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from ..core import load_models, read_jsonl
from .datasets import prepare, prepare_probes
from .report import report
from .runner import canaries, execute, execute_cascade, fit_and_freeze


def main(argv=None):
    parser = argparse.ArgumentParser(prog="judge-bench groundedness", description=__doc__)
    parser.add_argument("--models", default="config/groundedness/models.json")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Download pinned public datasets; no model calls")
    p.add_argument("--out", default="data")
    p = sub.add_parser(
        "probes", help="Freeze robustness candidates; transformed evidence requires human review"
    )
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="data/probes.jsonl")
    for command in ("preflight", "run", "cascade"):
        p = sub.add_parser(command)
        p.add_argument(
            "--live",
            action="store_true",
            required=True,
            help="Explicitly authorize this provider run",
        )
        p.add_argument("--out", required=True)
        p.add_argument("--budget-usd", type=float, required=True)
        p.add_argument(
            "--location",
            required=True,
            help="Actual EU client location/network; do not infer from timezone",
        )
        p.add_argument("--holiday-status", choices=["holiday", "not-holiday"])
        if command != "preflight":
            p.add_argument("--data", default="data")
            p.add_argument("--freeze")
        if command == "run":
            p.add_argument(
                "--phase",
                choices=["development", "calibration", "routing", "test", "repeat", "robustness"],
                required=True,
            )
            p.add_argument("--preflight", required=True)
            p.add_argument("--cache", choices=["off", "reuse"], default="off")
            p.add_argument("--block", type=int, choices=[1, 2, 3])
            p.add_argument("--probe-file", default="data/probes.jsonl")
    p = sub.add_parser("experiment", help="Run all stages under one shared spend ledger")
    p.add_argument("--live", action="store_true", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--preflight", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--prior-spend-usd", type=float, default=0)
    p.add_argument("--location", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--data", default="data")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--probes")
    p.add_argument("--out", default="runs/frozen.json")
    p = sub.add_parser("report")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--freeze")
    p.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args.out), indent=2))
        return
    if args.command == "probes":
        print(prepare_probes(args.data, args.out))
        return
    if args.command == "report":
        frozen = json.loads(Path(args.freeze).read_text()) if args.freeze else None
        print(report(args.runs, args.out, frozen=frozen, resamples=args.bootstrap))
        return
    _model_command(parser, args)


def _model_command(parser, args):
    models = load_models(args.models)
    if args.command == "freeze":
        result = fit_and_freeze(args.data, models, args.runs, args.out, args.probes)
        print(json.dumps({k: v["status"] for k, v in result["policies"].items()}, indent=2))
        return
    if args.budget_usd <= 0:
        parser.error("budget must be positive")
    load_dotenv(Path.cwd() / ".env", override=False)
    if args.command == "experiment":
        from .experiment import experiment

        print(
            asyncio.run(
                experiment(
                    args.data,
                    models,
                    args.preflight,
                    args.out,
                    args.budget_usd,
                    args.prior_spend_usd,
                    args.location,
                )
            )
        )
        return
    holiday = {None: None, "holiday": True, "not-holiday": False}[args.holiday_status]
    _run_phase(parser, args, models, holiday)


def _run_phase(parser, args, models, holiday):
    if args.command == "preflight":
        asyncio.run(
            execute(
                canaries(),
                models,
                args.out,
                phase="preflight",
                budget=args.budget_usd,
                location=args.location,
                holiday_status=holiday,
            )
        )
        return
    frozen = json.loads(Path(args.freeze).read_text()) if args.freeze else None
    cases = read_jsonl(Path(args.data) / "cases.jsonl")
    if args.command == "cascade":
        if not frozen:
            parser.error("cascade requires --freeze")
        asyncio.run(
            execute_cascade(
                [c for c in cases if c["split"] == "test"],
                models,
                frozen,
                args.out,
                budget=args.budget_usd,
                location=args.location,
                holiday_status=holiday,
            )
        )
        return
    _run_split(parser, args, models, holiday, frozen, cases)


def _run_split(parser, args, models, holiday, frozen, cases):
    if args.phase == "repeat" and not args.block:
        parser.error("repeat requires an explicit --block 1, 2 or 3, executed at separate times")
    subset = json.loads((Path(args.data) / "subsets.json").read_text())
    if args.phase == "robustness":
        cases = read_jsonl(args.probe_file)
    else:
        split = "test" if args.phase == "repeat" else args.phase
        cases = [c for c in cases if c["split"] == split]
    admission = json.loads(Path(args.preflight).read_text())
    asyncio.run(
        execute(
            cases,
            models,
            args.out,
            phase=args.phase,
            budget=args.budget_usd,
            location=args.location,
            preflight=admission,
            cache_mode=args.cache,
            block=args.block,
            repeat_ids=subset["repeat_ids"],
            holiday_status=holiday,
            frozen=frozen,
        )
    )
