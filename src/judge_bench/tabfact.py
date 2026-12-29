"""Live runs of the table comparison. Every call and every answer is saved at once."""

import asyncio
import json
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import jsonschema

from .adapters import HTTPJudge, cost_bounds, parse_response, request_body
from .core import code_hash, digest, dumps, source_files, write_json
from .score import report
from .sgr import (
    aggregate,
    aggregate_native,
    materialize_checks,
    native_case,
    parse_stage,
    stage_request,
)

TIMEOUT_S = 120
CALLS_AT_A_TIME = 2  # for each model
JOB_SEED = 20260925


def append(path, value):
    with path.open("a") as f:
        f.write(dumps(value) + "\n")
        f.flush()
        os.fsync(f.fileno())


def highest_price(config, body):
    """An upper limit for the price of one call, known before it starts."""
    # One token for each byte of the request, plus room for what the provider adds around it.
    tokens = len(dumps(body).encode()) + 2048
    rates = config["rates"]
    output = body.get("max_output_tokens") or body.get("max_tokens") or 0
    dearest_input = max(v or 0 for k, v in rates.items() if k != "output")
    # DeepSeek doubles its prices at some hours, and long requests can cost twice as much.
    return 4 * (tokens * dearest_input + output * rates["output"]) / 1e6


class Budget:
    """Holds back the highest price of a call before it starts, so a run stays below its limit."""

    def __init__(self, limit_usd):
        self.limit = limit_usd
        self.charged = 0.0  # finished calls, at their upper price
        self.reserved = 0.0  # calls that are running
        self.requests = 0

    def reserve(self, amount):
        if self.charged + self.reserved + amount > self.limit:
            raise ValueError("budget_exhausted")
        self.reserved += amount

    def settle(self, amount, call):
        self.reserved -= amount
        self.requests += call["request_count"]
        if call["request_count"]:
            _, upper = cost_bounds(call)
            self.charged += amount if upper is None else upper

    def state(self):
        return {
            "charged_upper_or_reserved_usd": self.charged,
            "inflight_usd": self.reserved,
            "requests": self.requests,
        }


class LiveRun:
    """Judges claims with real models. A failed call is an error, never a second attempt."""

    def __init__(self, root, cases, models, planner, budget, client):
        self.root, self.models, self.planner, self.budget = root, models, planner, budget
        self.judges = {n: HTTPJudge(m, client, timeout=TIMEOUT_S) for n, m in models.items()}
        self.slots = {name: asyncio.Semaphore(CALLS_AT_A_TIME) for name in models}
        # The hybrid judge waits here for the checks that the planner writes for the same claim.
        loop = asyncio.get_running_loop()
        self.plans = {c["id"]: loop.create_future() for c in cases}

    async def evaluate(self, case, name, arm):
        record = {
            "id": case["id"],
            "model": name,
            "arm": arm,
            "calls": [],
            "status": "error",
            "prediction": None,
        }
        begin = time.perf_counter()
        try:
            record["prediction"] = await self._judge(case, name, arm, record)
            record["status"] = "ok"
        except (ValueError, KeyError, TypeError, IndexError, jsonschema.ValidationError) as exc:
            record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        finally:
            if name == self.planner and arm == "sgr" and not self.plans[case["id"]].done():
                self.plans[case["id"]].set_result(None)
        record["wall_latency_with_queue_s"] = time.perf_counter() - begin
        append(self.root / "records.jsonl", record)
        print(f"{name} {arm} {case['id']} {record['status']} {record['prediction']}", flush=True)
        return record

    async def _judge(self, case, name, arm, record):
        if self.models[name]["adapter"] == "jev":
            return await self._probabilities(case, name, arm, record)
        if arm == "sgr":
            return await self._two_calls(case, name, record)
        return (await self._generate(case, name, arm, record))["label"]

    async def _two_calls(self, case, name, record):
        """The model writes the checks, code cuts the table, the model answers each check."""
        checks = (await self._generate(case, name, "plan", record))["checks"]
        record["checks"] = checks
        views = record["source_views"] = materialize_checks(case["input"], checks)
        if name == self.planner:
            plan = {"checks": checks, "call_id": record["calls"][0]}
            self.plans[case["id"]].set_result(plan)
        record["assessment"] = await self._generate(case, name, "assess", record, views)
        return aggregate(case["input"], checks, record["assessment"])

    async def _probabilities(self, case, name, arm, record):
        """Jev returns a probability for each label. With "hybrid" it gets another model's checks."""
        config, views = self.models[name], None
        if arm == "hybrid":
            plan = await self.plans[case["id"]]
            if plan is None:
                raise ValueError("upstream_planner_failed")
            record["calls"].append(plan["call_id"])
            record["checks"] = plan["checks"]
            views = record["source_views"] = materialize_checks(case["input"], plan["checks"])
        question = native_case(case["input"], views, detailed=config.get("detailed_prompt", False))
        record["assessment"] = await self._call(
            case,
            name,
            arm,
            record,
            request_body(config, question, "P"),
            lambda raw: parse_response(config, raw, question, "P"),
        )
        labels = record["assessment"]["labels"]
        return aggregate_native(labels) if arm == "hybrid" else labels["label"]

    async def _generate(self, case, name, stage, record, views=None):
        config = self.models[name]
        body, schema = stage_request(config, case["input"], stage, views)
        return await self._call(
            case, name, stage, record, body, lambda raw: parse_stage(config, raw, schema)
        )

    async def _call(self, case, name, stage, record, body, parse):
        async with self.slots[name]:
            reserved = highest_price(self.models[name], body)
            self.budget.reserve(reserved)
            call = await self.judges[name].request(body, parse)
            self.budget.settle(reserved, call)
            call.update(
                call_id=f"{name}:{case['id']}:{stage}", case_id=case["id"], model=name, stage=stage
            )
            append(self.root / "calls.jsonl", call)
            write_json(self.root / "ledger.json", self.budget.state())
        record["calls"].append(call["call_id"])
        if call["status"] != "ok":
            raise ValueError(call["error"])
        return call["parsed"]


def plan_jobs(cases, models, include_hybrid, include_prompt_control):
    """Every claim for every judge, in a fixed random order, so the models run side by side."""
    jobs = []
    for case in cases:
        for name, config in models.items():
            if config["adapter"] == "jev":
                arms = ("direct", "hybrid") if include_hybrid else ("direct",)
            else:
                arms = ("direct_guided", "sgr")
            jobs.extend((case, name, arm) for arm in arms)
    if include_prompt_control:
        llms = [name for name, config in models.items() if config["adapter"] != "jev"]
        jobs.extend((case, name, "direct") for case in cases for name in llms)
    random.Random(JOB_SEED).shuffle(jobs)
    return jobs


def missing_keys(models):
    """Names of the environment variables that a run needs and that are not set."""
    return sorted({m["key_env"] for m in models.values() if not os.environ.get(m["key_env"])})


def _save_inputs(root, cases, manifest):
    write_json(root / "manifest.json", manifest)
    write_json(root / "cases.json", cases)
    for name, path in source_files().items():
        copy = root / "source" / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())


async def run(
    cases,
    models,
    out,
    budget,
    *,
    planner="terra",
    phase="test",
    include_hybrid=True,
    include_prompt_control=False,
):
    root = Path(out)
    if root.exists():
        raise ValueError("Refusing to overwrite a recorded run")
    if budget <= 0 or not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Need positive budget and nonempty unique cases")
    if (
        include_hybrid
        and any(m["adapter"] == "jev" for m in models.values())
        and (planner not in models or models[planner]["adapter"] == "jev")
    ):
        raise ValueError("The hybrid planner must be a configured generative model")
    root.mkdir(parents=True)
    jobs = plan_jobs(cases, models, include_hybrid, include_prompt_control)
    manifest = {
        "started_at": datetime.now(UTC).isoformat(),
        "phase": phase,
        "case_sha256": digest(cases),
        "models": models,
        "code_hash": code_hash(),
        "planner": planner,
        "budget_usd": budget,
        "timeout_s": TIMEOUT_S,
        "concurrency_per_model": CALLS_AT_A_TIME,
        "retries": 0,
        "repairs": 0,
        "client_location": "Not independently verified in this run",
        "include_hybrid": include_hybrid,
        "include_prompt_control": include_prompt_control,
        "policy": f"Frozen SGR v2. All failures stay in denominator. Any native Jev hybrid reuses the {planner} plan; attributed cost/latency includes it. No generated Jev findings/citations.",
        "jobs": [{"id": c["id"], "model": n, "arm": a} for c, n, a in jobs],
    }
    _save_inputs(root, cases, manifest)
    account, started = Budget(budget), time.perf_counter()
    async with httpx.AsyncClient() as client:
        live = LiveRun(root, cases, models, planner, account, client)
        records = await asyncio.gather(*(live.evaluate(*job) for job in jobs))
    write_json(
        root / "completion.json",
        {
            **account.state(),
            "records": len(records),
            "wall_s": time.perf_counter() - started,
            "finished_at": datetime.now(UTC).isoformat(),
        },
    )
    return report(root)


def canaries():
    """Three claims about a table with two rows, for a first cheap test of the keys."""
    table = {
        "caption": "Staff",
        "headers": ["name", "role"],
        "rows": [["Ada", "assistant manager"], ["Ben", "manager"]],
    }
    claims = [
        ("Ada is an assistant manager.", "ENTAILED"),
        ("Ada is a manager.", "REFUTED"),
        ("There are exactly two staff members.", "ENTAILED"),
    ]
    return [
        {
            "id": f"canary:{i}",
            "channel": "synthetic",
            "gold": gold,
            "source_url": f"synthetic:{i}",
            "input": {**table, "claim": claim},
        }
        for i, (claim, gold) in enumerate(claims)
    ]


def load_cases(path):
    return json.loads(Path(path).read_text())
