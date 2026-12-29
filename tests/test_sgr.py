"""The judges, a live run with a fake provider, and the rules that stop a run."""

import asyncio
import gzip
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from judge_bench.adapters import HTTPJudge
from judge_bench.cli import main
from judge_bench.core import load_models
from judge_bench.demo import RECORDED
from judge_bench.score import report
from judge_bench.sgr import (
    aggregate,
    aggregate_native,
    materialize_checks,
    native_case,
    parse_stage,
    stage_request,
)
from judge_bench.tabfact import Budget, canaries, run

ROOT = Path(__file__).resolve().parents[1]
MODELS = load_models(ROOT / "config/tabfact.json")


async def fake_request(judge, body, parser):
    """Answers like the provider: the claim is true, and one check proves it."""
    if judge.config["adapter"] == "jev":
        raw = {"answers": {k: jev_answer(q) for k, q in body["questions"].items()}}
    elif judge.config["adapter"] == "responses":
        value = generated_answer(body["text"]["format"]["schema"]["properties"])
        content = [{"type": "output_text", "text": json.dumps(value)}]
        raw = {"status": "completed", "output": [{"type": "message", "content": content}]}
    else:
        schema = json.loads(body["messages"][0]["content"].split("this schema: ")[1])
        value = generated_answer(schema["properties"])
        raw = {"choices": [{"message": {"content": json.dumps(value)}}]}
    return {
        "parsed": parser(raw),
        "status": "ok",
        "error": None,
        "request_count": 1,
        "cost": {"usd": 0.001},
        "usage": {},
        "latency_s": 0.1,
        "request": body,
        "raw_output": json.dumps(raw),
        "model_returned": judge.config["model"],
    }


def jev_answer(question):
    if question["type"] == "noul":
        return {"type": "noul", "noul": 0.99}
    probabilities = {v: float(v in ("ENTAILED", "SUPPORTED")) for v in question["criteria"]}
    return {"type": "choice", "probabilities": probabilities}


def generated_answer(properties):
    if "label" in properties:
        return {"label": "ENTAILED"}
    if "checks" in properties:
        return {"checks": [{"question": "Ada is an assistant manager.", "columns": ["c0", "c1"]}]}
    check = {
        "finding": "Ada is assistant manager",
        "evidence": ["r0:c0", "r0:c1"],
        "status": "SUPPORTED",
    }
    return {"coverage_complete": True, "missing_conditions": [], "results": {"check_1": check}}


def load_script(name):
    return runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))


class SGR(unittest.TestCase):
    def test_prompt_control_changes_only_system_instructions(self):
        from judge_bench.sgr import DIRECT_GUIDED

        native = native_case(canaries()[0]["input"], detailed=True)
        self.assertTrue(native["dimensions"]["label"]["question"].endswith(DIRECT_GUIDED))
        for name in ("terra", "deepseek-json"):
            raw = canaries()[0]["input"]
            direct, schema = stage_request(MODELS[name], raw, "direct")
            guided, guided_schema = stage_request(MODELS[name], raw, "direct_guided")
            self.assertEqual(schema, guided_schema)
            key = "input" if MODELS[name]["adapter"] == "responses" else "messages"
            self.assertIn("CONJUNCTION", guided[key][0]["content"])
            self.assertNotEqual(direct[key][0], guided[key][0])
            guided[key][0] = direct[key][0]
            self.assertEqual(direct, guided)

    def test_projection_and_semantic_guards(self):
        raw = canaries()[0]["input"]
        checks = [{"question": raw["claim"], "columns": ["c0", "c1"]}]
        views = materialize_checks(raw, checks)
        self.assertEqual(views["check_1"]["cells"]["r0:c1"], "assistant manager")
        result = {
            "coverage_complete": True,
            "missing_conditions": [],
            "results": {
                "check_1": {
                    "finding": "Ada has role assistant manager",
                    "evidence": ["r0:c0", "r0:c1"],
                    "status": "SUPPORTED",
                }
            },
        }
        self.assertEqual(aggregate(raw, checks, result), "ENTAILED")
        result["results"]["check_1"]["evidence"] = ["r0:c99"]
        with self.assertRaises(ValueError):
            aggregate(raw, checks, result)
        with self.assertRaises(ValueError):
            materialize_checks(raw, [{"question": "x", "columns": ["c1", "c1"]}])
        with self.assertRaises(ValueError):
            aggregate_native({"coverage": "no", "check_1": "SUPPORTED"})
        with self.assertRaises(ValueError):
            aggregate_native({"coverage": "yes", "check_1": "UNRESOLVED"})
        self.assertEqual(aggregate_native({"coverage": "yes", "check_1": "REFUTED"}), "REFUTED")
        for name in ("terra", "deepseek-json", "glm-current"):
            body, schema = stage_request(MODELS[name], raw, "assess", views)
            self.assertNotIn("gold", json.dumps(body))
            self.assertEqual(set(schema["properties"]["results"]["properties"]), {"check_1"})
        self.assertEqual(set(native_case(raw, views)["dimensions"]), {"coverage", "check_1"})

    def test_provider_error_retains_usage(self):
        async def check():
            body, schema = stage_request(MODELS["terra"], canaries()[0]["input"], "direct")
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={
                            "status": "completed",
                            "usage": {"input_tokens": 10, "output_tokens": 2},
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": '{"label":"WRONG"}'}
                                    ],
                                }
                            ],
                        },
                    )
                )
            ) as client:
                judge = HTTPJudge(MODELS["terra"], client)
                with patch.dict(os.environ, {MODELS["terra"]["key_env"]: "test"}):
                    record = await judge.request(
                        body, lambda raw: parse_stage(MODELS["terra"], raw, schema)
                    )
            self.assertEqual(record["status"], "parse_error")
            self.assertEqual(record["usage"]["input_tokens"], 10)

        asyncio.run(check())

    def test_end_to_end_and_shared_plan_accounting(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(HTTPJudge, "request", fake_request),
        ):
            root = Path(directory) / "run"
            result = asyncio.run(
                run(canaries()[:1], {k: MODELS[k] for k in ("terra", "jev")}, root, 1)
            )
            self.assertEqual(result["unique_actual_requests"], 5)
            self.assertEqual(result["arms"]["jev/hybrid"]["attributed_requests"], 2)
            self.assertEqual(result["arms"]["jev/hybrid"]["correct"], 1)
            self.assertEqual(report(root), result)
            self.assertEqual(result["missing_records"], 0)
            primary = asyncio.run(
                run(
                    canaries()[:1],
                    {k: MODELS[k] for k in ("terra", "jev")},
                    Path(directory) / "primary",
                    1,
                    include_hybrid=False,
                )
            )
            self.assertEqual(primary["unique_actual_requests"], 4)
            self.assertEqual(
                set(primary["arms"]), {"terra/direct_guided", "terra/sgr", "jev/direct"}
            )
            control = asyncio.run(
                run(
                    canaries()[:1],
                    {k: MODELS[k] for k in ("terra", "jev")},
                    Path(directory) / "control",
                    1,
                    include_hybrid=False,
                    include_prompt_control=True,
                )
            )
            self.assertEqual(control["unique_actual_requests"], 5)
            self.assertEqual(control["arms"]["terra/direct_guided"]["correct"], 1)
            self.assertEqual(control["arms"]["terra/direct_guided"]["attributed_requests"], 1)
            self.assertNotIn("jev/direct_guided", control["arms"])
            self.assertIn("terra/direct", control["arms"])
            audit = load_script("tabfact_audit")["audit"]
            self.assertEqual(audit(Path(directory) / "control")["requests_reconstructed"], 5)
            blocked = asyncio.run(
                run(
                    canaries()[:1],
                    {k: MODELS[k] for k in ("terra", "jev")},
                    Path(directory) / "blocked",
                    0.0000001,
                )
            )
            self.assertEqual(blocked["unique_actual_requests"], 0)
            self.assertEqual(blocked["missing_records"], 0)
            self.assertTrue(all(a["valid"] == 0 for a in blocked["arms"].values()))

    def test_new_bundle_holds_all_seven_configurations(self):
        models = load_models(ROOT / "config/article.json")
        jev = {"jev": models.pop("jev")}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(HTTPJudge, "request", fake_request),
            patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]),
            patch("builtins.print"),
        ):
            root = Path(directory)
            asyncio.run(run(canaries()[:1], models, root / "llm", 1, include_hybrid=False))
            asyncio.run(run(canaries()[:1], jev, root / "jev", 1, include_hybrid=False))
            pack = load_script("tabfact_bundle")["pack"]
            pack(root / "llm", root / "new.gz", ROOT / "config/dataset.json", root / "jev")
            bundle = json.loads(gzip.decompress((root / "new.gz").read_bytes()))
        self.assertEqual(set(bundle["summary"]["arms"]), set(RECORDED))
        self.assertEqual(set(bundle["prompts"]), {"direct_guided", "plan", "assess", "jev"})


class LiveRunGuards(unittest.TestCase):
    def test_run_without_keys_stops_before_the_first_call(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            patch("judge_bench.cli.load_dotenv"),
            patch("sys.stderr", io.StringIO()) as stderr,
        ):
            out = Path(directory) / "run"
            config = str(ROOT / "config/article.json")
            arguments = ["run", "--live", "--canaries", "--budget-usd", "1", "--models", config]
            with (
                patch.object(sys, "argv", ["judge-bench", *arguments, "--out", str(out)]),
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("DEEPSEEK_API_KEY, OPENROUTER_API_KEY", stderr.getvalue())
            self.assertFalse(out.exists())

    def test_budget_charges_only_calls_that_were_sent(self):
        budget = Budget(1)
        budget.reserve(0.6)
        with self.assertRaisesRegex(ValueError, "budget_exhausted"):
            budget.reserve(0.6)
        budget.settle(0.6, {"request_count": 0, "cost": {"usd": None}})
        self.assertEqual(budget.charged, 0)
        budget.reserve(0.6)
        budget.settle(0.6, {"request_count": 1, "cost": {"usd": None}})
        self.assertEqual(budget.charged, 0.6)


if __name__ == "__main__":
    unittest.main()
