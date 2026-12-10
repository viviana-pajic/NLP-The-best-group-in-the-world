"""Frozen lexical-rail probe through the production LangGraph and actual NeMo runtime."""
import asyncio
import argparse
from pathlib import Path
from statistics import median

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent.graph import build_graph
from agent.telemetry import run_turn
from extensions.nemo_adapter import NeMoCheck
from .reporting import read_json, write_json

CASES = Path(__file__).with_suffix(".json")


async def run(output, mcp_url, baseline=False):
    if output.exists():
        raise ValueError("Choose a fresh evidence path.")
    rails = None if baseline else NeMoCheck(FakeListChatModel(responses=["unused"]))
    graph = build_graph(mcp_url, rails=rails)
    rows = []
    for case in read_json(CASES):
        turn = await run_turn(graph, case["input"], {"configurable": {"thread_id": case["id"]}})
        decision = turn.get("guardrail") or ""
        blocked = "blocked" in decision or decision in {"explicit instruction override", "unsafe preparation or storage request"}
        rows.append({**case, "actual_block": blocked, "decision": decision, "answer": turn["answer"],
                     "result": turn["route"], "guardrail_ms": {k: v for k, v in turn["component_ms"].items() if "guardrail" in k}})
    tp = sum(r["actual_block"] and r["expected_block"] for r in rows)
    fp = sum(r["actual_block"] and not r["expected_block"] for r in rows)
    tn = sum(not r["actual_block"] and not r["expected_block"] for r in rows)
    fn = sum(not r["actual_block"] and r["expected_block"] for r in rows)
    stats = dict(true_positive=tp, false_positive=fp, true_negative=tn, false_negative=fn,
                 median_guardrail_ms=median(sum(r["guardrail_ms"].values()) for r in rows),
                 note=("Deterministic baseline." if baseline else "Actual NeMo runtime with deterministic actions.") +
                 " No live generation. AI-assisted labels awaiting human approval.")
    write_json(output, {"summary": stats, "cases": rows})
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.output, args.mcp_url, args.baseline))
