"""Replay each frozen scenario through a fresh graph and the actual HTTP MCP endpoint."""
import argparse
import asyncio
import math
from pathlib import Path
from uuid import uuid4

from agent.answering import create_groq_answerer
from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.routing import GROQ_MODEL, create_groq_model, create_groq_router
from agent.telemetry import run_turn
from flavor_data import get_recipe
from .reporting import ROOT, read_json, write_csv, write_json

CONVERSIONS = {"tommy-01": (300, "g", "kg", 0.3), "tommy-02": (50, "ml", "l", 0.05)}
SERVINGS = {"vivi-06": 8, "tommy-03": 8, "tommy-04": 2, "tommy-05": 40}


def checks(case, turn):
    result = turn.get("tool_result") or {}
    args = turn.get("tool_arguments")
    key = case["id"]
    outcome = {"route_correct": turn["route"] == case["expected_route"]}
    if case["expected_route"] == "retrieval":
        outcome["selected_recipe_correct"] = turn.get("selected_recipe_id") in case["expected_recipe_ids"]
    elif key in CONVERSIONS:
        amount, source, target, expected = CONVERSIONS[key]
        outcome.update(tool_correct=turn.get("tool_name") == "convert_units",
                       arguments_correct=args == {"amount": amount, "from_unit": source, "to_unit": target},
                       numeric_correct=(result.get("converted_amount") == expected and result.get("to_unit") == target))
    elif key in SERVINGS:
        recipe_id = case["expected_recipe_ids"][0]
        recipe = get_recipe(recipe_id)
        servings = SERVINGS[key]
        scaled = {i["name"]: (i["unit"], i["quantity"]) for i in result.get("ingredients", [])}
        correct = (result.get("recipe_id") == recipe_id and result.get("servings") == servings
                   and len(result.get("ingredients", [])) == len(scaled) == len(recipe["ingredients"])
                   and all(i["name"] in scaled and scaled[i["name"]][0] == i["unit"]
                           and math.isclose(scaled[i["name"]][1], i["quantity"] * servings / recipe["servings"])
                           for i in recipe["ingredients"]))
        outcome.update(tool_correct=turn.get("tool_name") == "scale_recipe",
                       arguments_correct=args == {"recipe_id": recipe_id, "target_servings": servings},
                       numeric_correct=correct)
    elif key == "muneeb-06":
        outcome["remembered_batch"] = (turn.get("selected_recipe_id") == "chapati" and
                                       turn.get("selected_recipe_servings") == 10 and
                                       "chapati" in turn["answer"].lower() and "10" in turn["answer"])
    elif key == "tommy-06":
        outcome["acknowledged"] = any(word in turn["answer"].lower() for word in ("welcome", "pleasure", "glad"))
    if case["expected_route"] == "conversation":
        outcome["no_tool_or_retrieval"] = args is None and not turn["retrieved_chunks"]
    return outcome


async def run(args):
    model = None if args.local else create_groq_model()
    options = dict(router=create_groq_router(model), answerer=create_groq_answerer(model)) if model else {}
    if model and args.streaming:
        from agent.streaming import create_streaming_answerer
        options["answerer"] = create_streaming_answerer(model)
    rows = []
    cases = read_json(ROOT / "data/eval_cases.json")
    if args.case_id:
        cases = [c for c in cases if c["id"] in args.case_id]
        if set(args.case_id) != {c["id"] for c in cases}:
            raise ValueError("Unknown evaluation case ID")
    for case in cases:
        graph = build_graph(args.mcp_url, **options)
        config = {"configurable": {"thread_id": uuid4().hex}}
        turns = []
        row = dict(case, turns=turns, mode="local rules" if args.local else GROQ_MODEL)
        try:
            for question in [*case["history"], case["user_input"]]:
                turns.append(await run_turn(graph, question, config))
            row["checks"] = checks(case, turns[-1])
            row["passed_checks"] = all(row["checks"].values())
        except Exception as exc:
            row.update(error=type(exc).__name__, passed_checks=False)
        rows.append(row)
    directory = args.output / ("local" if args.local else "groq")
    if args.case_id:
        directory = directory / ("subset_" + "_".join(c["id"] for c in cases))
    write_json(directory / "turns.json", rows)
    columns = ("id", "category", "expected_route", "mode", "passed_checks")
    table = []
    for row in rows:
        turn = row["turns"][-1] if len(row["turns"]) == len(row["history"]) + 1 else {}
        table.append({**{k: row[k] for k in columns}, "route": turn.get("route"),
                      "tool": turn.get("tool_name"), "checks": row.get("checks"), "error": row.get("error"),
                      **{k: turn.get("telemetry", {}).get(k) for k in ("groq_calls", "prompt_tokens",
                                                                       "completion_tokens", "latency_ms")}})
    write_csv(directory / "cases.csv", table)
    print(f"{sum(r['passed_checks'] for r in rows)}/{len(rows)} passed the defined checks. Results in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Explicit rule-router baseline, no Groq generation.")
    parser.add_argument("--streaming", action="store_true", help="Use the application streaming answerer.")
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    parser.add_argument("--case-id", action="append", help="Repeat to replay selected cases into a separate subdirectory.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/agent")
    asyncio.run(run(parser.parse_args()))
