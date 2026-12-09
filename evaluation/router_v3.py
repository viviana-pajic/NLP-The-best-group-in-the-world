"""Frozen router-only probe; no deterministic graph decision can satisfy a row."""
import argparse
import asyncio
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from langchain_core.runnables import RunnableLambda

from agent.model_config import LIGHT_ROUTER, ModelSpec, build_model_options
from agent.routing import GROQ_MODEL
from agent.telemetry import GroqUsage
from .reporting import write_json

CASES = (
    ("intent-01", "My fridge has cauliflower and potatoes. Any dinner ideas from what I have?", None, "pantry", None),
    ("intent-02", "I settled on that one. What do I need to do after kneading?", "Chapati", "recipe_steps", None),
    ("intent-03", "Three extra guests are coming. Can you make this recipe for seven people?", "Bosnian Grah", "mcp_tool", 7),
    ("intent-04", "Could you express the amount of milk in litres instead?", "Sweet Lassi", "convert_units", None),
    ("intent-05", "I only have ground spice instead of the whole seeds. What can I swap in?", "Mint Raita", "retrieval", None),
    ("intent-06", "Could you tell me what this app is able to help with?", None, "conversation", None),
    ("intent-07", "Can you increase the batch? I'm still waiting for the guest count.", "Chapati", "mcp_tool", None),
    ("intent-08", "The soft spinach and potato curry I mentioned—what goes in it?", None, "retrieval", None),
)


async def run(output, selected_models):
    if output.exists():
        raise ValueError("Choose a fresh output file.")
    result = {"annotation": "Frozen AI-assisted route and yield labels. Independent review pending.",
              "rows": [], "summary": []}
    for model in selected_models:
        spec = ModelSpec("groq", model)
        route = build_model_options(spec, ModelSpec("groq", GROQ_MODEL))["router"]
        async def classify(values):
            return await route(*values)
        armed = RunnableLambda(classify)
        for case_id, question, context, label, servings in CASES:
            timer = perf_counter()
            usage = GroqUsage()
            row = {"model": model, "id": case_id, "question": question, "context": context,
                   "expected_route": label, "expected_servings": servings}
            try:
                decision = await asyncio.wait_for(armed.ainvoke((question, context), {"callbacks": [usage]}), timeout=25)
                row.update(decision=decision.model_dump(), schema_valid=True, route_correct=decision.route == label,
                           target_servings_correct=decision.target_servings == servings if label == "mcp_tool" else None,
                           clarification_needed=label == "mcp_tool" and servings is None)
            except Exception as exc:
                row.update(schema_valid=False, error=type(exc).__name__, status=getattr(exc, "status_code", None))
            row["telemetry"] = usage.for_turn((perf_counter() - timer) * 1000)
            result["rows"].append(row)
            write_json(output, result)
            if row.get("status") in {401, 403, 429}:
                break
        rows = [r for r in result["rows"] if r["model"] == model]
        result["summary"].append({"model": model, "attempted": len(rows),
                                  "schema_valid": sum(r["schema_valid"] for r in rows),
                                  "model_route_correct": sum(r.get("route_correct", False) for r in rows),
                                  "status_counts": dict(Counter(r.get("error", "ok") for r in rows)),
                                  "median_wall_ms": median(r["telemetry"]["latency_ms"] for r in rows)})
        write_json(output, result)
    print(result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.model or [GROQ_MODEL, LIGHT_ROUTER]))
