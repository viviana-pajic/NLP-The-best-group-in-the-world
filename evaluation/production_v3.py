"""Check selected v3 claims and tool/state outcomes separately from Ragas."""
import argparse
import asyncio
from pathlib import Path
import re
from uuid import uuid4

from agent.graph import build_graph
from agent.model_config import ModelSpec, build_model_options
from agent.telemetry import run_turn
from .reporting import write_json

CASES = (
    ("p01", [], "How much spinach and potato go into Aloo Palak for three people?", "retrieval", "aloo_palak",
     [r"450\s*g spinach", r"250\s*g potatoes"]),
    ("p02", [], "Which allergens are listed for Sweet Lassi?", "retrieval", "sweet_lassi",
     [r"milk", r"cross-contact"]),
    ("p03", [], "What can I replace the cumin seeds with in Mint Raita, and what steps can I skip?", "retrieval", "mint_raita",
     [r"1\s*g", r"ground cumin", r"toast", r"grind"]),
    ("p04", [], "Can I replace butter with oil in Masoor Dal, and how much?", "retrieval", "masoor_dal",
     [r"14\s*g", r"vegetable oil"]),
    ("p05", ["What ingredients do I need for Bosnian Grah?", "Scale that to eight servings."],
     "Which recipe did we pick?", "conversation", "bosnian_grah", [r"Grah", r"8"]),
    ("p06", [], "Substitution plan for atta flour in Chapati", "mcp_tool", None,
     [r"196\s*g", r"84\s*g", r"gluten"]),
)


async def run(output, mcp_url, writer):
    if output.exists():
        raise ValueError("Choose a fresh evidence path.")
    options = (build_model_options(ModelSpec.parse("groq:openai/gpt-oss-20b"), ModelSpec.parse(writer))
               if writer else {})
    graph = build_graph(mcp_url, **options)
    rows = []
    for case_id, history, question, route, recipe, facts in CASES:
        if writer and case_id not in {"p03", "p04"}:
            continue
        config = {"configurable": {"thread_id": uuid4().hex}}
        turns = [await run_turn(graph, q, config) for q in [*history, question]]
        final = turns[-1]
        answer = final["answer"]
        row = dict(id=case_id, question=question, route_correct=final["route"] == route,
                   recipe_correct=(final.get("selected_recipe_id") == recipe if recipe else None),
                   expected_fact_checks={fact: bool(re.search(fact, answer, re.I)) for fact in facts},
                   numeric_tool=(bool(final.get("tool_result")) if case_id == "p06" else None),
                   batch_servings=final.get("selected_recipe_servings"),
                   generation_outcome=final.get("generation_outcome"),
                   citation=final.get("last_source") if final.get("generation_outcome") == "validated and cited" else None,
                   qualitative_review="Pending independent review", turns=turns)
        rows.append(row)
        write_json(output, {"writer": writer or "local rules", "rows": rows})
        if (final.get("model_error") or {}).get("status") in {401, 403, 429}:
            break
    print(output, len(rows), [(r["id"], r["route_correct"], all(r["expected_fact_checks"].values()),
                              r["generation_outcome"]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", required=True)
    parser.add_argument("--writer", help="Optional two-case writer comparison with a fixed Groq router.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.mcp_url, args.writer))
