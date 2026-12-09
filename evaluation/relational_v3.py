"""Frozen complete-recipe substitution checks over live Neo4j-backed HTTP MCP."""
import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from fastmcp import Client
from flavor_data import retrieve
from .reporting import write_json

CASES = (
    ("chapati", "atta flour", "gluten", "white whole wheat flour and plain flour", {"replacement": True, "remaining": False, "parts": {"flour": .3, "white whole wheat flour": .7}}),
    ("sweet_lassi", "liquid whipping cream", "milk", "half-and-half", {"replacement": True, "remaining": True}),
    ("risotto_ai_funghi", "parmesan", "milk", "vegetarian hard cheese", {"replacement": True, "remaining": True}),
    ("risotto_ai_funghi", "dry white wine", "celery", "vegetable stock", {"replacement": False, "remaining": False, "uncertain": "vegetable stock"}),
    ("matar_pulao", "vegetable oil", "milk", "butter", {"replacement": True, "remaining": False}),
    ("chapati", "water", "gluten", None, {}),
)


async def run(mcp_url, output):
    if output.exists():
        raise ValueError("Choose a fresh evidence path.")
    rows = []
    retrieve("chapati", strategy="section")
    async with Client(mcp_url) as client:
        for recipe, ingredient, exclusion, target, expected in CASES:
            query = f"In {recipe.replace('_', ' ')}, what can replace {ingredient} if I avoid {exclusion}?"
            started = perf_counter()
            hits = retrieve(query, strategy="section", top_k=4)
            vector_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            result = await client.call_tool("substitution_paths", {"recipe_id": recipe, "ingredient": ingredient,
                                                                     "avoid": [exclusion]})
            graph_ms = (perf_counter() - started) * 1000
            paths = result.structured_content["paths"]
            match = next((p for p in paths if p["target"] == target), None)
            checks = {"documented_target": (match is not None) if target else not paths}
            if match:
                checks.update(replacement=match["conflicts"] == expected["replacement"],
                              remaining=bool(match["remaining_conflicts"]) == expected["remaining"])
                if "parts" in expected:
                    checks["parts"] = {p["name"]: p["ratio"] for p in match["parts"]} == expected["parts"]
                if "uncertain" in expected:
                    checks["uncertainty"] = any(i["name"] == expected["uncertain"] for i in match["uncertain_ingredients"])
            rows.append(dict(question=query, expected=expected, expected_target=target, graph_checks=checks,
                             vector_target_text=any(target.casefold() in hit["text"].casefold()
                                                    for hit in hits if hit["recipe_id"] == recipe) if target else None,
                             vector_ms=round(vector_ms, 2), mcp_graph_ms=round(graph_ms, 2), graph_paths=paths, vector_hits=hits))
            write_json(output, rows)
    print(f"{sum(all(r['graph_checks'].values()) for r in rows)}/{len(rows)} relational cases passed.")
    if not all(all(r["graph_checks"].values()) for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.mcp_url, args.output))
