"""Compare observed graph and vector evidence for two documented substitutions."""
import asyncio
from os import getenv
from time import perf_counter

from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.telemetry import run_turn
from flavor_data import retrieve
from .reporting import ROOT, write_json


async def compare():
    graph = build_graph(getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL))
    cases = [
        ("Chapati", "chapati", "What replaces atta in Chapati?", "196 g white whole wheat flour", "gluten"),
        ("Sweet Lassi", "sweet_lassi", "What replaces liquid whipping cream in Sweet Lassi?", "half-and-half", "milk"),
    ]
    rows = []
    for i, (title, recipe_id, query, target, allergen) in enumerate(cases):
        start = perf_counter()
        hits = retrieve(query, strategy="section", top_k=4)
        vector_ms = (perf_counter() - start) * 1000
        turn = await run_turn(graph, f"Graph substitutions for {title}", {"configurable": {"thread_id": f"graph-{i}"}})
        result = turn.get("tool_result")
        if not result or turn.get("tool_name") != "substitution_paths":
            raise RuntimeError("Graph evidence requires a live Neo4j-backed MCP server.")
        paths = result["paths"]
        vector_text = "\n".join(h["text"] for h in hits if h["recipe_id"] == recipe_id)
        rows.append({"recipe": recipe_id, "question": query, "vector_ms": round(vector_ms, 2),
                     "mcp_graph_ms": turn["component_ms"]["mcp"], "vector_hits": hits, "graph_paths": paths,
                     "vector_target_text_present": target in vector_text,
                     "graph_replacement_allergen_explicit": any(allergen in p["allergens"]
                                                                for route in paths for p in route["parts"])})
    write_json(ROOT / "results/final_v2/graph_evidence.json", rows)
    print([(r["recipe"], r["vector_target_text_present"], r["graph_replacement_allergen_explicit"]) for r in rows])


if __name__ == "__main__":
    asyncio.run(compare())
