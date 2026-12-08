"""Try the local recipe workflow with a conversation in the terminal."""

import argparse
import asyncio

from langchain_core.runnables import RunnableConfig

from .answering import RecipeAnswerer, create_groq_answerer
from .graph import build_graph
from .routing import GROQ_MODEL, IntentRouter, create_groq_model, create_groq_router, route_offline
from .telemetry import run_turn


async def main(router: IntentRouter = route_offline, *, answerer: RecipeAnswerer | None = None) -> None:
    graph = build_graph(router=router, answerer=answerer)
    config: RunnableConfig = {"configurable": {"thread_id": "recipe-demo"}}
    print("Ask what you can cook, look up a recipe, scale it, or convert an amount. Press Enter on a blank line to quit.")

    while True:
        try:
            question = input("You> ").strip()
        except EOFError:
            break
        if not question:
            break

        result = await run_turn(graph, question, config)
        print(f"Route: {result['route']} | Recipe: {result.get('selected_recipe_id')}")
        if result["tool_arguments"] is not None:
            action = result["action"]
            tool = {"pantry": "suggest_pantry_recipes", "mcp_tool": "scale_recipe"}.get(action, action)
            print(f"{tool} arguments: {result['tool_arguments']}")
        print(result["answer"])
        telemetry = result["telemetry"]
        prompt = telemetry["prompt_tokens"]
        completion = telemetry["completion_tokens"]
        print(
            f"Groq calls: {telemetry['groq_calls']} | "
            f"Prompt tokens: {prompt if prompt is not None else 'unavailable'} | "
            f"Completion tokens: {completion if completion is not None else 'unavailable'} | "
            f"Total latency: {telemetry['latency_ms']:.1f} ms | TTFT: unavailable"
        )
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groq", action="store_true", help="Use GPT-OSS 20B on Groq for routing and recipe answers.")
    options = parser.parse_args()
    try:
        model = create_groq_model() if options.groq else None
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Router: {GROQ_MODEL} (Groq)" if options.groq else "Router: local rule")
    router = create_groq_router(model) if model is not None else route_offline
    answerer = create_groq_answerer(model) if model is not None else None
    asyncio.run(main(router, answerer=answerer))
