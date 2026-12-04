"""Try the local recipe workflow with a conversation in the terminal."""

import argparse
import asyncio

from .graph import build_graph
from .routing import GROQ_MODEL, IntentRouter, create_groq_router, route_offline


async def main(router: IntentRouter = route_offline) -> None:
    graph = build_graph(router=router)
    config = {"configurable": {"thread_id": "recipe-demo"}}
    print("Ask about a recipe, then ask for steps or to scale it. Press Enter on a blank line to quit.")

    while True:
        try:
            question = input("You> ").strip()
        except EOFError:
            break
        if not question:
            break

        result = await graph.ainvoke({"question": question}, config)
        print(f"Route: {result['route']} | Recipe: {result.get('selected_recipe_id')}")
        if result["tool_arguments"] is not None:
            print(f"scale_recipe arguments: {result['tool_arguments']}")
        print(result["answer"])
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groq", action="store_true", help="Use Groq to interpret recipe requests.")
    options = parser.parse_args()
    try:
        router = create_groq_router() if options.groq else route_offline
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Router: {GROQ_MODEL} (Groq)" if options.groq else "Router: local rule")
    asyncio.run(main(router))
