"""Try the local recipe workflow with a conversation in the terminal."""

import asyncio

from .graph import build_graph


async def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": "recipe-demo"}}
    print("Ask about a recipe, then ask to scale it. Press Enter on a blank line to quit.")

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
    asyncio.run(main())
