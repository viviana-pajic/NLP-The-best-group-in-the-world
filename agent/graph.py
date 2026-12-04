"""Connect local recipe retrieval and scaling in a two-turn workflow."""

import re
from math import isfinite
from typing import Literal, TypedDict

from fastmcp import Client
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from flavor_data import get_recipe, retrieve

DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
SCALE_REQUEST = re.compile(
    r"^\s*scale\s+(?:that|it|(?:this|the)\s+recipe)\s+to\s+"
    r"(?P<count>[0-9]+(?:\.[0-9]+)?)\s*(?:buns?|servings?|portions?|people)?"
    r"\s*(?:[.?!](?=\s|$)|$)",
    re.IGNORECASE,
)

Route = Literal["retrieval", "mcp_tool"]


class RecipeState(TypedDict, total=False):
    question: str
    selected_recipe_id: str | None
    route: Route
    retrieved_chunks: list[dict]
    tool_arguments: dict | None
    tool_result: dict | None
    answer: str


def choose_route(state: RecipeState) -> Route:
    """Recognize the scale follow-up for this first workflow."""
    if re.match(r"^\s*scale\b", state["question"], re.IGNORECASE):
        return "mcp_tool"
    return "retrieval"


def format_ingredients(recipe: dict) -> str:
    return "\n".join(
        f"- {item['quantity']:g} {item['unit']} {item['name']}"
        for item in recipe["ingredients"]
    )


def retrieve_recipe(state: RecipeState) -> RecipeState:
    hits = retrieve(state["question"], strategy="section", top_k=4)
    update: RecipeState = {
        "route": "retrieval",
        "retrieved_chunks": hits,
        "selected_recipe_id": None,
        "tool_arguments": None,
        "tool_result": None,
        "answer": "I couldn't find a recipe. Try asking for it by name.",
    }
    if hits:
        recipe = get_recipe(hits[0]["recipe_id"])
        update["selected_recipe_id"] = recipe["id"]
        update["answer"] = (
            f"{recipe['title']} ({recipe['servings']:g} servings)\n"
            f"{format_ingredients(recipe)}"
        )
    return update


def build_graph(mcp_url: str = DEFAULT_MCP_URL):
    """Build one graph and reuse it across turns to keep thread memory."""

    async def scale_selected_recipe(state: RecipeState) -> RecipeState:
        update: RecipeState = {
            "route": "mcp_tool",
            "retrieved_chunks": [],
            "tool_arguments": None,
            "tool_result": None,
        }
        recipe_id = state.get("selected_recipe_id")
        if recipe_id is None:
            update["answer"] = "Ask for a recipe first, then tell me how many servings you want."
            return update

        match = SCALE_REQUEST.match(state["question"])
        count = float(match["count"]) if match else 0
        if not isfinite(count) or count <= 0:
            update["answer"] = "Give a positive serving count, for example 'Scale that to 40 buns.'"
            return update

        target = int(count) if count.is_integer() else count
        arguments = {"recipe_id": recipe_id, "target_servings": target}
        async with Client(mcp_url, timeout=30) as client:
            response = await client.call_tool("scale_recipe", arguments)
        recipe = response.structured_content
        if recipe is None:
            raise RuntimeError("The scale_recipe tool returned no structured result.")

        update["tool_arguments"] = arguments
        update["tool_result"] = recipe
        update["answer"] = (
            f"{recipe['title']} scaled to {recipe['servings']:g} servings\n"
            f"{format_ingredients(recipe)}"
        )
        return update

    graph = StateGraph(RecipeState)
    graph.add_node("retrieve_recipe", retrieve_recipe)
    graph.add_node("scale_selected_recipe", scale_selected_recipe)
    graph.add_conditional_edges(
        START,
        choose_route,
        {"retrieval": "retrieve_recipe", "mcp_tool": "scale_selected_recipe"},
    )
    graph.add_edge("retrieve_recipe", END)
    graph.add_edge("scale_selected_recipe", END)
    return graph.compile(checkpointer=InMemorySaver())
