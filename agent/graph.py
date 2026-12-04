"""Connect local recipe retrieval and scaling in a two-turn workflow."""

import re
from math import isfinite
from typing import TypedDict
from unicodedata import combining, normalize

from fastmcp import Client
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from flavor_data import get_recipe, load_recipes, retrieve

from .routing import IntentRouter, Route, route_offline

DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
SERVING_COUNT_QUESTION = re.compile(r"\bhow many\s+(?:people|servings?|portions?|buns?)\b", re.IGNORECASE)
RECIPE_REFERENCE = re.compile(r"\b(?:this|that|it)\b", re.IGNORECASE)
GENERIC_RECIPE_NAME = re.compile(r"(?:(?:this|that|the) )?(?:recipe|dish|batch)|this|that|it|buns?|people|portions?|servings?")


class RecipeState(TypedDict, total=False):
    question: str
    selected_recipe_id: str | None
    selected_recipe_title: str | None
    selected_recipe_servings: int | float | None
    route: Route
    target_servings: float | None
    requested_recipe: str | None
    retrieved_chunks: list[dict]
    tool_arguments: dict | None
    tool_result: dict | None
    answer: str


def recipe_name_key(text: str) -> str:
    unaccented = "".join(char for char in normalize("NFKD", text) if not combining(char))
    return " ".join(re.findall(r"[^\W_]+", unaccented.casefold()))


def find_mentioned_recipes(question: str) -> list[dict]:
    question_words = f" {recipe_name_key(question)} "
    matches = []
    for recipe in load_recipes():
        names = [recipe["id"], recipe["title"], *re.split(r"[()]", recipe["title"])]
        keys = {recipe_name_key(name) for name in names} - {""}
        if any(f" {key} " in question_words for key in keys):
            matches.append(recipe)
    return matches


def has_explicit_recipe_name(name: str | None, question: str) -> bool:
    if name is None:
        return False

    key = recipe_name_key(name)
    return bool(
        key
        and not GENERIC_RECIPE_NAME.fullmatch(key)
        and f" {key} " in f" {recipe_name_key(question)} "
    )


def format_ingredients(recipe: dict) -> str:
    return "\n".join(
        f"- {item['quantity']:g} {item['unit']} {item['name']}"
        for item in recipe["ingredients"]
    )


def retrieve_recipe(state: RecipeState) -> RecipeState:
    question = state["question"]
    update: RecipeState = {
        "route": "retrieval",
        "retrieved_chunks": [],
        "tool_arguments": None,
        "tool_result": None,
    }
    asks_servings = bool(SERVING_COUNT_QUESTION.search(question))
    recipe = None
    if asks_servings:
        mentioned = find_mentioned_recipes(question)
        if len(mentioned) > 1:
            update["answer"] = "Which recipe's serving count do you want?"
            return update
        if mentioned:
            recipe = mentioned[0]
        elif RECIPE_REFERENCE.search(question):
            title = state.get("selected_recipe_title")
            servings = state.get("selected_recipe_servings")
            if title is None or servings is None:
                update["answer"] = "Ask for a recipe first, then I can tell you how many servings it makes."
            else:
                update["answer"] = f"{title} makes {servings:g} servings."
            return update

    if recipe is None:
        hits = retrieve(question, strategy="section", top_k=4)
        update["retrieved_chunks"] = hits
        if not hits:
            update["selected_recipe_id"] = None
            update["selected_recipe_title"] = None
            update["selected_recipe_servings"] = None
            update["answer"] = "I couldn't find a recipe. Try asking for it by name."
            return update
        recipe = get_recipe(hits[0]["recipe_id"])

    update["selected_recipe_id"] = recipe["id"]
    update["selected_recipe_title"] = recipe["title"]
    update["selected_recipe_servings"] = recipe["servings"]
    if asks_servings:
        update["answer"] = f"{recipe['title']} makes {recipe['servings']:g} servings."
    else:
        update["answer"] = (
            f"{recipe['title']} ({recipe['servings']:g} servings)\n"
            f"{format_ingredients(recipe)}"
        )
    return update


def build_graph(mcp_url: str = DEFAULT_MCP_URL, *, router: IntentRouter = route_offline):
    """Build one graph and reuse it across turns to keep thread memory."""

    async def plan_request(state: RecipeState) -> RecipeState:
        decision = await router(state["question"], state.get("selected_recipe_title"))
        return {
            "route": decision.route,
            "target_servings": decision.target_servings,
            "requested_recipe": decision.recipe_name,
        }

    async def scale_selected_recipe(state: RecipeState) -> RecipeState:
        update: RecipeState = {
            "route": "mcp_tool",
            "retrieved_chunks": [],
            "tool_arguments": None,
            "tool_result": None,
        }
        question = state["question"]
        mentioned = find_mentioned_recipes(question)
        if len(mentioned) > 1:
            update["answer"] = "Which recipe do you want to scale?"
            return update
        if mentioned:
            recipe_id = mentioned[0]["id"]
        elif has_explicit_recipe_name(state["requested_recipe"], question):
            update["answer"] = "I couldn't match that recipe by name. Try finding it first."
            return update
        else:
            recipe_id = state.get("selected_recipe_id")
        if recipe_id is None:
            update["answer"] = "Ask for a recipe first, then tell me how many servings you want."
            return update

        count = state["target_servings"]
        if count is None or not isfinite(count) or count <= 0:
            update["answer"] = "Give a positive serving count, for example 'Scale that to 40 buns.'"
            return update

        target = int(count) if count.is_integer() else count
        arguments = {"recipe_id": recipe_id, "target_servings": target}
        async with Client(mcp_url, timeout=30) as client:
            response = await client.call_tool("scale_recipe", arguments)
        recipe = response.structured_content
        if recipe is None:
            raise RuntimeError("The scale_recipe tool returned no structured result.")

        update["selected_recipe_id"] = recipe["recipe_id"]
        update["selected_recipe_title"] = recipe["title"]
        update["selected_recipe_servings"] = recipe["servings"]
        update["tool_arguments"] = arguments
        update["tool_result"] = recipe
        update["answer"] = (
            f"{recipe['title']} scaled to {recipe['servings']:g} servings\n"
            f"{format_ingredients(recipe)}"
        )
        return update

    graph = StateGraph(RecipeState)
    graph.add_node("plan_request", plan_request)
    graph.add_node("retrieve_recipe", retrieve_recipe)
    graph.add_node("scale_selected_recipe", scale_selected_recipe)
    graph.add_edge(START, "plan_request")
    graph.add_conditional_edges(
        "plan_request",
        lambda state: state["route"],
        {"retrieval": "retrieve_recipe", "mcp_tool": "scale_selected_recipe"},
    )
    graph.add_edge("retrieve_recipe", END)
    graph.add_edge("scale_selected_recipe", END)
    return graph.compile(checkpointer=InMemorySaver())
