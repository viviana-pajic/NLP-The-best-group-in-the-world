"""Connect recipe search, preparation, scaling, and conversions in a conversation."""

import re
from math import isfinite
from typing import TypedDict
from unicodedata import combining, normalize

from fastmcp import Client
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from flavor_data import get_recipe, load_recipes, normalize as normalize_ingredient, retrieve
from flavor_data.recipes import recipe_sections
from mcp_server.conversions import UNITS

from .routing import IntentRouter, RecipeAction, Route, route_offline

DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
SERVING_COUNT_QUESTION = re.compile(r"\bhow many\s+(?:people|servings?|portions?|buns?)\b", re.IGNORECASE)
RECIPE_REFERENCE = re.compile(r"\b(?:this|that|it)\b", re.IGNORECASE)
GENERIC_RECIPE_NAME = re.compile(r"(?:(?:this|that|the) )?(?:recipe|dish|batch)|this|that|it|buns?|people|portions?|servings?")


class RecipeState(TypedDict, total=False):
    question: str
    selected_recipe_id: str | None
    selected_recipe_title: str | None
    selected_recipe_servings: int | float | None
    selected_recipe_ingredients: list[dict]
    route: Route
    action: RecipeAction
    target_servings: float | None
    requested_recipe: str | None
    conversion: dict | None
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


def resolve_recipe_reference(state: RecipeState) -> tuple[str | None, str | None]:
    question = state["question"]
    mentioned = find_mentioned_recipes(question)
    if len(mentioned) > 1:
        return None, "Which recipe do you mean?"
    if mentioned:
        return mentioned[0]["id"], None
    if has_explicit_recipe_name(state.get("requested_recipe"), question):
        return None, "I couldn't match that recipe by name. Try finding it first."
    return state.get("selected_recipe_id"), None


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
            update["selected_recipe_ingredients"] = []
            update["answer"] = "I couldn't find a recipe. Try asking for it by name."
            return update
        recipe = get_recipe(hits[0]["recipe_id"])

    update["selected_recipe_id"] = recipe["id"]
    update["selected_recipe_title"] = recipe["title"]
    update["selected_recipe_servings"] = recipe["servings"]
    update["selected_recipe_ingredients"] = recipe["ingredients"]
    if asks_servings:
        update["answer"] = f"{recipe['title']} makes {recipe['servings']:g} servings."
    else:
        update["answer"] = (
            f"{recipe['title']} ({recipe['servings']:g} servings)\n"
            f"{format_ingredients(recipe)}"
        )
    return update


def show_recipe_steps(state: RecipeState) -> RecipeState:
    update: RecipeState = {
        "route": "retrieval",
        "retrieved_chunks": [],
        "tool_arguments": None,
        "tool_result": None,
    }
    recipe_id, clarification = resolve_recipe_reference(state)
    if recipe_id is None:
        update["answer"] = clarification or "Which recipe would you like to make?"
        return update

    recipe = get_recipe(recipe_id)
    original_servings = recipe["servings"]
    servings = original_servings
    if recipe_id == state.get("selected_recipe_id"):
        servings = state.get("selected_recipe_servings", original_servings)
    if recipe_id != state.get("selected_recipe_id") or "selected_recipe_ingredients" not in state:
        update["selected_recipe_ingredients"] = recipe["ingredients"]
    update["selected_recipe_id"] = recipe_id
    update["selected_recipe_title"] = recipe["title"]
    update["selected_recipe_servings"] = servings

    if not recipe["steps"]:
        update["answer"] = f"There are no preparation steps saved for {recipe['title']}."
        return update

    steps = recipe_sections(recipe)["steps"]
    if servings is not None and servings != original_servings:
        steps = (
            f"These are the original directions for {original_servings:g} servings. "
            f"For your {servings:g}-serving batch, follow the scaled ingredient quantities "
            f"and yield wherever they differ from these directions.\n\n"
            f"{steps}"
        )
    update["answer"] = steps
    return update


def build_graph(mcp_url: str = DEFAULT_MCP_URL, *, router: IntentRouter = route_offline):
    """Build one graph and reuse it across turns to keep thread memory."""

    async def plan_request(state: RecipeState) -> RecipeState:
        decision = await router(state["question"], state.get("selected_recipe_title"))
        return {
            "action": decision.route,
            "target_servings": decision.target_servings,
            "requested_recipe": decision.recipe_name,
            "conversion": decision.conversion.model_dump() if decision.conversion else None,
        }

    async def scale_selected_recipe(state: RecipeState) -> RecipeState:
        update: RecipeState = {
            "route": "mcp_tool",
            "retrieved_chunks": [],
            "tool_arguments": None,
            "tool_result": None,
        }
        recipe_id, clarification = resolve_recipe_reference(state)
        if recipe_id is None:
            update["answer"] = clarification or "Ask for a recipe first, then tell me how many servings you want."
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
        update["selected_recipe_ingredients"] = recipe["ingredients"]
        update["tool_arguments"] = arguments
        update["tool_result"] = recipe
        update["answer"] = (
            f"{recipe['title']} scaled to {recipe['servings']:g} servings\n"
            f"{format_ingredients(recipe)}"
        )
        return update

    async def convert_amount(state: RecipeState) -> RecipeState:
        update: RecipeState = {
            "route": "mcp_tool",
            "retrieved_chunks": [],
            "tool_arguments": None,
            "tool_result": None,
        }
        request = state.get("conversion")
        if not request or not request["to_unit"]:
            update["answer"] = "Which unit should I convert to? I can use g, kg, ml, or l."
            return update

        amount, source, target = request["amount"], request["from_unit"], request["to_unit"]
        ingredient_name = request["ingredient_name"]
        if ingredient_name:
            recipe_id, clarification = resolve_recipe_reference(state)
            selected_id = state.get("selected_recipe_id")
            if recipe_id is None or recipe_id != selected_id:
                update["answer"] = clarification or "Look up the recipe first so I can use its ingredient amounts."
                return update

            name = ingredient_name.strip().lower().removeprefix("of ").removeprefix("the ")
            canonical_name = normalize_ingredient(name)
            matches = [
                item for item in state.get("selected_recipe_ingredients", []) if item["name"] == canonical_name
            ]
            if not matches:
                update["answer"] = f"I couldn't find {ingredient_name} in the current recipe's ingredients."
                return update
            if len(matches) > 1:
                update["answer"] = f"The recipe lists {ingredient_name} more than once. Which amount should I convert?"
                return update
            ingredient = matches[0]
            ingredient_name = ingredient["name"]
            amount, source = ingredient["quantity"], ingredient["unit"]

        if amount is None or not isfinite(amount) or amount < 0:
            update["answer"] = "Give a non-negative amount to convert or name an ingredient in the current recipe."
            return update
        if source not in UNITS or target not in UNITS:
            update["answer"] = "I can convert grams and kilograms, or millilitres and litres."
            return update
        if UNITS[source][0] != UNITS[target][0]:
            update["answer"] = f"I can't convert {source} to {target}. Choose a unit of the same kind."
            return update

        arguments = {"amount": amount, "from_unit": source, "to_unit": target}
        async with Client(mcp_url, timeout=30) as client:
            response = await client.call_tool("convert_units", arguments)
        result = response.structured_content
        if result is None:
            raise RuntimeError("The convert_units tool returned no structured result.")

        converted = f"{result['converted_amount']:g} {result['to_unit']}"
        if ingredient_name:
            servings = state["selected_recipe_servings"]
            update["answer"] = f"For {servings:g} servings, you need {converted} of {ingredient_name}."
        else:
            update["answer"] = f"{amount:g} {source} = {converted}."
        update["tool_arguments"] = arguments
        update["tool_result"] = result
        return update

    graph = StateGraph(RecipeState)
    graph.add_node("plan_request", plan_request)
    graph.add_node("retrieve_recipe", retrieve_recipe)
    graph.add_node("show_recipe_steps", show_recipe_steps)
    graph.add_node("scale_selected_recipe", scale_selected_recipe)
    graph.add_node("convert_amount", convert_amount)
    graph.add_edge(START, "plan_request")
    graph.add_conditional_edges(
        "plan_request",
        lambda state: state["action"],
        {
            "retrieval": "retrieve_recipe",
            "recipe_steps": "show_recipe_steps",
            "mcp_tool": "scale_selected_recipe",
            "convert_units": "convert_amount",
        },
    )
    graph.add_edge("retrieve_recipe", END)
    graph.add_edge("show_recipe_steps", END)
    graph.add_edge("scale_selected_recipe", END)
    graph.add_edge("convert_amount", END)
    return graph.compile(checkpointer=InMemorySaver())
