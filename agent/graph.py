"""Connect recipe search, preparation, scaling, and conversions in a conversation."""

import re
from functools import partial
from math import isfinite
from os import getenv
from time import perf_counter
from typing import Literal, NotRequired, TypedDict
from unicodedata import combining, normalize

from chromadb.errors import ChromaError
from httpx import HTTPError
from fastmcp import Client
from fastmcp.exceptions import FastMCPError
from groq import APIError
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from flavor_data import get_recipe, load_recipes, normalize as normalize_ingredient, retrieve
from flavor_data.allergens import screen_recipes_for_allergens
from flavor_data.connectivity import is_loopback, offline_enabled
from flavor_data.ingredients import normalize_pantry_item
from flavor_data.recipes import recipe_sections
from flavor_data.neo4j_graph import ANIMAL_INGREDIENTS, graph_configured
from flavor_data.pantry import matches_constraints
from flavor_data.semantics import ingredient_form, recipe_knowledge
from mcp_server.conversions import UNITS, convert_units as local_conversion
from mcp_server.external_recipes import ExternalRecipe, SOURCES, scale_external_recipe
from mcp_server.scaling import scale_recipe as local_scale

from .adaptations import (
    MASOOR_DAL_ID, adapt_dairy_free_masoor_dal, apply_diet_variant, apply_replacements, diet_variants,
    incompatible_replacement, requested_replacements,
)
from .answering import RecipeAnswerer
from .culinary import culinary_answer, culinary_passages, public_dish, public_topic
from .dialogue import ConversationIntent, local_intent, serving_adjustment, serving_count_reply
from .measurements import MAX_OPERATIONS, explicit_conversions, metric_batch_request, metric_ingredients, recipe_conversions
from .guardrails import (
    ALLERGY_QUERY,
    CONSTRAINT,
    INJECTION,
    PERSONAL_SAFETY,
    UNSAFE_PREPARATION,
    allergen_answer,
    classify_allergy_foods,
    ingredient_allergen_conflicts,
    mentioned_allergen_conflicts,
    parse_allergy_declaration,
    unsafe_allergen_recommendation,
    unsafe_output,
    unsafe_preparation_reply,
)
from .pantry import (
    PANTRY_INTRO,
    PANTRY_FOLLOWUP,
    PANTRY_RETRY,
    PANTRY_SUBSET,
    CatalogFilters,
    assumes_all_ingredients,
    filter_catalog_recipes,
    format_pantry_matches,
    ingredients_in_request,
    is_pantry_request,
    listed_exclusion_conflicts,
    pantry_constraints,
    pantry_items,
    pantry_update,
    parse_catalog_filters,
    parse_catalog_update,
)
from .routing import EXPLICIT_AMOUNT, UNIT_ALIASES, IntentRouter, RecipeAction, Route, route_offline

DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
SERVING_COUNT_QUESTION = re.compile(r"\bhow many\s+(?:people|servings?|portions?|buns?)\b", re.IGNORECASE)
RECIPE_REFERENCE = re.compile(r"\b(?:this|that|it)\b", re.IGNORECASE)
INGREDIENT_LIST_QUESTION = re.compile(
    r"^\W*(?:what goes into|what ingredients are (?:used|required) (?:in|for)|"
    r"what are the ingredients (?:in|for|of)|list the ingredients (?:in|for|of)|"
    r"what ingredients (?:do i|do we) need (?:for|to make)|"
    r"what (?:do i|do we) need (?:for|to make))\b",
    re.IGNORECASE,
)
QUANTITY_LOOKUP = re.compile(r"^\W*how (?:much|many)\b.+\b(?:need|go(?:es)? into|does .+ use|are in|is in)\b", re.I)
CHANGE_BATCH = re.compile(r"\b(?:scale|double|halve|adjust|increase|reduce|instead|if|would)\b", re.I)
MENTIONED_YIELD = re.compile(r"\b(?:for|to) (?P<count>[\w.-]+(?:[ -][\w.-]+)?) (?:people|guests?|diners?|servings?|portions?|buns?)\b", re.I)
SUBSTITUTION = re.compile(r"\b(?:substitut\w*|replac\w*|instead|swap|without)\b", re.I)
PREPARATION = re.compile(r"\b(?:prepare|how to cook|cook it|(?:cooking|preparation) instructions|directions|steps|method)\b", re.I)
FULL_RECIPE = re.compile(r"\b(?:full|complete|entire) recipe\b", re.I)
INGREDIENTS_AND_STEPS = re.compile(r"\b(?:ingredients|quantities|need|ingredient list)\b", re.I)
SUBSTITUTION_PLAN = re.compile(r"^\s*substitution plan for (?P<ingredient>.+?) in .+?[.!?]?\s*$", re.I)
GRAPH_LOOKUP = re.compile(r"^\s*graph substitutions for\b", re.I)
GRAPH_EXCLUSION = re.compile(r"\b(?:without|avoid)\s+(gluten|milk|eggs|soy|nuts|peanuts|sesame|fish|celery|mustard)\b", re.I)
GENERIC_RECIPE_NAME = re.compile(r"(?:(?:this|that|the) )?(?:recipe|dish|batch)|this|that|it|buns?|people|portions?|servings?")
REMOVE_DAIRY = re.compile(r"\b(?:remove|omit|skip|leave out) (?:the )?(?:dairy|milk)\b", re.I)
DAIRY_FREE = re.compile(r"\bdairy[- ]free\b|\bwithout (?:dairy|milk|butter)\b|" + REMOVE_DAIRY.pattern, re.I)
ADAPT_RECIPE = re.compile(
    r"(?:^|[.!?;]|\band\b(?=\s+(?:adapt|modify)\b))\s*"
    r"(?:(?:(?:can|could|would) you|how (?:can|do) (?:i|we))\s+)?(?:please\s+)?"
    r"(?:(?:adapt|adjust|modify)\b(?!\s+(?:(?:the )?(?:servings?|yield|amounts?)\b|for\s+\d))"
    r"|make\b[^.!?;]{0,80}\b(?:suitable|dairy[- ]free|without (?:dairy|milk|butter))\b|"
    + REMOVE_DAIRY.pattern + r")",
    re.I,
)
ALLERGY_RECIPIENT = re.compile(
    r"\b(?:someone|anyone|a (?:guest|person|child)|people) (?:with|who has) "
    r"(?:an? )?([^.!?;]{1,60}?) allerg(?:y|ies)\b",
    re.I,
)
VEGAN = re.compile(r"\bvegan\b", re.I)
DIET_TAG = re.compile(r"\b(vegan|vegetarian|gluten[- ]free|dairy[- ]free)\b", re.I)
DIET_DECLARATION = re.compile(r"\b(?:i am|i'm|we are|we're|i eat|we eat|i follow|we follow)\s+(?:a\s+)?"
                              r"(vegan|vegetarian|gluten[- ]free|dairy[- ]free)\b", re.I)
OMIT_BUTTER = re.compile(r"\b(?:omit|skip|leave out) (?:the )?(?:finishing )?butter\b", re.I)
PROPOSED_INGREDIENT = re.compile(
    r"\b(?:can|could|should|may) (?:i|we) (?:use|add|keep)\s+(?P<ingredient>[^.?!,]+)"
    r"|\b(?:but|and) keep\s+(?P<kept>[^.?!,]+)",
    re.I,
)


MissingDetail = Literal["recipe", "servings", "ingredient", "from_unit", "to_unit", "pantry"]
CHOICES = {"first": 0, "second": 1, "third": 2}
NEW_REQUEST = re.compile(
    r"^(?:(?:actually|please)\s+)?(?:can|could|would|how|what|which|find|search|show|give|"
    r"scale|make|prepare|convert|tell|i|we|thanks|thank you|hello|hi|hey)\b"
)
CURRENT_BATCH = re.compile(r"\b(?:now|current|scaled|this batch)\b", re.IGNORECASE)
PANTRY_ITEMS_REQUIRED = "I couldn't match those pantry items. List an ingredient, or say you have everything to browse the catalog."


class PendingRequest(TypedDict):
    detail: MissingDetail
    prompt: str
    question: str
    action: RecipeAction
    recipe_id: str | None
    target_servings: float | None
    conversion: dict | None
    choices: list[str]
    requested_diet_variant: NotRequired[str | None]
    adapt_dairy_free: NotRequired[bool]
    replacements: NotRequired[list[str]]
    conversion_objectives: NotRequired[list[dict]]


class RecipeState(TypedDict, total=False):
    question: str
    request_question: str
    resolved_recipe_id: str | None
    pending_request: PendingRequest | None
    pantry_items: list[str]
    saved_pantry: list[str]
    pantry_context: CatalogFilters | None
    pantry_constraints: CatalogFilters | None
    pantry_options: list[str]
    pantry_scope: list[str] | None
    conversation_intent: ConversationIntent | None
    conversation_message: str | None
    last_answer: str | None
    last_source: str | None
    selected_recipe_id: str | None
    selected_recipe_title: str | None
    selected_recipe_servings: int | float | None
    selected_recipe_ingredients: list[dict]
    selected_recipe_steps: list[str] | None
    selected_recipe_adaptation: str | None
    proposed_recipe: dict | None
    retrieval_recipe_id: str | None
    unresolved_recipe: bool
    allergies: list[str]
    ingredient_allergies: list[str]
    turn_exclusions: list[str]
    catalog_filters: CatalogFilters | None
    route: Route
    action: RecipeAction | Literal["discover_recipes", "plan_substitution", "graph_substitution", "culinary_knowledge", "external_discovery"]
    target_servings: float | None
    requested_recipe: str | None
    conversion: dict | None
    conversion_objectives: list[dict]
    tool_calls: list[dict]
    objectives: list[dict]
    discovery_query: str | None
    requested_diet_variant: str | None
    adapt_dairy_free: bool
    selected_diet_variant: str | None
    saved_diets: list[str]
    turn_diets: list[str]
    replacements: list[str]
    active_replacements: list[str]
    external_recipe: dict | None
    evidence_check: dict
    selected_recipe_source: str | None
    retrieved_chunks: list[dict]
    generation_chunks: list[dict]
    tool_name: str | None
    tool_error: str | None
    tool_latency_ms: float | None
    external_retrieval: dict | None
    model_error: dict | None
    direct_answer: bool
    component_ms: dict
    substitution_ingredient: str | None
    guardrail: str | None
    nemo_input_passed: bool
    generation_outcome: str | None
    tool_arguments: dict | None
    tool_result: dict | None
    answer: str


def recipe_name_key(text: str) -> str:
    unaccented = "".join(char for char in normalize("NFKD", text) if not combining(char))
    return " ".join(re.findall(r"[^\W_]+", unaccented.casefold()))


def recipe_names(recipe: dict) -> set[str]:
    aliases = recipe_knowledge().get(recipe["id"], {}).get("aliases", [])
    names = [recipe["id"], recipe["title"], *re.split(r"[()]", recipe["title"]), *aliases]
    return {recipe_name_key(name) for name in names} - {""}


def find_mentioned_recipes(question: str) -> list[dict]:
    question_words = f" {recipe_name_key(question)} "
    return [
        recipe for recipe in load_recipes()
        if any(f" {name} " in question_words for name in recipe_names(recipe))
    ]


def has_explicit_recipe_name(name: str | None, question: str) -> bool:
    if name is None:
        return False

    key = recipe_name_key(name)
    return bool(
        key
        and not GENERIC_RECIPE_NAME.fullmatch(key)
        and f" {key} " in f" {recipe_name_key(question)} "
    )


def measurement_ingredients(ingredients, requested, title):
    key = recipe_name_key(requested)
    if key in {"main ingredient", "primary ingredient"}:
        return [item for item in ingredients if has_explicit_recipe_name(item["name"], title or "")]
    normalized = normalize_ingredient(requested)
    exact = [item for item in ingredients if ingredient_form(item["name"], item["unit"]) == normalized
             or recipe_name_key(item["name"]) == key]
    return exact or [item for item in ingredients if key and recipe_name_key(item["name"]).endswith(" " + key)]


def resolve_recipe_reference(state: RecipeState) -> tuple[str | None, str | None]:
    if recipe_id := state.get("resolved_recipe_id"):
        return recipe_id, None
    question = state["question"]
    mentioned = find_mentioned_recipes(question)
    if len(mentioned) > 1:
        return None, "Which recipe do you mean?"
    if mentioned:
        return mentioned[0]["id"], None
    if not state.get("unresolved_recipe") and (external := state.get("external_recipe")):
        if has_explicit_recipe_name(external["title"], question):
            return external["recipe_id"], None
    if has_explicit_recipe_name(state.get("requested_recipe"), question):
        return None, "I couldn't match that recipe by name. Try finding it first."
    if state.get("unresolved_recipe"):
        return None, "The recipe from your latest request is unresolved. Which saved recipe do you mean?"
    if state.get("action") == "recipe_steps" and not RECIPE_REFERENCE.search(question):
        return None, "I couldn't confirm the dish you asked about. Which recipe do you mean?"
    return state.get("selected_recipe_id"), None


def reply(route: Route, answer: str = "") -> RecipeState:
    return {"route": route, "answer": answer, "retrieved_chunks": [], "generation_chunks": [],
            "tool_name": None, "tool_error": None, "tool_latency_ms": None, "tool_arguments": None, "tool_result": None}


def clarify(
    state: RecipeState,
    detail: MissingDetail,
    answer: str,
    *,
    recipe_id: str | None = None,
    choices: list[str] | None = None,
) -> RecipeState:
    update = reply("conversation", answer)
    update["pending_request"] = {
        "detail": detail,
        "prompt": answer,
        "question": state.get("request_question", state["question"]),
        "action": state["action"],
        "recipe_id": recipe_id,
        "target_servings": state.get("target_servings"),
        "conversion": state.get("conversion"),
        "choices": choices or [],
    }
    if detail == "servings":
        update["pending_request"].update(
            requested_diet_variant=state.get("requested_diet_variant"),
            adapt_dairy_free=state.get("adapt_dairy_free", False),
            replacements=state.get("replacements", []),
        )
    if detail in {"servings", "recipe"} and state.get("conversion_objectives"):
        update["pending_request"]["conversion_objectives"] = state["conversion_objectives"]
    return update


def ask_for_recipe(state: RecipeState, answer: str) -> RecipeState:
    choices = find_mentioned_recipes(state["question"])
    if len(choices) > 1:
        names = [f"{number}. {recipe['title']}" for number, recipe in enumerate(choices, start=1)]
        answer = "\n".join(["Which recipe do you mean?", *names])
    return clarify(state, "recipe", answer, choices=[recipe["id"] for recipe in choices])


def choice_index(question: str) -> int | None:
    key = recipe_name_key(question).removeprefix("use ").removeprefix("the ").removesuffix(" one")
    if key in CHOICES:
        return CHOICES[key]
    if re.fullmatch(r"[1-9]", key):
        return int(key) - 1
    return None


def resume_request(state: RecipeState, pending: PendingRequest) -> RecipeState | None:
    question = state["question"]
    detail = pending["detail"]
    resumed: RecipeState = {
        "action": pending["action"],
        "request_question": pending["question"],
        "resolved_recipe_id": pending["recipe_id"],
        "target_servings": pending["target_servings"],
        "requested_recipe": None,
        "conversion": pending["conversion"],
        "pending_request": None,
        "conversion_objectives": pending.get("conversion_objectives", []),
    }
    if detail == "recipe":
        choices = pending["choices"]
        key = recipe_name_key(question).removesuffix(" please")
        index = choice_index(question)
        if choices and index is not None and index < len(choices):
            resumed["resolved_recipe_id"] = choices[index]
            return resumed
        matches = [recipe for recipe in load_recipes() if key in recipe_names(recipe)]
        if len(matches) != 1 or choices and matches[0]["id"] not in choices:
            return None
        resumed["resolved_recipe_id"] = matches[0]["id"]
    elif detail == "servings":
        count = serving_count_reply(question)
        if count is None:
            current = state.get("selected_recipe_servings") if pending["recipe_id"] == state.get("selected_recipe_id") else None
            _, count = serving_adjustment(question, current)
        if count is None:
            return None
        resumed.update(target_servings=count, requested_diet_variant=pending.get("requested_diet_variant"),
                       adapt_dairy_free=pending.get("adapt_dairy_free", False), replacements=pending.get("replacements", []))
    elif detail == "pantry":
        if NEW_REQUEST.match(recipe_name_key(question)) and not PANTRY_INTRO.match(question.strip()):
            return None
        items = ingredients_in_request(question) or pantry_items(question)
        if not any(normalize_pantry_item(item) for item in items):
            return None
        resumed["pantry_items"] = items
    else:
        conversion = dict(pending["conversion"] or {})
        text = question.strip().rstrip(".!?").strip().lower()
        if detail == "ingredient":
            amount = EXPLICIT_AMOUNT.fullmatch(text)
            if amount:
                conversion.update(
                    ingredient_name=None,
                    amount=float(amount["amount"]),
                    from_unit=UNIT_ALIASES.get(amount["unit"] or ""),
                )
            else:
                name = normalize_ingredient(text.removeprefix("the "))
                if name is None:
                    return None
                conversion.update(ingredient_name=name, amount=None, from_unit=None)
        else:
            unit = UNIT_ALIASES.get(text.removeprefix("in ").removeprefix("to "))
            if unit is None:
                return None
            conversion[detail] = unit
        resumed["conversion"] = conversion
    return resumed


def format_ingredients(recipe: dict) -> str:
    from fractions import Fraction

    def amount(quantity, unit):
        fraction = Fraction(quantity).limit_denominator(8)
        if (unit in {"cup", "tsp", "tbsp", "piece", "pc", "clove", "pinch"}
                and fraction.denominator in {2, 3, 4, 8} and abs(quantity - fraction) < 1e-8):
            whole, remainder = divmod(fraction.numerator, fraction.denominator)
            return f"{whole} {remainder}/{fraction.denominator}" if whole else str(fraction)
        return f"{quantity:.8g}"

    return "\n".join(
        f"- {amount(item['quantity'], item['unit'])} {item['unit']} {item['name']}"
        for item in recipe["ingredients"]
    )


def recipe_listing_line(recipe: dict) -> str:
    line = f"- {recipe['title']} ({recipe['cooking_time_min']:g} min)"
    if prerequisite := recipe.get("time_prerequisite"):
        line += f" · {prerequisite}"
    return line


def saved_batch(recipe: dict, state: RecipeState) -> dict:
    if recipe["id"] == state.get("selected_recipe_id") and state.get("selected_recipe_servings") is not None:
        return {
            "recipe_id": recipe["id"],
            "title": recipe["title"],
            "servings": state["selected_recipe_servings"],
            "ingredients": state["selected_recipe_ingredients"],
            "steps": state.get("selected_recipe_steps"),
            "adaptation": state.get("selected_recipe_adaptation"),
            "replacements": state.get("active_replacements", []),
            "source": state.get("selected_recipe_source"),
            "diet_variant": state.get("selected_diet_variant"),
        }
    return {"recipe_id": recipe["id"], "title": recipe["title"],
            "servings": recipe["servings"], "ingredients": recipe["ingredients"]}


def allergen_conflict_message(conflicts: dict[str, tuple[str, ...]]) -> str:
    details = "; ".join(f"{name} contains {', '.join(allergens)}" for name, allergens in conflicts.items())
    return f"That conflicts with the dietary restriction for this chat. {details}. Check the actual product labels and cross-contact."


def dietary_exclusions(question: str) -> set[str]:
    exclusions = {"milk", "eggs", "fish", "crustaceans", "molluscs"} if VEGAN.search(question) else set()
    if DAIRY_FREE.search(question):
        exclusions.add("milk")
    if re.search(r"\b(?:gluten[- ]free|without gluten)\b", question, re.I):
        exclusions.add("gluten")
    return exclusions


def retrieve_recipe(state: RecipeState, *, strategy="section", rerank=False) -> RecipeState:
    question = state.get("request_question", state["question"])
    update = reply("retrieval")
    asks_servings = bool(SERVING_COUNT_QUESTION.search(question))
    recipe = None
    direct = state.get("direct_answer", False)
    if recipe_id := state.get("resolved_recipe_id"):
        recipe = get_recipe(recipe_id)
    elif asks_servings:
        mentioned = find_mentioned_recipes(question)
        if len(mentioned) > 1:
            return ask_for_recipe(state, "Which recipe's serving count do you want?")
        if mentioned:
            recipe = mentioned[0]
            current_servings = state.get("selected_recipe_servings")
            if (
                recipe["id"] == state.get("selected_recipe_id")
                and current_servings is not None
                and CURRENT_BATCH.search(question)
            ):
                update["answer"] = f"{recipe['title']} makes {current_servings:g} servings."
                return update
        elif RECIPE_REFERENCE.search(question):
            if state.get("unresolved_recipe"):
                return ask_for_recipe(state, "Which saved recipe's serving count do you want?")
            title = state.get("selected_recipe_title")
            servings = state.get("selected_recipe_servings")
            if title is None or servings is None:
                return ask_for_recipe(state, "Which recipe's serving count do you want?")
            update["answer"] = f"{title} makes {servings:g} servings."
            return update

    trusted_recipe = recipe is not None
    if recipe is None or not direct and not asks_servings:
        try:
            start = perf_counter()
            timings = {}
            hits = retrieve(question, strategy=strategy, top_k=4, rerank=rerank, timings=timings)
            refined = False
            if recipe and not any(hit["recipe_id"] == recipe["id"] for hit in hits):
                retry_timing = {}
                hits = retrieve(f"{recipe['title']}. {question}", strategy=strategy, top_k=4, rerank=rerank,
                                timings=retry_timing, recipe_id=recipe["id"])
                timings.update({f"corrective {name}": elapsed for name, elapsed in retry_timing.items()})
                refined = True
            update["evidence_check"] = {"local_identity_confirmed": recipe is not None,
                                        "candidate_count": len(hits), "corrective_attempts": int(refined),
                                        "matching_passages": sum(recipe is not None and h["recipe_id"] == recipe["id"] for h in hits)}
            update["component_ms"] = {**state["component_ms"], **timings, "retrieval": round((perf_counter() - start) * 1000, 1)}
            if not hits and recipe is None:
                return {**reply("conversation", "I couldn't find that information in the recipe collection. Try naming the recipe."),
                        "unresolved_recipe": True}
            if recipe is None:
                recipe = get_recipe(hits[0]["recipe_id"])
        except (ChromaError, RuntimeError, OSError, KeyError):
            return {**reply("conversation", "Recipe search is unavailable right now. Try your request again."),
                    "unresolved_recipe": True}
        update["retrieved_chunks"] = hits

    update["retrieval_recipe_id"] = recipe["id"]
    if trusted_recipe:
        update["proposed_recipe"] = saved_batch(recipe, state)
    else:
        update["unresolved_recipe"] = True
    if direct and ALLERGY_QUERY.search(question):
        update["answer"] = allergen_answer(recipe["id"], recipe["title"])
        if ("milk" in state.get("turn_exclusions", ()) and "milk" in recipe["allergens"]
                and re.search(r"\b(?:adapt|safe for me|substitut\w*)\b", question, re.I)):
            update["answer"] += "\n\nThis recipe is unsuitable as written for a milk allergy."
            if any(item["name"] == "plain yogurt" for item in recipe["ingredients"]):
                update["answer"] += (
                    " If you want to test an adaptation, look for a plain, unsweetened plant-based yogurt "
                    "with ingredients and cross-contact you can verify. Its consistency may differ from dairy yogurt. "
                    "The saved recipe has no verified quantity or method for this replacement."
                )
            if recipe["id"] == "chicken_karahi":
                update["answer"] += (" A separate recipe supports leaving out the dairy finish. Ask to make this batch "
                                     "dairy-free to get the measured oil-based variation. "
                                     "[Pakistan Eats recipe](https://www.pakistaneats.com/recipes/chicken-karahai/)")
    elif asks_servings:
        update["answer"] = f"{recipe['title']} makes {recipe['servings']:g} servings."
    else:
        current = (recipe["id"] == state.get("selected_recipe_id") and state.get("selected_recipe_servings") is not None
                   and (CURRENT_BATCH.search(question) or state.get("selected_recipe_adaptation")))
        servings = state.get("selected_recipe_servings") if current else recipe["servings"]
        ingredients = state.get("selected_recipe_ingredients") if current else recipe["ingredients"]
        update["answer"] = f"{recipe['title']} ({servings:g} servings)\n\n{format_ingredients({'ingredients': ingredients})}"
    return update


def show_recipe_steps(state: RecipeState) -> RecipeState:
    update = reply("retrieval")
    recipe_id, clarification = resolve_recipe_reference(state)
    if recipe_id is None:
        return {**ask_for_recipe(state, clarification or "Which recipe would you like to make?"),
                "unresolved_recipe": True}
    external = state.get("external_recipe")
    if external and recipe_id == external["recipe_id"]:
        if state["turn_exclusions"] or state.get("ingredient_allergies") or CONSTRAINT.search(state["question"]):
            return reply("conversation", "The external recipe's dietary compatibility is unverified. Check the source and product labels.")
        return {**update, "answer": format_external_recipe(external, {
            "ingredients": state["selected_recipe_ingredients"], "servings": state["selected_recipe_servings"]})}

    recipe = get_recipe(recipe_id)
    original_servings = recipe["servings"]
    if not recipe["steps"]:
        return reply("conversation", f"There are no preparation steps saved for {recipe['title']}.")

    batch = saved_batch(recipe, state)
    update["proposed_recipe"] = batch
    if adapted_steps := batch.get("steps"):
        update["answer"] = "\n".join(f"{index}. {step}" for index, step in enumerate(adapted_steps, 1))
        if INGREDIENTS_AND_STEPS.search(state["request_question"]):
            update["answer"] = f"{batch['title']} ({batch['servings']:g} servings)\n\n{format_ingredients(batch)}\n\n" + update["answer"]
        return update

    servings = batch["servings"]
    steps = recipe_sections(recipe)["steps"]
    if servings is not None and servings != original_servings:
        steps = (
            f"These are the original directions for {original_servings:g} servings. "
            f"For your {servings:g}-serving batch, follow the scaled ingredient quantities "
            f"and yield wherever they differ from these directions.\n\n"
            f"{steps}"
        )
    update["answer"] = (f"{batch['title']} ({servings:g} servings)\n\n{format_ingredients(batch)}\n\n" + steps
                        if INGREDIENTS_AND_STEPS.search(state["request_question"]) else steps)
    return update


def format_external_recipe(recipe: dict, batch: dict) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(recipe["steps"], 1))
    provider = "Tavily" if recipe.get("provider") == "tavily" else "registered publisher"
    notes = recipe.get("unscaled_notes", [])
    extras = "\n\nPublisher items without scalable amounts:\n" + "\n".join(f"- {note}" for note in notes) if notes else ""
    return (f"**{recipe['title']}** · {batch['servings']:g} servings\n\n"
            f"{format_ingredients(batch)}{extras}\n\n**Preparation**\n\n{steps}\n\n"
            f"[External recipe source · {provider}]({recipe['source']})\n\n"
            "Check package ingredients and cross-contact against your dietary requirements.")


HELP_REPLY = "I can find recipes based on what you have, show the steps, scale a batch, and convert metric units."
CONVERSATION_REPLIES = {
    "thanks": "You're welcome!",
    "greeting": "Hi! " + HELP_REPLY,
    "farewell": "See you next time!",
    "help": HELP_REPLY + " Try asking what goes into chipá.",
    "feedback": "Which recipe or detail should I correct?",
    "off_topic": "I can help with cooking and recipes. " + HELP_REPLY,
}


def reply_to_conversation(state: RecipeState) -> RecipeState:
    if message := state.get("conversation_message"):
        return reply("conversation", message)

    intent = state.get("conversation_intent") or "off_topic"
    if intent == "current_recipe":
        title = state.get("selected_recipe_title")
        servings = state.get("selected_recipe_servings")
        if title is not None and servings is not None:
            return reply("conversation", f"You selected {title} for {servings:g} servings.")
        return reply("conversation", "Ask about a recipe first and I'll remember it here.")
    if intent == "repeat":
        return reply("conversation", state.get("last_answer") or "There's no earlier recipe answer to repeat yet.")
    if intent == "source":
        return reply("conversation", state.get("last_source") or "There's no earlier recipe source to show yet.")
    if intent == "cancel":
        update = reply("conversation", "I cancelled the pending request." if state.get("pending_request") else "There is no pending request.")
        update["pending_request"] = None
        return update
    if intent == "reset":
        return {
            **reply("conversation", "Let's start fresh. Which recipe would you like to find?"),
            "selected_recipe_id": None,
            "selected_recipe_title": None,
            "selected_recipe_servings": None,
            "selected_recipe_ingredients": [],
            "selected_recipe_steps": None,
            "selected_recipe_adaptation": None,
            "unresolved_recipe": False,
            "allergies": [],
            "ingredient_allergies": [],
            "saved_pantry": [],
            "pantry_context": None,
            "pantry_options": [],
            "saved_diets": [],
            "turn_diets": [],
            "active_replacements": [],
            "external_recipe": None,
            "selected_recipe_source": None,
            "selected_diet_variant": None,
            "turn_exclusions": [],
            "catalog_filters": None,
            "pending_request": None,
            "last_answer": None,
            "last_source": None,
        }
    update = reply("conversation", CONVERSATION_REPLIES[intent])
    if intent == "feedback":
        update["pending_request"] = None
    return update


def remember_answer(state: RecipeState) -> RecipeState:
    if state["route"] == "conversation" or state["action"] == "retrieval" and state.get("generation_outcome"):
        return {}
    action = state["action"]
    if action == "external_discovery":
        return {"last_answer": state["answer"]} if state.get("proposed_recipe") else {}
    title = (state.get("proposed_recipe") or {}).get("title") or state.get("selected_recipe_title")
    if action == "convert_units":
        source = "The FastMCP convert_units tool converted that amount."
        if title and ((state.get("conversion") or {}).get("ingredient_name")
                      or any(operation.get("ingredient_name") for operation in state.get("conversion_objectives", []))):
            external = state.get("external_recipe")
            batch_id, _ = resolve_recipe_reference(state)
            source = external["source"] if external and external["recipe_id"] == batch_id else (
                source + f" It used the active batch for {title}."
            )
    elif action == "pantry":
        source = "The FastMCP suggest_pantry_recipes tool ranked recipes by missing ingredients."
    elif action == "discover_recipes":
        source = "The results come from the saved recipe filters."
    elif action == "mcp_tool":
        external = (state.get("proposed_recipe") or {}).get("external_origin")
        source = external["source"] if external else f"The FastMCP scale_recipe tool scaled the saved recipe for {title}."
    else:
        source = f"The answer used the saved recipe for {title}."
    return {"last_answer": state["answer"], "last_source": source}


def build_graph(
    mcp_url: str = DEFAULT_MCP_URL,
    *,
    router: IntentRouter = route_offline,
    answerer: RecipeAnswerer | None = None,
    strategy: Literal["fixed", "section"] = "section",
    rerank: bool = False,
    rails=None,
):
    """Build one graph and reuse it across turns to keep thread memory."""
    if offline_enabled() and not is_loopback(mcp_url):
        raise ValueError("Offline mode requires a loopback MCP endpoint.")

    async def plan_request(state: RecipeState) -> RecipeState:
        question = state["question"]
        plan: RecipeState = {
            "request_question": question,
            "model_error": None,
            "component_ms": {},
            "guardrail": None,
            "nemo_input_passed": False,
            "generation_outcome": None,
            "substitution_ingredient": None,
            "direct_answer": False,
            "resolved_recipe_id": None,
            "pantry_items": [],
            "pantry_constraints": None,
            "pantry_scope": None,
            "proposed_recipe": None,
            "retrieval_recipe_id": None,
            "catalog_filters": None,
            "turn_exclusions": [],
            "target_servings": None,
            "requested_recipe": None,
            "conversion": None,
            "conversion_objectives": [],
            "objectives": [],
            "discovery_query": None,
            "external_retrieval": None,
            "requested_diet_variant": None,
            "adapt_dairy_free": False,
            "replacements": [],
            "tool_calls": [],
            "evidence_check": {},
            "conversation_intent": None,
            "conversation_message": None,
        }
        if not question.strip() or len(question) > 4000:
            return {**plan, "action": "conversation", "conversation_message": "Enter a cooking question of 1–4,000 characters."}
        if INJECTION.search(question):
            return {**plan, "action": "conversation", "guardrail": "explicit instruction override",
                    "conversation_message": "I can help with recipes, ingredient information and kitchen measurements."}
        declared, other_foods, catalog_question = parse_allergy_declaration(question)
        adaptation_request = bool(ADAPT_RECIPE.search(catalog_question))
        if adaptation_request and (recipient := ALLERGY_RECIPIENT.search(catalog_question)):
            recipient_allergens, recipient_foods = classify_allergy_foods(recipient[1])
            declared |= recipient_allergens
            other_foods = (*other_foods, *recipient_foods)
        allergies = set(state.get("allergies", [])) | declared
        normalized_foods = {normalize_ingredient(food) for food in other_foods}
        named_foods = normalized_foods - {None}
        ingredient_allergies = set(state.get("ingredient_allergies", [])) | named_foods
        saved_diets = set(state.get("saved_diets", [])) | {
            value.lower().replace(" ", "-") for value in DIET_DECLARATION.findall(question)
        }
        exclusions = allergies | dietary_exclusions(question + " " + " ".join(saved_diets))
        plan["allergies"] = sorted(allergies)
        plan["ingredient_allergies"] = sorted(ingredient_allergies)
        plan["saved_diets"] = sorted(saved_diets)
        plan["turn_diets"] = sorted(saved_diets | {value.lower().replace(" ", "-") for value in DIET_TAG.findall(question)})
        plan["turn_exclusions"] = sorted(exclusions)
        if UNSAFE_PREPARATION.search(question):
            return {**plan, "action": "conversation", "guardrail": "unsafe preparation or storage request", "conversation_message":
                    unsafe_preparation_reply(question)}
        if rails:
            rail_start = perf_counter()
            try:
                allowed = await rails.allow_input(question)
            except Exception:
                plan["component_ms"]["input guardrail"] = round((perf_counter() - rail_start) * 1000, 1)
                return {**plan, "action": "conversation", "guardrail": "NeMo input unavailable",
                        "conversation_message": "The optional safety service could not validate this request."}
            plan["component_ms"]["input guardrail"] = round((perf_counter() - rail_start) * 1000, 1)
            if not allowed:
                return {**plan, "action": "conversation", "guardrail": "NeMo input blocked",
                        "conversation_message": "I can help with grounded recipe information and kitchen measurements."}
            plan["guardrail"] = "NeMo input passed"
            plan["nemo_input_passed"] = True
        if intent := local_intent(question):
            if intent in {"thanks", "repeat", "source"}:
                plan["catalog_filters"] = state.get("catalog_filters")
            return {**plan, "action": "conversation", "conversation_intent": intent}
        if explanation := culinary_answer(question):
            return {**plan, "action": "conversation", "conversation_message": explanation}

        conversions = explicit_conversions(question)
        measurements = recipe_conversions(question)
        operations = conversions + measurements
        if len(operations) > MAX_OPERATIONS:
            return {**plan, "action": "conversation",
                    "conversation_message": f"Please send at most {MAX_OPERATIONS} ingredient measurements or conversions at a time."}
        split_request = re.split(r"\s*(?:;|,?\s+and)\s+(?=convert\b)", question, maxsplit=1, flags=re.I)
        mixed = bool(operations and len(split_request) > 1 and (
            find_mentioned_recipes(question) or state.get("selected_recipe_id") and RECIPE_REFERENCE.search(question)
        ))

        if None in normalized_foods:
            message = ("I couldn't identify every allergen you named. Please specify the ingredients to avoid before I adapt the recipe."
                       if adaptation_request else
                       "I couldn't match every allergen or ingredient you named. Which ingredient should I check in the catalog?")
            return {**plan, "action": "conversation", "conversation_message": message}

        pending = state.get("pending_request")
        previous_filters = state.get("catalog_filters")
        pantry_context = state.get("pantry_context")
        inventory = state.get("saved_pantry", [])
        pantry_request = is_pantry_request(catalog_question)
        supplied = ingredients_in_request(catalog_question) if pantry_request else []
        recent_pantry = state.get("action") == "pantry"
        pantry_subset = recent_pantry and PANTRY_SUBSET.search(catalog_question)
        pantry_retry = recent_pantry and PANTRY_RETRY.fullmatch(catalog_question)
        changed_inventory = pantry_update(catalog_question, inventory) if pantry_context is not None and (
            recent_pantry or re.match(r"^(?:actually[,]?\s+)?i\s", catalog_question, re.I)
        ) else None
        pantry_refinement = pantry_context is not None and (
            changed_inventory is not None or pantry_subset or pantry_retry
            or (recent_pantry and PANTRY_FOLLOWUP.search(catalog_question)) or (
                pantry_request and (not supplied or pending and pending["detail"] == "pantry")
            )
        )
        if state.get("action") == "pantry" and (options := state.get("pantry_options")):
            selection = re.sub(r"^(?:(?:i ll|i will) (?:make|cook|try|go with)|(?:choose|pick|use))\s+", "",
                               recipe_name_key(catalog_question), flags=re.I)
            index = choice_index(selection)
            chosen = options[index] if index is not None and index < len(options) else next(
                (option for option in options if selection in recipe_names(get_recipe(option))), None
            )
            if chosen:
                recipe = get_recipe(chosen)
                if (not matches_constraints(recipe, None, saved_diets, set(), allergies)
                        or listed_exclusion_conflicts(recipe["ingredients"], ingredient_allergies)):
                    return {**plan, "action": "conversation", "conversation_message":
                            "That recommendation no longer meets your recorded restrictions."}
                return {**plan, "action": "recipe_steps", "resolved_recipe_id": chosen, "pending_request": None}
        if (pantry_request or pantry_refinement) and not assumes_all_ingredients(catalog_question):
            constraints = dict(pantry_context or {}) if pantry_refinement else {}
            constraints.update(pantry_constraints(question))
            if changed_inventory is not None:
                plan["saved_pantry"] = changed_inventory
            if pantry_subset:
                plan["pantry_scope"] = state.get("pantry_options") or None
            elif pantry_retry:
                plan["pantry_scope"] = state.get("pantry_scope")
            return {**plan, "action": "pantry", "pantry_items": supplied, "pantry_constraints": constraints,
                    "pending_request": None, "pantry_options": []}
        if not ALLERGY_QUERY.search(catalog_question):
            discovery_parts = re.split(r"\s*(?:;|,?\s+and)\s+(?=scale\b)", catalog_question, maxsplit=1, flags=re.I)
            filters = parse_catalog_filters(discovery_parts[0])
            if filters is None and assumes_all_ingredients(catalog_question, standalone=True):
                previous_pantry = None
                if pending and pending["detail"] == "pantry":
                    previous_pantry = pending["question"]
                elif state.get("action") == "pantry":
                    previous_pantry = state.get("request_question")
                filters = {**(previous_filters or {})}
                if previous_pantry:
                    filters.update(pantry_context if pantry_context is not None else pantry_constraints(previous_pantry))
            if filters is None and previous_filters is not None and pending is None:
                if update := parse_catalog_update(catalog_question):
                    filters = {**previous_filters, **update}
                    if "excluded_ingredients" in update:
                        known = {name for name in previous_filters.get("excluded_ingredients", [])
                                 if name == "dairy" or normalize_ingredient(name) is not None}
                        filters["excluded_ingredients"] = sorted(known | set(update["excluded_ingredients"]))
            if filters is not None:
                scale_goal = await route_offline(discovery_parts[1], None) if len(discovery_parts) > 1 else None
                return {**plan, "action": "discover_recipes", "catalog_filters": filters, "pending_request": None,
                        "target_servings": scale_goal.target_servings if scale_goal else None}

        if pending and not ALLERGY_QUERY.search(question) and not pantry_request:
            if resumed := resume_request(state, pending):
                plan["turn_exclusions"] = sorted(exclusions | dietary_exclusions(pending["question"]))
                return {**plan, **resumed}
            if pending["detail"] == "pantry" and PANTRY_INTRO.match(question.strip()):
                return {**plan, "action": "conversation", "conversation_message": PANTRY_ITEMS_REQUIRED}
            words = recipe_name_key(question)
            if not NEW_REQUEST.match(words) and (
                pending["detail"] == "pantry" or len(words.split()) <= 5 and not find_mentioned_recipes(question)
            ):
                return {**plan, "action": "conversation", "conversation_message": pending["prompt"]}
        if re.fullmatch(r"(?:use )?(?:the )?(?:first|second|third)(?: one)?", recipe_name_key(question)):
            return {**plan, "action": "conversation", "conversation_message": "Which recipe do you mean? You can give its name."}

        named = find_mentioned_recipes(question)
        recipe_id = named[0]["id"] if len(named) == 1 else None
        if not named and not state.get("unresolved_recipe") and (external := state.get("external_recipe")):
            if has_explicit_recipe_name(external["title"], question):
                recipe_id = external["recipe_id"]
        if not named and not recipe_id and (dish := public_dish(question)) and (
            not re.search(r"\bramen\b", dish, re.I) or not offline_enabled() and getenv("FLAVOR_EXTERNAL_RECIPES") == "1"
        ):
            adjusted, count = serving_adjustment(question, None)
            if not adjusted:
                yields = {serving_count_reply(match["count"]) for match in MENTIONED_YIELD.finditer(question)}
                count = yields.pop() if len(yields) == 1 else None
            bulk_metrics = any(metric_batch_request(question))
            return {**plan, "action": "external_discovery", "discovery_query": dish, "target_servings": count,
                    "conversion_objectives": conversions + ([] if bulk_metrics else measurements), "pending_request": None}
        if not named and not exclusions and not ingredient_allergies and not plan["turn_diets"]:
            topic = public_topic(question)
            if (topic or culinary_passages(question)) and not (
                state.get("selected_recipe_id") and RECIPE_REFERENCE.search(question)
            ):
                return {**plan, "action": "culinary_knowledge", "discovery_query": topic}
        if not named and not state.get("unresolved_recipe") and (RECIPE_REFERENCE.search(question) or adaptation_request):
            recipe_id = state.get("selected_recipe_id")
        current_yield = state.get("selected_recipe_servings") if (
            not state.get("unresolved_recipe") and len(named) <= 1
            and (not recipe_id or recipe_id == state.get("selected_recipe_id"))
        ) else None
        adjustment, adjusted_yield = serving_adjustment(split_request[0] if mixed else question, current_yield)
        count_match = MENTIONED_YIELD.search(question)
        if operations and (adjustment or mixed):
            plan["conversion_objectives"] = operations
        elif measurements or len(conversions) > 1 or any(
            "ingredient" in operation or {operation["from_unit"], operation["to_unit"]} - {"g", "kg", "ml", "l"}
            for operation in conversions
        ):
            return {**plan, "action": "convert_units", "resolved_recipe_id": recipe_id,
                    "conversion_objectives": operations, "pending_request": None}
        if exclusions and (proposal := PROPOSED_INGREDIENT.search(question)):
            ingredients = re.split(r"\binstead of\b|\bin place of\b", proposal["ingredient"] or proposal["kept"],
                                   maxsplit=1, flags=re.I)[0]
            conflicts = mentioned_allergen_conflicts(ingredients, exclusions)
            if not conflicts and recipe_id and recipe_id != (state.get("external_recipe") or {}).get("recipe_id"):
                # Resolve a short name such as "cream" against this recipe's actual ingredients.
                short_name = recipe_name_key(ingredients).removeprefix("the ")
                matches = [item["name"] for item in get_recipe(recipe_id)["ingredients"]
                           if short_name and recipe_name_key(item["name"]).endswith(" " + short_name)]
                if len(matches) == 1:
                    conflicts = ingredient_allergen_conflicts(matches, exclusions)
            if conflicts:
                message = allergen_conflict_message(conflicts)
                if "ghee" in conflicts and recipe_id and recipe_id != (state.get("external_recipe") or {}).get("recipe_id"):
                    if any(item["name"] == "vegetable oil" for item in get_recipe(recipe_id)["ingredients"]):
                        message += " Keep the vegetable oil called for in the recipe. If the directions include browning aromatics, take the time to brown them for more flavor."
                if recipe_id == "sweet_lassi" and VEGAN.search(question):
                    message += (" A vegan version needs alternatives to all three dairy ingredients. "
                                "Look for unsweetened plant-based products that meet your constraints. "
                                "Almond drinks introduce a tree nut and are thinner than regular lassi. "
                                "A separate measured soy-based version is available if you leave out all dairy.")
                return {**plan, "action": "conversation", "guardrail": "ingredient allergen conflict",
                        "conversation_message": message}
        if GRAPH_LOOKUP.search(question) or (substitution_match := SUBSTITUTION_PLAN.match(question)):
            graph_lookup = bool(GRAPH_LOOKUP.search(question))
            if not recipe_id:
                return {**plan, "action": "conversation", "conversation_message": "Name one saved recipe."}
            if recipe_id == (state.get("external_recipe") or {}).get("recipe_id"):
                return {**plan, "action": "conversation",
                        "conversation_message": "Substitution tools use the local recipe corpus. I can scale the confirmed external recipe."}
            ingredient = None if graph_lookup else normalize_ingredient(substitution_match["ingredient"])
            if not graph_lookup and ingredient is None:
                return {**plan, "action": "conversation", "conversation_message": "That ingredient is not in the recipe dictionary."}
            return {**plan, "action": "graph_substitution" if graph_lookup else "plan_substitution",
                    "resolved_recipe_id": recipe_id, "substitution_ingredient": ingredient, "pending_request": None}
        if recipe_id == MASOOR_DAL_ID and re.search(r"\b(?:instead of|replace|substitute for)\s+(?:the )?ghee\b", question, re.I):
            recipe = get_recipe(recipe_id)
            scaled = local_scale(recipe_id, recipe["servings"])
            butter = next(item["quantity"] for item in scaled["ingredients"] if item["name"] == "butter")
            adapted = adapt_dairy_free_masoor_dal(recipe, scaled)
            oil = next(item["quantity"] for item in adapted["ingredients"] if item["name"] == "vegetable oil")
            return {**plan, "action": "conversation", "conversation_message":
                    f"The saved Masoor Dal uses butter, so there is no ghee to replace. For {recipe['servings']:g} servings, "
                    f"omit the {butter:g} g finishing butter or substitute {butter:g} g vegetable oil for {oil:g} g oil in total."}
        if adaptation_request and not pantry_request and (allergies or ingredient_allergies or DAIRY_FREE.search(question)):
            if not recipe_id:
                return {**plan, "action": "conversation", "conversation_message": "Name one saved recipe to adapt."}
            variants = diet_variants().get(recipe_id, {})
            milk_free = "milk" in exclusions
            variant = None
            if milk_free:
                if "dairy-free" in variants:
                    variant = "dairy-free"
                elif variants.get("vegan", {}).get("ingredients"):
                    variant = "vegan"
            elif "gluten" in exclusions and "gluten-free" in variants:
                variant = "gluten-free"
            dal_adaptation = recipe_id == MASOOR_DAL_ID and milk_free
            if variant or dal_adaptation:
                recipe = get_recipe(recipe_id)
                if adjustment:
                    target = adjusted_yield
                elif count_match:
                    target = serving_count_reply(count_match["count"])
                else:
                    target = saved_batch(recipe, state)["servings"]
                return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                        "target_servings": target, "requested_diet_variant": variant, "adapt_dairy_free": dal_adaptation,
                        "pending_request": None}
            return {**plan, "action": "conversation", "pending_request": None, "conversation_message":
                    "I don't have a verified adaptation for this recipe with those restrictions. The current batch is unchanged. "
                    "Check package labels and cross-contact before serving."}
        if ALLERGY_QUERY.search(question) and not pantry_request:
            if recipe_id and recipe_id == (state.get("external_recipe") or {}).get("recipe_id"):
                return {**plan, "action": "conversation", "conversation_message":
                        "I can't verify allergens for the external recipe. Check every package label and cross-contact."}
            if named_foods or (ingredient_allergies and PERSONAL_SAFETY.search(question) and not declared):
                foods = ", ".join(sorted(ingredient_allergies))
                if recipe_id:
                    recipe = get_recipe(recipe_id)
                    conflicts = listed_exclusion_conflicts(recipe["ingredients"], ingredient_allergies)
                    evidence = (f"lists {', '.join(sorted(conflicts))}" if conflicts else f"has no listed match for {foods}")
                    return {**plan, "action": "conversation", "conversation_message": (
                        f"{recipe['title']} {evidence}. "
                        "That checks the saved ingredients. I can't verify suitability for an allergy. Check product labels."
                    )}
                return {**plan, "action": "conversation", "conversation_message": (
                    f"I can exclude recipes that list {foods} when you browse the catalog. "
                    "I can't verify suitability for an allergy. Tell me the specific ingredient or product if you need a label check."
                )}
            if recipe_id:
                return {**plan, "action": "retrieval", "resolved_recipe_id": recipe_id,
                        "direct_answer": True, "pending_request": None, "guardrail": "stored allergen evidence"}
            if declared:
                return {**plan, "action": "conversation", "conversation_message": (
                    f"I’ll remember the {', '.join(sorted(allergies))} allergy information in this chat. "
                    "Ask for a recipe list with a time limit, or name a recipe to check its recorded ingredients. "
                    "Check product labels and cross-contact."
                )}
            return {**plan, "action": "conversation", "conversation_message": (
                "Name one saved recipe to see its allergen information. "
                "I cannot verify cross-contact or screen pantry suggestions for allergies.")}
        active_title = None if state.get("unresolved_recipe") else state.get("selected_recipe_title")
        route_question = split_request[0] if mixed else question
        offline = await route_offline(route_question, state.get("selected_recipe_title"))
        count = adjusted_yield if adjustment else (
            serving_count_reply(count_match["count"]) if count_match else offline.target_servings
        )
        variants = diet_variants().get(recipe_id, {})
        requested = next((diet for diet in variants if diet in plan["turn_diets"] or
                          diet == "dairy-free" and DAIRY_FREE.search(question)), None)
        if requested is None and recipe_id == "sweet_lassi" and DAIRY_FREE.search(route_question):
            requested = "vegan"  # The verified dairy-free option is the published soy formulation.
        if recipe_id and requested and (count is not None or re.search(r"\b(?:adapt|make|version)\b", question, re.I)):
            if not (recipe_id == "spaghetti_aglio_olio" and count is None and not re.search(r"\badapt\b", question, re.I)):
                return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                        "target_servings": count if count is not None or adjustment or count_match else
                        saved_batch(get_recipe(recipe_id), state)["servings"],
                        "requested_diet_variant": requested, "pending_request": None}
        if recipe_id and (replacements := requested_replacements(recipe_id, question)):
            if count is not None or PREPARATION.search(question) or re.match(r"^\s*(?:please\s+)?(?:swap|replace|substitute)\b", question, re.I):
                if incompatible_replacement(recipe_id, replacements, question):
                    return {**plan, "action": "conversation", "conversation_message":
                            "I couldn't verify the requested replacement and quantities. The batch is unchanged."}
                return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                        "target_servings": count if count is not None or adjustment or count_match else
                        saved_batch(get_recipe(recipe_id), state)["servings"],
                        "replacements": replacements, "pending_request": None}
        if (not named and re.search(r"\bramen\b", question, re.I)
                and re.search(r"\b(?:recipe|prepare|make|cook|ingredients|ramen)\b", question, re.I)
                and offline.route != "mcp_tool"):
            return {**plan, "action": "retrieval", "pending_request": None}
        if recipe_id == MASOOR_DAL_ID and (DAIRY_FREE.search(question) or OMIT_BUTTER.search(question)):
            if count is None and not count_match and not adjustment and offline.route != "mcp_tool":
                count = float(saved_batch(get_recipe(recipe_id), state)["servings"])
            return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                    "target_servings": count, "pending_request": None}
        if adjustment and not pantry_request:
            return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id, "requested_recipe": offline.recipe_name,
                    "target_servings": adjusted_yield, "pending_request": None}
        if recipe_id and PREPARATION.search(question) and INGREDIENTS_AND_STEPS.search(question):
            return {**plan, "action": "mcp_tool" if count is not None else "recipe_steps",
                    "resolved_recipe_id": recipe_id, "target_servings": count, "pending_request": None}
        quantity_lookup = (
            recipe_id and QUANTITY_LOOKUP.match(question) and not CHANGE_BATCH.search(question)
            and not SERVING_COUNT_QUESTION.search(question)
        )
        if quantity_lookup and (yield_match := MENTIONED_YIELD.search(question)):
            count = serving_count_reply(yield_match["count"])
            external = state.get("external_recipe") or {}
            base_servings = external["servings"] if external.get("recipe_id") == recipe_id else get_recipe(recipe_id)["servings"]
            if count is not None and count != base_servings:
                return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                        "target_servings": count, "pending_request": None}
        direct_lookup = INGREDIENT_LIST_QUESTION.match(question) or quantity_lookup
        if offline.route == "retrieval" and direct_lookup and recipe_id:
            action = "recipe_steps" if recipe_id == (state.get("external_recipe") or {}).get("recipe_id") else "retrieval"
            return {**plan, "action": action, "resolved_recipe_id": recipe_id,
                    "direct_answer": True, "pending_request": None}
        if recipe_id and recipe_id == (state.get("external_recipe") or {}).get("recipe_id") and SUBSTITUTION.search(question):
            return {**plan, "action": "conversation", "conversation_message":
                    "I can show the source recipe or scale its listed amounts. I cannot verify substitutions for this external recipe."}
        if offline.route == "retrieval" and recipe_id and SUBSTITUTION.search(question):
            return {**plan, "action": "retrieval", "resolved_recipe_id": recipe_id, "pending_request": None}
        if pantry_request:
            return {**plan, "action": "pantry", "pending_request": None}
        if re.search(r"[,;]", question):
            items = pantry_items(question)
            if len(items) >= 2 and all(normalize_pantry_item(item) for item in items):
                return {**plan, "action": "pantry", "pantry_items": items, "pending_request": None}

        try:
            start = perf_counter()
            decision = offline if offline.route in {"mcp_tool", "convert_units"} else await router(
                question, active_title)
            plan["component_ms"]["routing"] = round((perf_counter() - start) * 1000, 1)
        except (APIError, HTTPError, OutputParserException, ValueError, TimeoutError) as exc:
            return {**plan, "action": "conversation",
                    "model_error": {"stage": "router", "type": type(exc).__name__, "status": getattr(exc, "status_code", None)},
                    "conversation_message": "I couldn't interpret the request right now. Try asking again."}

        return {
            **plan,
            "action": decision.route,
            "resolved_recipe_id": recipe_id if decision.route == "retrieval" else None,
            "target_servings": decision.target_servings,
            "requested_recipe": decision.recipe_name,
            "conversion": decision.conversion.model_dump() if decision.conversion else None,
            "conversation_intent": decision.conversation_intent,
            "pending_request": state.get("pending_request") if decision.route == "conversation" else None,
        }

    async def answer_retrieval(state: RecipeState) -> RecipeState:
        question = state.get("request_question", state["question"])
        hits = state["retrieved_chunks"]
        if not state.get("proposed_recipe") and re.search(r"\bramen\b", question, re.I):
            if offline_enabled() or getenv("FLAVOR_EXTERNAL_RECIPES") == "1":
                return {"route": "retrieval", **await answer_external(state)}
            return {"answer": "There is no confirmed local ramen recipe, and external recipe lookup is disabled.",
                    "unresolved_recipe": True, "generation_outcome": "insufficient evidence"}
        if state["route"] != "retrieval":
            return {}
        if state.get("direct_answer") or (answerer is None and not SUBSTITUTION.search(question)):
            if state.get("retrieval_recipe_id") and not state.get("proposed_recipe"):
                return {"answer": "I couldn't confirm a saved recipe for that request. Try naming a saved dish.",
                        "generation_outcome": "insufficient evidence"}
            return remember_answer(state)

        recipe_id = state.get("retrieval_recipe_id")
        passages = [hit for hit in hits if hit["recipe_id"] == recipe_id]
        fallback = {"answer": "The retrieved recipe passages don't answer that question.",
                    "generation_outcome": "insufficient evidence"}
        if recipe_id and state.get("proposed_recipe") and SUBSTITUTION.search(question):
            fallback["generation_outcome"] = "saved substitution fallback"
            fallback["answer"] = recipe_sections(get_recipe(recipe_id))["substitutions"] + (
                "\n\nThese are the saved options. Check product labels for dietary and allergen requirements.")
        if answerer is None:
            return fallback
        if not passages:
            return fallback

        start = perf_counter()
        try:
            result = await answerer(question, passages)
        except (APIError, HTTPError, OutputParserException, ValueError, TimeoutError) as exc:
            return {**(fallback if SUBSTITUTION.search(question) else {
                        "answer": "I found recipe passages, but couldn't generate an answer right now. Try asking again.",
                        "generation_outcome": "model failure"}),
                    "model_error": {"stage": "answerer", "type": type(exc).__name__, "status": getattr(exc, "status_code", None)},
                    "component_ms": {**state["component_ms"], "generation": round((perf_counter() - start) * 1000, 1)},
                    "generation_chunks": passages}

        evidence = {"generation_chunks": passages,
                    "component_ms": {**state["component_ms"], "generation": round((perf_counter() - start) * 1000, 1)}}
        if (
            not result.answer
            or not result.answer.strip()
            or not result.source_ids
            or any(number < 1 or number > len(passages) for number in result.source_ids)
        ):
            return {**fallback, **evidence}

        sections = list(dict.fromkeys(passages[number - 1]["section"] for number in result.source_ids))
        title = passages[0]["title"]
        answer = result.answer.strip()
        source = f"Recipe passages from {title}\n" + "\n".join(f"- {section}" for section in sections)
        if SUBSTITUTION.search(question) and CONSTRAINT.search(question):
            answer += "\n\nCheck the replacement’s ingredients and label against your dietary requirements."
        return {"answer": answer, "last_answer": answer, "last_source": source,
                "generation_outcome": "validated and cited", **evidence}

    async def call_recipe_tool(name: str, arguments: dict, component_ms: dict) -> RecipeState:
        trace: RecipeState = {"tool_name": name, "tool_arguments": arguments, "tool_result": None}
        start = perf_counter()
        try:
            timeout = 28 if name == "discover_recipes" else 15 if name == "discover_culinary_evidence" else 8
            async with Client(mcp_url, timeout=timeout) as client:
                response = await client.call_tool(name, arguments)
            trace["tool_result"] = response.structured_content
        except (FastMCPError, RuntimeError, OSError, HTTPError, TimeoutError, ExceptionGroup) as exc:
            trace["tool_error"] = type(exc).__name__
        trace["tool_latency_ms"] = round((perf_counter() - start) * 1000, 1)
        trace["component_ms"] = {**component_ms, "mcp": trace["tool_latency_ms"]}
        return trace

    async def scale_confirmed_external(recipe: ExternalRecipe, target: float, components: dict) -> RecipeState:
        original = recipe.model_dump()
        trace = await call_recipe_tool("scale_external_recipe", {
            "recipe": recipe.model_dump(exclude_defaults=True), "target_servings": target,
        }, components)
        if trace["tool_result"] != scale_external_recipe(recipe, float(target)):
            return {**trace, "proposed_recipe": None}
        return {**trace, "proposed_recipe": {**original, **trace["tool_result"], "external_origin": original}}

    async def external_discovery(state: RecipeState) -> RecipeState:
        unresolved = {"unresolved_recipe": True, "generation_outcome": "external discovery only"}
        if offline_enabled() or getenv("FLAVOR_EXTERNAL_RECIPES") != "1":
            return {**reply("conversation", "I couldn't match a saved recipe. Online recipe discovery is disabled."), **unresolved}
        trace = await call_recipe_tool("discover_recipes", {"dish": state["discovery_query"]},
                                       state["component_ms"])
        result = trace["tool_result"] or {}
        trace["external_retrieval"] = {
            "provider": result.get("provider"), "status": result.get("status", "tool unavailable"),
            "attempts": result.get("attempts", []), "validation": result.get("validation", []),
            "sources": [entry["source"] for entry in result.get("recipes", [])],
            "fallback": result.get("provider") == "themealdb" and bool(result.get("attempts")),
        }
        evidence = {"evidence_check": {"local_identity_confirmed": False, "provider": result.get("provider"),
                                       "status": result.get("status"), "validation": result.get("validation", [])}}
        question = state["request_question"]
        comparison_requested = bool(re.search(r"\bcompare\b|\b(?:two|multiple|independent) (?:\w+ )?sources\b", question, re.I))
        comparison_limit = "\n\nI couldn't verify a comparison of two complete source recipes." if comparison_requested else ""
        constrained = (state["turn_exclusions"] or state["turn_diets"] or state["ingredient_allergies"]
                       or ALLERGY_QUERY.search(question) or re.search(r"\bintoleran\w*\b", question, re.I))
        diet_limit = ("\n\nI couldn't verify a dietary adaptation, including ingredient substitutions and cross-contact."
                      if constrained or ADAPT_RECIPE.search(question) else "")
        if candidate := result.get("recipe"):
            try:
                validated = ExternalRecipe.model_validate(candidate)
            except ValueError:
                evidence["evidence_check"]["status"] = "invalid tool recipe"
            else:
                recipe = validated.model_dump()
                batch = {**recipe, "external_origin": recipe}
                calls, objectives, notes = [trace], [], []
                components = trace["component_ms"]
                target = state["target_servings"]
                if target is not None:
                    if not 0 < target <= 100:
                        answer = f"Choose between 1 and 100 servings. [Published recipe]({recipe['source']})"
                        return {**reply("conversation", answer + diet_limit + comparison_limit), **trace, **evidence, **unresolved}
                    scaled = await scale_confirmed_external(validated, target, components)
                    if not (batch := scaled.pop("proposed_recipe")):
                        answer = f"I found a published recipe but couldn't verify its scaled quantities. [Published recipe]({recipe['source']})"
                        return {**reply("conversation", answer + diet_limit + comparison_limit), **trace, **evidence,
                                **unresolved, "tool_calls": [trace, scaled]}
                    calls.append(scaled)
                    components = {**components, "mcp": round(components["mcp"] + scaled["tool_latency_ms"], 1)}
                    objectives.append({"objective": "scale", "status": "completed", "servings": target})
                    notes.append("The source directions refer to the original batch. Use the scaled ingredient quantities and yield.")
                mass, volume = metric_batch_request(question)
                if mass or volume:
                    batch["ingredients"], unconverted, conversions = metric_ingredients(batch["ingredients"], mass, volume)
                    objectives.extend(conversions)
                    assumptions = list(dict.fromkeys(item["assumption"] for item in conversions if item.get("assumption")))
                    notes.extend(assumptions)
                    if unconverted:
                        notes.append("I kept the publisher's units where a reliable metric conversion was unavailable, including counts and missing ingredient weights.")
                source = recipe["source"]
                if diet_limit:
                    answer = (f"I found a measured [published recipe]({source})."
                              + diet_limit + " The publisher's recipe is for reference only. I couldn't prepare a verified batch for your group.")
                    if target is not None:
                        answer += f" I calculated {target:g} servings of the original recipe only."
                    if mass or volume:
                        answer += " I could convert supported units for the original recipe. Some measures may need to stay in the publisher's units."
                    batch = None
                else:
                    answer = format_external_recipe(recipe, batch)
                    if notes:
                        answer += "\n\n" + " ".join(notes)
                answer += comparison_limit
                return {**reply("retrieval", answer), **trace, **evidence, "component_ms": components,
                        "tool_calls": calls, "objectives": objectives, "last_answer": answer, "last_source": source,
                        "proposed_recipe": batch, "unresolved_recipe": batch is None,
                        "generation_outcome": "external recipe validated"}
        rows = result.get("recipes", [])
        if not diet_limit and state["target_servings"] is None and not state["conversion_objectives"] and re.search(
            r"\bramen\b", state["discovery_query"], re.I
        ):
            registered = await answer_external(state)
            if registered.get("proposed_recipe"):
                return {**reply("retrieval"), **registered, "external_retrieval": trace["external_retrieval"],
                        "tool_calls": [trace, {key: registered.get(key) for key in (
                            "tool_name", "tool_arguments", "tool_result", "tool_error", "tool_latency_ms"
                        )}]}
        if not rows:
            message = "I couldn't verify a complete online recipe for this dish to use for scaling or conversions."
            if trace.get("tool_error"):
                message = "The online recipe lookup was unavailable. I couldn't check a source recipe or calculate new amounts."
            return {**reply("conversation", message + diet_limit + comparison_limit), **trace, **evidence, **unresolved}
        options = [f"- [{row['title']}]({row['source']})" + (f" · {row['area']}" if row.get("area") else "")
                   for row in rows]
        if not diet_limit and len(rows) == 1 and rows[0].get("ingredients"):
            options.append("\nListed ingredients include " + ", ".join(
                item["name"] for item in rows[0]["ingredients"][:6]
            ) + ".")
        return {**reply("retrieval", "\n".join(options) +
                        "\n\nNo complete measured recipe with a verified serving count was available for scaling or conversions."
                        + diet_limit + comparison_limit),
                **trace, **evidence, **unresolved}

    async def answer_culinary_knowledge(state: RecipeState) -> RecipeState:
        question = state["question"]
        passages = culinary_passages(question)
        trace = {}
        if (topic := state.get("discovery_query")) and not offline_enabled() and getenv("FLAVOR_EXTERNAL_RECIPES") == "1":
            trace = await call_recipe_tool("discover_culinary_evidence", {"topic": topic}, state["component_ms"])
            result = trace["tool_result"] or {}
            external_passages = result.get("passages", [])
            trace["external_retrieval"] = {
                "provider": result.get("provider"), "status": result.get("status", "tool unavailable"),
                "attempts": result.get("attempts", []),
                "sources": [passage["source"] for passage in external_passages],
                "fallback": "local references" if passages and not external_passages else
                            "brave" if result.get("provider") == "brave" and result.get("attempts") else None,
            }
            passages.extend(external_passages)
        if not passages:
            status = (trace.get("tool_result") or {}).get("status")
            message = ("Web evidence search needs TAVILY_API_KEY or BRAVE_SEARCH_API_KEY." if status == "credential required" else
                       "I couldn't find appropriate culinary evidence for that question.")
            return {**reply("conversation", message), **trace}
        answer = None
        selected = passages
        if answerer:
            started = perf_counter()
            try:
                result = await answerer(question, passages)
                if result.source_ids and result.answer and all(0 < i <= len(passages) for i in result.source_ids):
                    selected = [passages[i - 1] for i in dict.fromkeys(result.source_ids)]
                    answer = result.answer
            except (APIError, HTTPError, OutputParserException, ValueError, TimeoutError) as exc:
                trace["model_error"] = {"stage": "culinary answerer", "type": type(exc).__name__,
                                        "status": getattr(exc, "status_code", None)}
            trace["component_ms"] = {**trace.get("component_ms", state["component_ms"]),
                                     "generation": round((perf_counter() - started) * 1000, 1)}
        outcome = "validated and cited culinary evidence" if answer else "culinary source summary"
        answer = answer or "\n\n".join(p["text"] for p in selected)
        source = "\n".join(f"- [{p['title']}]({p['source']})" for p in selected)
        if selected and all("/recipes/" in p["source"] for p in selected):
            answer += "\n\nRecipe-specific quantities and timings apply to the cited recipe."
        return {**reply("retrieval", answer + "\n\n" + source), **trace,
                "last_source": source, "generation_outcome": outcome,
                "generation_chunks": passages if answerer else []}

    async def answer_external(state: RecipeState) -> RecipeState:
        status = {"local_identity_confirmed": False, "corrective_attempts": 0}
        fallback = {"unresolved_recipe": True, "generation_outcome": "insufficient evidence"}
        if offline_enabled():
            return {**fallback, "evidence_check": status,
                    "answer": "There is no confirmed local ramen recipe. External recipe lookup is disabled offline."}
        if state["turn_exclusions"] or CONSTRAINT.search(state["question"]):
            return {**fallback, "evidence_check": status,
                    "answer": "I couldn't verify a ramen recipe for those constraints. External ingredient labels are unverified."}
        trace = await call_recipe_tool("fetch_external_recipe", {"recipe_id": "japanese-shoyu-ramen"}, state["component_ms"])
        status["corrective_attempts"] = 1
        try:
            recipe = ExternalRecipe.model_validate(trace["tool_result"]).model_dump()
            if recipe["source"] != SOURCES[recipe["recipe_id"]]:
                raise ValueError("Unregistered source.")
        except ValueError:
            return {**fallback, **trace, "evidence_check": status,
                    "answer": "I couldn't verify a complete external ramen recipe with an attributable source and serving count."}
        batch = {**recipe, "external_origin": recipe}
        answer = format_external_recipe(recipe, batch)
        return {**trace, "answer": answer, "last_answer": answer, "last_source": recipe["source"],
                "generation_outcome": "external recipe validated", "proposed_recipe": batch,
                "evidence_check": {**status, "external_identity_confirmed": True, "servings_and_steps_present": True}}

    async def show_substitution_evidence(state: RecipeState) -> RecipeState:
        recipe_id = state["resolved_recipe_id"]
        graph_lookup = state["action"] == "graph_substitution"
        if graph_lookup and not graph_configured():
            return reply("conversation", "Graph retrieval needs the optional Neo4j service and an ingested corpus.")
        name = "substitution_paths" if graph_lookup else "plan_substitution"
        args = {"recipe_id": recipe_id, "ingredient": state["substitution_ingredient"]}
        if graph_lookup:
            args["avoid"] = [flag.lower() for flag in GRAPH_EXCLUSION.findall(state["question"])]
            args["avoid"] = sorted(set(args["avoid"]) | set(state["allergies"]))
            args["diet"] = sorted({tag.lower().replace(" ", "-") for tag in CONSTRAINT.findall(state["question"])
                                   if tag.lower().replace(" ", "-") != "nut-free"})
            if re.search(r"\bnut[- ]free\b", state["question"], re.I):
                args["avoid"].extend(["nuts", "peanuts"])
        trace = await call_recipe_tool(name, args, state["component_ms"])
        if (result := trace["tool_result"]) is None:
            if graph_lookup and not (args["avoid"] or args["diet"]):
                recipe = get_recipe(recipe_id)
                return {**reply("conversation", "Graph lookup is unavailable. Here are the saved recipe options.\n\n"
                                + recipe_sections(recipe)["substitutions"]), **trace}
            return {**reply("conversation", "The requested substitution evidence is unavailable. Check the service and the saved recipe."), **trace}
        if graph_lookup:
            lines = []
            for path in result["paths"]:
                if path["conflicts"]:
                    lines.append(f"- **{path['target']}** conflicts with the requested allergen exclusion.")
                elif path["remaining_conflicts"]:
                    names = ", ".join(item["name"] for item in path["remaining_conflicts"])
                    lines.append(f"- **{path['target']}** still leaves a mapped allergen in {names}.")
                elif path["known_animal_conflicts"]:
                    names = ", ".join(path["known_animal_conflicts"])
                    lines.append(f"- **{path['target']}** leaves known animal ingredients ({names}) under the requested dietary restriction.")
                else:
                    names = ", ".join(dict.fromkeys(item["name"] for item in path["uncertain_ingredients"]))
                    suffix = f" Check product labels for {names}." if names else ""
                    if unsafe_allergen_recommendation(path["note"], state["turn_exclusions"] or args["avoid"]):
                        lines.append(f"- **{path['target']}** is a documented replacement.{suffix}")
                    else:
                        lines.append(f"- **{path['original']} → {path['target']}**. {path['note']}{suffix}")
            answer = "\n".join(lines) if lines else "The graph has no documented substitution paths for that recipe."
        else:
            lines = [f"- {i['quantity']:g} {result['unit']} {i['name']}" for i in result["replacements"]]
            flags = sorted({a for i in result["replacements"] for a in i["allergens"]})
            answer = "\n".join([*lines, "", result["preparation"]])
            if flags:
                answer += "\n\nMapped replacement allergens · " + ", ".join(flags) + "."
        return {**reply("mcp_tool", answer + "\n\nCheck labels and the rest of the recipe for dietary and allergen requirements."), **trace}

    async def suggest_pantry_recipes(state: RecipeState) -> RecipeState:
        question = state["request_question"]
        filters = state.get("pantry_constraints")
        if filters is None:
            filters = pantry_constraints(question)
        medical = set(state["allergies"])
        ingredient_allergies = set(state["ingredient_allergies"])
        exclusions = medical.copy()
        ingredient_filters = ingredient_allergies.copy()
        for item in filters.get("excluded_ingredients", ()):
            categories, _ = classify_allergy_foods(item)
            if categories:
                exclusions.update(categories)
            else:
                ingredient_filters.add(item)
        pantry = state["pantry_items"] or state.get("saved_pantry")
        if not pantry and state.get("pantry_constraints") is None:
            pantry = ingredients_in_request(parse_allergy_declaration(question)[2])
        context = {"pantry_context": filters, "pantry_options": [], "unresolved_recipe": True}
        if PERSONAL_SAFETY.search(question) and not medical and not ingredient_allergies:
            return {**reply("conversation", "Tell me which allergen to avoid before I suggest recipes."),
                    **context, "pending_request": None, "saved_pantry": pantry or []}
        if not pantry:
            return {**clarify(state, "pantry", "What ingredients do you have? You can list them, separated by commas."), **context}
        if not any(normalize_pantry_item(item) for item in pantry):
            return {**clarify(state, "pantry", PANTRY_ITEMS_REQUIRED), **context}

        context["saved_pantry"] = pantry
        if unknown := sorted(item for item in ingredient_filters if normalize_pantry_item(item) is None):
            return {**reply("conversation", f"I couldn't verify these ingredient exclusions: {', '.join(unknown)}. Which ingredients should I avoid?"),
                    **context, "pending_request": None}
        minutes = filters.get("minutes")
        max_time = minutes - int(filters.get("strict", False)) if minutes is not None else None
        arguments = {"pantry": pantry, "question": question, "max_time": max_time}
        if diet := sorted(set(filters.get("tags", ())) | set(state["saved_diets"])):
            arguments["diet"] = diet
        if cuisine := filters.get("cuisines"):
            arguments["cuisine"] = cuisine
        if exclusions:
            arguments["avoid"] = sorted(exclusions)
        if ingredient_filters:
            arguments["exclude_ingredients"] = sorted(ingredient_filters)
        if scope := state.get("pantry_scope"):
            arguments["candidate_ids"] = scope
        trace = await call_recipe_tool("suggest_pantry_recipes", arguments, state["component_ms"])
        result = trace["tool_result"]
        if not isinstance(result, dict) or not isinstance(result.get("recipes"), list):
            trace["tool_error"] = trace.get("tool_error") or "InvalidToolResult"
            trace["tool_result"] = None
            return {**reply("conversation", "The pantry tool couldn't search right now. Try asking again."),
                    **trace, **context}

        rows = result["recipes"]
        answer = format_pantry_matches(rows, minutes, strict=filters.get("strict", False))
        if medical or exclusions:
            answer += "\n\nChecked against recorded ingredient flags. Check actual labels and cross-contact."
        if ingredient_allergies:
            answer += ("\n\nNamed foods were screened against saved ingredient lists. "
                       "Check packaged product ingredients and cross-contact before serving.")
        if rows:
            answer += "\n\nName a recipe or say which one you want to make."
        return {**reply("mcp_tool", answer), **trace, **context,
                "pantry_options": [row["recipe_id"] for row in rows]}

    def discover_recipes(state: RecipeState) -> RecipeState:
        filters = state["catalog_filters"] or {}
        excluded = set(filters.get("excluded_ingredients", []))
        ingredients = sorted((excluded - {"dairy"}) | set(state["ingredient_allergies"]))
        names = ", ".join(ingredients)
        unknown = [name for name in ingredients if normalize_ingredient(name) is None]
        if unknown:
            return reply("conversation", f"I couldn't match {', '.join(unknown)} in the ingredient list. What should I exclude?")
        allergies = sorted(set(state["allergies"]) | ({"milk"} if "dairy" in excluded else set()))
        tags = sorted(set(filters.get("tags", [])) | set(state.get("saved_diets", [])))
        matches = filter_catalog_recipes({**filters, "tags": tags, "excluded_ingredients": ingredients}, load_recipes())
        dietary_flags = set(state["turn_exclusions"]) - set(allergies)
        if dietary_flags:
            matches = [recipe for recipe in matches if matches_constraints(recipe, None, set(), set(), dietary_flags)]
        selectable = matches
        guardrail = state["guardrail"]
        if not matches:
            answer = "I couldn't find a saved recipe that meets those filters."
        elif allergies:
            options, needs_check = screen_recipes_for_allergens(matches, allergies)
            selectable = options
            lines = [f"**{len(options)} saved recipes with no recorded conflict**", ""]
            lines.extend(recipe_listing_line(recipe) for recipe in options)
            if needs_check:
                lines.extend(["", f"**{len(needs_check)} recipes need a label check**", ""])
                lines.extend(
                    f"{recipe_listing_line(recipe)} · Check labels for {', '.join(ingredients)}."
                    for recipe, ingredients in needs_check
                )
            lines.extend(["", "Check the labels on the products you plan to use and avoid cross-contact."])
            answer = "\n".join(lines)
            guardrail = "catalog allergen screening"
        else:
            options = [recipe_listing_line(recipe) for recipe in matches]
            heading = f"{len(matches)} saved recipes" + (f" without listed {names}" if ingredients else "")
            answer = "\n".join([f"**{heading}**", "", *options, "", "Name one to see the recipe or scale it."])
        if (count := state.get("target_servings")) and selectable:
            selectable = selectable[:9]
            numbered = [f"{i}. {recipe_listing_line(recipe)[2:]}" for i, recipe in enumerate(selectable, 1)]
            answer = "\n".join([*numbered, "", f"Choose a recipe to scale to {count:g} servings."])
            if allergies:
                answer += "\n\nCheck labels and cross-contact before using a recipe for an allergy."
        if ingredients:
            answer += "\n\nThis filter checks the saved ingredient lists. Check labels on packaged ingredients."
        if state["ingredient_allergies"]:
            answer += (" I can't verify suitability for an allergy. "
                       "If you mean a specific ingredient or product, tell me which one to check.")
        outcome = {"route": "retrieval", "guardrail": guardrail, "unresolved_recipe": True}
        if count and selectable:
            deferred = clarify({**state, "action": "mcp_tool"}, "recipe", answer,
                               choices=[recipe["id"] for recipe in selectable])
            return {**deferred, **outcome, "objectives": [{"objective": "discover", "status": "completed"},
                                                         {"objective": "scale", "status": "waiting for recipe confirmation"}]}
        return {**reply("retrieval", answer), **outcome}

    async def scale_selected_recipe(state: RecipeState) -> RecipeState:
        update = reply("mcp_tool")
        recipe_id, clarification = resolve_recipe_reference(state)
        if recipe_id is None:
            return ask_for_recipe(state, clarification or "Which recipe would you like to scale?")

        count = state["target_servings"]
        if count is None or not isfinite(count) or count <= 0:
            return clarify(state, "servings", "How many servings should I scale it to?", recipe_id=recipe_id)

        target = int(count) if float(count).is_integer() else count
        scale_objective = {"objective": "scale", "status": "completed", "servings": target}
        if (external := state.get("external_recipe")) and external["recipe_id"] == recipe_id:
            if state["turn_exclusions"] or state.get("ingredient_allergies") or CONSTRAINT.search(state["request_question"]):
                return reply("conversation", "I cannot verify a dietary adaptation for that external recipe. Check the source and product labels.")
            if not 0 < target <= 100:
                return reply("conversation", "Choose between 1 and 100 servings for this external recipe.")
            trace = await scale_confirmed_external(ExternalRecipe.model_validate(external), target, state["component_ms"])
            if not (batch := trace.pop("proposed_recipe")):
                return {**reply("conversation", "The scaling tool did not return a valid result for the confirmed external recipe."), **trace}
            return {**update, **trace, "answer": format_external_recipe(external, batch) +
                    "\n\nQuantities are scaled. Follow the source for cooking times and work in batches if needed.",
                    "external_retrieval": {"provider": external.get("provider", "registered"), "status": "confirmed recipe reused",
                                           "attempts": [], "sources": [external["source"]]},
                    "proposed_recipe": batch, "objectives": [scale_objective]}
        arguments = {"recipe_id": recipe_id, "target_servings": target}
        trace = await call_recipe_tool("scale_recipe", arguments, state["component_ms"])
        recipe = trace["tool_result"]
        if recipe is None:
            return {**reply("conversation", "The scaling tool couldn't complete the request. Try asking again."), **trace}
        try:
            if recipe != local_scale(recipe_id, target):
                raise ValueError("Invalid tool result.")
        except ValueError:
            return {**reply("conversation", "The scaling result did not match the confirmed recipe and requested yield."),
                    **trace, "tool_error": "InvalidToolResult", "tool_result": None}

        question = state["request_question"]
        wants_preparation = PREPARATION.search(question) or FULL_RECIPE.search(question)
        active_adaptation = state.get("selected_recipe_adaptation") if recipe_id == state.get("selected_recipe_id") else None
        variant = state.get("requested_diet_variant") or (
            state.get("selected_diet_variant") if recipe_id == state.get("selected_recipe_id") else None
        )
        if variant:
            recipe = apply_diet_variant(get_recipe(recipe_id), recipe, variant)
            if set(recipe["variant_allergens"]) & set(state["turn_exclusions"]):
                return {**reply("conversation", "The published alternative conflicts with your recorded allergens. "
                                "I did not select or scale that formulation."), **trace, "tool_result": None}
        replacements = list(dict.fromkeys([
            *(state.get("active_replacements", []) if recipe_id == state.get("selected_recipe_id") else []),
            *state.get("replacements", []),
        ]))
        if replacements:
            recipe = apply_replacements(get_recipe(recipe_id), recipe, replacements)
        if recipe_id == MASOOR_DAL_ID and (
            active_adaptation or state.get("adapt_dairy_free") or DAIRY_FREE.search(question) or OMIT_BUTTER.search(question)
        ):
            omit = bool(OMIT_BUTTER.search(question) or active_adaptation == "dairy-free without finishing fat")
            amounts = {item["name"]: item["quantity"] for item in recipe["ingredients"]}
            base_oil = amounts["vegetable oil"]
            finishing_fat = amounts["butter"]
            oil_note = (
                f"Oil calculation for {target:g} servings: {base_oil:g} g for frying. "
                f"For the dairy-free finish, add {finishing_fat:g} g vegetable oil for "
                f"{base_oil + finishing_fat:g} g total, or omit the finishing fat and use {base_oil:g} g total."
            )
            try:
                recipe = adapt_dairy_free_masoor_dal(recipe_id, recipe, omit_finishing_fat=omit)
            except (KeyError, ValueError):
                return {**reply("conversation", "I couldn't apply the saved dairy-free adaptation to that batch."),
                        **trace, "tool_result": None}
            if omit:
                recipe["adaptation"] = "dairy-free without finishing fat"

        if recipe["recipe_id"] != recipe_id or recipe["servings"] != target:
            return {**reply("conversation", "The final batch did not match the requested recipe and serving count."),
                    **trace, "tool_error": "InvalidToolResult", "tool_result": None}

        update.update(trace)
        update["proposed_recipe"] = recipe
        update["answer"] = (
            f"{recipe['title']} scaled to {recipe['servings']:g} servings\n"
            f"{format_ingredients(recipe)}"
        )
        if adapted_steps := recipe.get("steps"):
            steps = "\n".join(f"{index}. {step}" for index, step in enumerate(adapted_steps, 1))
            update["answer"] = f"**{recipe['adaptation'].capitalize()}**\n\n{update['answer']}\n\n**Preparation**\n\n{steps}"
            if recipe_id == MASOOR_DAL_ID:
                update["answer"] += "\n\n" + oil_note
            if variant:
                update["answer"] += (f"\n\n{recipe['basis']} [Adaptation source]({recipe['source']}) "
                                     "Check package labels and cross-contact before serving.")
            elif state["allergies"] or state.get("ingredient_allergies"):
                update["answer"] += "\n\nCheck package labels and cross-contact before serving."
            if replacements and target != get_recipe(recipe_id)["servings"]:
                update["answer"] += "\n\nUse the quantities above and divide the batch by the new yield."
        elif wants_preparation:
            update["answer"] += "\n\n**Preparation**\n\n" + recipe_sections(get_recipe(recipe_id))["steps"]
            update["answer"] += "\n\nUse the scaled ingredient list and yield. Check doneness and adjust for batch size."
        update["objectives"] = [scale_objective]
        if recipe.get("adaptation"):
            update["objectives"].append({"objective": "adapt", "status": "completed"})
        if recipe.get("steps") or wants_preparation:
            update["objectives"].append({"objective": "preparation", "status": "completed"})
        return update

    async def convert_amount(state: RecipeState) -> RecipeState:
        update = reply("mcp_tool")
        if operations := state.get("conversion_objectives"):
            if state["action"] == "convert_units" and all(operation.get("ingredient_name") for operation in operations):
                recipe_id, clarification = resolve_recipe_reference(state)
                if recipe_id is None:
                    return ask_for_recipe(state, clarification or "Which recipe's ingredients should I measure?")
            lines, calls, outcomes = [], [], []
            components = state["component_ms"].copy()
            trace = {}

            def unavailable_quantity(objective, operation, status):
                outcomes.append({**objective, "status": status})
                if unit := operation.get("to_unit"):
                    outcomes.append({"objective": "conversion", "ingredient": objective["ingredient"],
                                     "to_unit": unit, "depends_on": ["ingredient quantity"],
                                     "status": "blocked by ingredient quantity"})

            for operation in operations:
                arguments = operation
                label = ""
                if ingredient_alias := operation.get("ingredient_name"):
                    recipe_id, _ = resolve_recipe_reference(state)
                    proposed = state.get("proposed_recipe")
                    dependency = {"depends_on": ["scale", "adapt"] if proposed and proposed.get("adaptation")
                                  else ["scale"]} if state["action"] != "convert_units" else {}
                    objective = {"objective": "ingredient quantity", "ingredient": ingredient_alias, **dependency}
                    if proposed:
                        ingredients, title = proposed["ingredients"], proposed["title"]
                    elif dependency:
                        lines.append(f"- {ingredient_alias.capitalize()}: the batch adjustment must succeed before I can give the new amount.")
                        unavailable_quantity(objective, operation, "blocked by scale")
                        continue
                    elif recipe_id and recipe_id == state.get("selected_recipe_id"):
                        ingredients, title = state.get("selected_recipe_ingredients", []), state.get("selected_recipe_title")
                    else:
                        recipe = get_recipe(recipe_id) if recipe_id and not recipe_id.startswith("tavily-") and recipe_id not in SOURCES else {}
                        ingredients, title = recipe.get("ingredients", []), recipe.get("title")
                    matched = measurement_ingredients(ingredients, ingredient_alias, title)
                    if len(matched) != 1:
                        lines.append(f"- {ingredient_alias.capitalize()}: name one ingredient listed in a confirmed recipe.")
                        unavailable_quantity(objective, operation, "needs clarification")
                        continue
                    item = matched[0]
                    label = f"{item['name'].capitalize()}: "
                    objective["ingredient"] = item["name"]
                    if (ingredient_allergen_conflicts([item["name"]], state["turn_exclusions"])
                            or listed_exclusion_conflicts([item], set(state["ingredient_allergies"]))):
                        lines.append(f"- {label}conflicts with a recorded restriction.")
                        unavailable_quantity(objective, operation, "blocked by dietary constraint")
                        continue
                    outcomes.append({**objective, "status": "completed", "amount": item["quantity"], "unit": item["unit"]})
                    if operation.get("ambiguous_unit"):
                        lines.append(f"- {label}{item['quantity']:g} {item['unit']}. Which unit should I use?")
                        outcomes.append({"objective": "conversion", "ingredient": item["name"],
                                         "depends_on": ["ingredient quantity"], "status": "needs clarification"})
                        continue
                    target = operation.get("to_unit")
                    if target is None:
                        lines.append(f"- {label}{item['quantity']:g} {item['unit']}.")
                        continue
                    objective = {"objective": "conversion", "ingredient": item["name"], "depends_on": ["ingredient quantity"]}
                    if target not in UNITS or item["unit"] not in UNITS:
                        lines.append(f"- {label}{item['quantity']:g} {item['unit']}. I can't convert it to {target}.")
                        outcomes.append({**objective, "status": "unsupported"})
                        continue
                    arguments = {"amount": item["quantity"], "from_unit": item["unit"], "to_unit": target}
                    if UNITS[item["unit"]][0] != UNITS[target][0]:
                        arguments["ingredient"] = item["name"]
                else:
                    objective = {"objective": "conversion"}
                try:
                    expected = local_conversion(**arguments)
                except ValueError as exc:
                    lines.append(f"- {label}{arguments['amount']:g} {arguments['from_unit']} to {arguments['to_unit']}: {exc}")
                    outcomes.append({**objective, "arguments": arguments, "status": "unsupported"})
                    continue
                trace = await call_recipe_tool("convert_units", arguments, {})
                duration = trace["component_ms"]["mcp"]
                components["mcp"] = round(components.get("mcp", 0) + duration, 1)
                result = trace["tool_result"]
                fallback = result != expected
                if fallback:
                    trace.setdefault("tool_error", "InvalidToolResult")
                calls.append({**trace, "fallback": "local deterministic arithmetic" if fallback else None})
                outcomes.append({**objective, "arguments": arguments,
                                 "status": "local fallback" if fallback else "completed"})
                prefix = "about " if expected.get("approximate") else ""
                label = label or f"{expected['amount']:g} {expected['from_unit']} = "
                line = f"- {label}{prefix}{expected['converted_amount']:g} {expected['to_unit']}."
                if assumption := expected.get("assumption"):
                    line += f" {assumption}"
                if source := expected.get("source"):
                    line += f" [Ingredient Weight Chart]({source})"
                if fallback:
                    line += " Calculated locally after the MCP tool failed."
                lines.append(line)
            return {**update, **trace, "component_ms": components, "answer": "\n".join(lines),
                    "tool_calls": calls, "objectives": outcomes}
        request = dict.fromkeys(("ingredient_name", "amount", "from_unit", "to_unit"))
        request.update(state.get("conversion") or {})
        amount, source, target = request["amount"], request["from_unit"], request["to_unit"]
        ingredient_name = request["ingredient_name"]
        recipe = None
        recipe_id = None
        if ingredient_name:
            recipe_id, clarification = resolve_recipe_reference(state)
            if recipe_id is None:
                return ask_for_recipe(state, clarification or "Which recipe's ingredients are you converting?")

            if recipe_id == state.get("selected_recipe_id"):
                ingredients = state.get("selected_recipe_ingredients", [])
            else:
                recipe = get_recipe(recipe_id)
                ingredients = recipe["ingredients"]
            name = ingredient_name.strip().lower().removeprefix("of ").removeprefix("the ")
            canonical_name = normalize_ingredient(name)
            matches = [item for item in ingredients if ingredient_form(item["name"], item["unit"]) == canonical_name]
            if not matches and recipe_id == (state.get("external_recipe") or {}).get("recipe_id"):
                key = recipe_name_key(name)
                if key:
                    matches = [item for item in ingredients if f" {key} " in f" {recipe_name_key(item['name'])} "]
            if not matches:
                message = f"I couldn't find {ingredient_name} in that recipe. Which ingredient should I convert?"
                return clarify(state, "ingredient", message, recipe_id=recipe_id)
            if len(matches) > 1:
                return clarify(state, "ingredient", "That ingredient is listed more than once. Give the amount and its unit.", recipe_id=recipe_id)
            ingredient = matches[0]
            ingredient_name = ingredient["name"]
            amount, source = ingredient["quantity"], ingredient["unit"]

        if amount is None or not isfinite(amount) or amount < 0:
            return clarify(state, "ingredient", "Which ingredient or non-negative amount should I convert?", recipe_id=recipe_id)
        if source is None:
            return clarify(state, "from_unit", "What unit is the amount in? I can use g, kg, ml, or l.")
        if target is None:
            return clarify(state, "to_unit", "Which unit should I convert to? I can use g, kg, ml, or l.", recipe_id=recipe_id)
        if source not in UNITS or target not in UNITS:
            return reply("conversation", "I can convert grams and kilograms, or millilitres and litres.")
        if UNITS[source][0] != UNITS[target][0]:
            units = "g or kg" if UNITS[source][0] == "mass" else "ml or l"
            message = f"I can't convert {source} to {target}. Choose {units} for this amount."
            return clarify(state, "to_unit", message, recipe_id=recipe_id)

        arguments = {"amount": amount, "from_unit": source, "to_unit": target}
        trace = await call_recipe_tool("convert_units", arguments, state["component_ms"])
        result = trace["tool_result"]
        expected = local_conversion(**arguments)
        if result != expected:
            trace.setdefault("tool_error", "InvalidToolResult")
            trace["tool_result"] = None
            answer = (f"The conversion tool is unavailable. Calculated locally: "
                      f"{amount:g} {source} = {expected['converted_amount']:g} {target}.")
            return {**reply("conversation", answer), **trace,
                    "tool_calls": [{**trace, "fallback": "local deterministic arithmetic"}]}

        converted = f"{result['converted_amount']:g} {result['to_unit']}"
        if recipe is not None:
            update["proposed_recipe"] = saved_batch(recipe, state)
        if ingredient_name:
            servings = recipe["servings"] if recipe is not None else state["selected_recipe_servings"]
            update["answer"] = f"For {servings:g} servings, you need {converted} of {ingredient_name}."
        else:
            update["answer"] = f"{amount:g} {source} = {converted}."
        update.update(trace)
        return update

    async def complete_secondary_objectives(state: RecipeState) -> RecipeState:
        if not state.get("conversion_objectives") or state["action"] == "convert_units":
            return {}
        external = state["action"] == "external_discovery"
        if external and not state.get("proposed_recipe"):
            return {}
        conversions = await convert_amount(state)
        previous_calls = state.get("tool_calls", [])
        if not previous_calls and state.get("tool_name"):
            previous_calls = [{key: state.get(key) for key in (
                "tool_name", "tool_arguments", "tool_result", "tool_error", "tool_latency_ms"
            )}]
        calls = previous_calls + conversions["tool_calls"]
        components = conversions["component_ms"]
        answer = state["answer"] + "\n\n**Conversions**\n\n" + conversions["answer"]
        objectives = state.get("objectives", [])
        if not external and (batch := state.get("proposed_recipe")) and any(
            operation.get("ingredient_name") for operation in state["conversion_objectives"]
        ) and not (PREPARATION.search(state["request_question"]) or FULL_RECIPE.search(state["request_question"])
                   or re.search(r"\b(?:ingredient list|all (?:the )?ingredients)\b", state["request_question"], re.I)):
            diet = f" ({batch['adaptation']})" if batch.get("adaptation") else ""
            answer = f"For **{batch['servings']:g} servings of {batch['title']}**{diet}:\n\n" + conversions["answer"]
            if source := batch.get("source"):
                label = "Adaptation source" if diet else "Recipe source"
                answer += f"\n\n{batch.get('basis', '')} [{label}]({source})"
            if diet or state["allergies"] or state.get("ingredient_allergies"):
                answer += "\n\nCheck package labels and cross-contact before serving."
            objectives = [item for item in objectives if item["objective"] != "preparation"]
        return {"answer": answer,
                "component_ms": components, "tool_calls": calls,
                "objectives": objectives + conversions["objectives"]}

    async def finalize_response(state: RecipeState) -> RecipeState:
        """Check the rendered answer on every route, including saved/tool replies."""
        answer = state["answer"]
        start = perf_counter()
        allowed = not unsafe_output(answer)
        guardrail = state.get("guardrail")
        batch = state.get("proposed_recipe")
        exclusions = state["turn_exclusions"]
        ingredient_allergies = set(state.get("ingredient_allergies", []))
        tool_result = state.get("tool_result") or {}
        rendered_ingredients = batch["ingredients"] if batch else tool_result.get("replacements", [])
        direct_conflicts = listed_exclusion_conflicts(rendered_ingredients, ingredient_allergies)
        allowed = allowed and not direct_conflicts
        conflicts = {}
        animal_conflicts = set()
        if batch and set(state.get("turn_diets", ())) & {"vegan", "vegetarian"}:
            animal_conflicts = {item["name"] for item in batch["ingredients"] if item["name"] in ANIMAL_INGREDIENTS}
            allowed = allowed and not animal_conflicts
        if exclusions and guardrail != "stored allergen evidence":
            conflicts = ingredient_allergen_conflicts((item["name"] for item in rendered_ingredients), exclusions)
            allowed = allowed and not conflicts and not unsafe_allergen_recommendation(answer, exclusions)
        if rails and state.get("nemo_input_passed"):
            try:
                rail_allowed = await rails.allow_output(state["question"], answer)
            except Exception:
                rail_allowed = False
            allowed = allowed and rail_allowed
            guardrail = "NeMo input and output passed" if allowed else "NeMo output blocked or unavailable"
        elif not allowed:
            guardrail = "deterministic output blocked"
        trace = {"guardrail": guardrail, "proposed_recipe": None,
                 "component_ms": {**state["component_ms"], "output guardrail": round((perf_counter() - start) * 1000, 1)}}
        if allowed:
            if state.get("generation_outcome") in {"insufficient evidence", "model failure"}:
                return {**trace, "unresolved_recipe": True}
            if batch:
                return {
                    **trace,
                    "selected_recipe_id": batch["recipe_id"],
                    "selected_recipe_title": batch["title"],
                    "selected_recipe_servings": batch["servings"],
                    "selected_recipe_ingredients": batch["ingredients"],
                    "selected_recipe_steps": batch.get("steps"),
                    "selected_recipe_adaptation": batch.get("adaptation"),
                    "active_replacements": batch.get("replacements", []),
                    "external_recipe": batch.get("external_origin"),
                    "selected_recipe_source": batch.get("source"),
                    "selected_diet_variant": batch.get("diet_variant"),
                    "unresolved_recipe": False,
                }
            return trace
        message = (allergen_conflict_message(conflicts) if conflicts else
                   "The recipe still contains " + ", ".join(sorted(animal_conflicts)) + " under the requested diet." if animal_conflicts else
                   "The safety check could not clear this answer. Try a saved recipe or ask for ingredient-label information.")
        if direct_conflicts:
            message = (f"This recipe or substitution lists {', '.join(sorted(direct_conflicts))}, which you asked to avoid. "
                       "I can filter the saved recipe catalog for other options.")
        return {**trace, "answer": message, "last_answer": message, "last_source": None,
                "generation_outcome": "guardrail blocked", "tool_result": None,
                "tool_calls": [{**call, "tool_result": None} for call in state.get("tool_calls", [])],
                "objectives": [{**item, "status": "blocked by final safety check"} for item in state.get("objectives", [])],
                "unresolved_recipe": state.get("unresolved_recipe", False) or bool(batch)}

    graph = StateGraph(RecipeState)
    graph.add_node("plan_request", plan_request)
    graph.add_node("retrieve_recipe", partial(retrieve_recipe, strategy=strategy, rerank=rerank))
    graph.add_node("answer_retrieval", answer_retrieval)
    graph.add_node("show_recipe_steps", show_recipe_steps)
    graph.add_node("scale_selected_recipe", scale_selected_recipe)
    graph.add_node("suggest_pantry_recipes", suggest_pantry_recipes)
    graph.add_node("discover_recipes", discover_recipes)
    graph.add_node("external_discovery", external_discovery)
    graph.add_node("culinary_knowledge", answer_culinary_knowledge)
    graph.add_node("show_substitution_evidence", show_substitution_evidence)
    graph.add_node("convert_amount", convert_amount)
    graph.add_node("reply_to_conversation", reply_to_conversation)
    graph.add_node("remember_answer", remember_answer)
    graph.add_node("complete_secondary_objectives", complete_secondary_objectives)
    graph.add_node("finalize_response", finalize_response)
    graph.add_edge(START, "plan_request")
    graph.add_conditional_edges(
        "plan_request",
        lambda state: state["action"],
        {
            "retrieval": "retrieve_recipe",
            "recipe_steps": "show_recipe_steps",
            "mcp_tool": "scale_selected_recipe",
            "convert_units": "convert_amount",
            "pantry": "suggest_pantry_recipes",
            "discover_recipes": "discover_recipes",
            "external_discovery": "external_discovery",
            "culinary_knowledge": "culinary_knowledge",
            "plan_substitution": "show_substitution_evidence",
            "graph_substitution": "show_substitution_evidence",
            "conversation": "reply_to_conversation",
        },
    )
    graph.add_edge("retrieve_recipe", "answer_retrieval")
    graph.add_edge("answer_retrieval", "complete_secondary_objectives")
    graph.add_edge("show_recipe_steps", "complete_secondary_objectives")
    graph.add_edge("scale_selected_recipe", "complete_secondary_objectives")
    graph.add_edge("convert_amount", "remember_answer")
    graph.add_edge("suggest_pantry_recipes", "remember_answer")
    graph.add_edge("discover_recipes", "remember_answer")
    graph.add_edge("external_discovery", "complete_secondary_objectives")
    graph.add_edge("culinary_knowledge", "finalize_response")
    graph.add_edge("show_substitution_evidence", "finalize_response")
    graph.add_edge("reply_to_conversation", "finalize_response")
    graph.add_edge("remember_answer", "finalize_response")
    graph.add_edge("complete_secondary_objectives", "remember_answer")
    graph.add_edge("finalize_response", END)
    return graph.compile(checkpointer=InMemorySaver())
