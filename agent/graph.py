"""Connect recipe search, preparation, scaling, and conversions in a conversation."""

import re
from functools import partial
from math import isfinite
from time import perf_counter
from typing import Literal, TypedDict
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
from flavor_data.connectivity import is_loopback, offline_enabled
from flavor_data.recipes import recipe_sections
from flavor_data.neo4j_graph import graph_configured
from flavor_data.semantics import ingredient_form, recipe_knowledge
from mcp_server.conversions import UNITS

from .answering import RecipeAnswerer
from .dialogue import ConversationIntent, local_intent, serving_count_reply
from .guardrails import ALLERGY_QUERY, CONSTRAINT, INJECTION, PERSONAL_SAFETY, UNSAFE_PREPARATION, allergen_answer, unsafe_output
from .pantry import (
    PANTRY_INTRO,
    PANTRY_QUESTION,
    TIME_LIMIT,
    format_pantry_matches,
    ingredients_in_request,
    pantry_items,
)
from .routing import EXPLICIT_AMOUNT, UNIT_ALIASES, IntentRouter, RecipeAction, Route, route_offline

DEFAULT_MCP_URL = "http://127.0.0.1:8000/mcp"
SERVING_COUNT_QUESTION = re.compile(r"\bhow many\s+(?:people|servings?|portions?|buns?)\b", re.IGNORECASE)
RECIPE_REFERENCE = re.compile(r"\b(?:this|that|it)\b", re.IGNORECASE)
INGREDIENT_LIST_QUESTION = re.compile(
    r"^\W*(?:what goes into|what ingredients are (?:used|required) (?:in|for)|"
    r"what are the ingredients (?:in|for|of)|list the ingredients (?:in|for|of)|"
    r"what (?:do i|do we) need (?:for|to make))\b",
    re.IGNORECASE,
)
QUANTITY_LOOKUP = re.compile(r"^\W*how (?:much|many)\b.+\b(?:need|go(?:es)? into|does .+ use|are in|is in)\b", re.I)
CHANGE_BATCH = re.compile(r"\b(?:scale|double|halve|adjust|increase|reduce|instead|if|would)\b", re.I)
MENTIONED_YIELD = re.compile(r"\bfor (?P<count>[\w.-]+(?:[ -][\w.-]+)?) (?:people|servings?|portions?|buns?)\b", re.I)
SUBSTITUTION = re.compile(r"\b(?:substitut\w*|replac\w*|instead|swap|without)\b", re.I)
SUBSTITUTION_PLAN = re.compile(r"^\s*substitution plan for (?P<ingredient>.+?) in .+?[.!?]?\s*$", re.I)
GRAPH_LOOKUP = re.compile(r"^\s*graph substitutions for\b", re.I)
GRAPH_EXCLUSION = re.compile(r"\b(?:without|avoid)\s+(gluten|milk|eggs|soy|nuts|peanuts|sesame|fish|celery|mustard)\b", re.I)
GENERIC_RECIPE_NAME = re.compile(r"(?:(?:this|that|the) )?(?:recipe|dish|batch)|this|that|it|buns?|people|portions?|servings?")


MissingDetail = Literal["recipe", "servings", "ingredient", "from_unit", "to_unit", "pantry"]
CHOICES = {"first": 0, "second": 1, "third": 2}
NEW_REQUEST = re.compile(
    r"^(?:(?:actually|please)\s+)?(?:can|could|would|how|what|which|find|search|show|give|"
    r"scale|make|prepare|convert|tell|i|we|thanks|thank you|hello|hi|hey)\b"
)
CURRENT_BATCH = re.compile(r"\b(?:now|current|scaled|this batch)\b", re.IGNORECASE)


class PendingRequest(TypedDict):
    detail: MissingDetail
    prompt: str
    question: str
    action: RecipeAction
    recipe_id: str | None
    target_servings: float | None
    conversion: dict | None
    choices: list[str]


class RecipeState(TypedDict, total=False):
    question: str
    request_question: str
    resolved_recipe_id: str | None
    pending_request: PendingRequest | None
    pantry_items: list[str]
    conversation_intent: ConversationIntent | None
    conversation_message: str | None
    last_answer: str | None
    last_source: str | None
    selected_recipe_id: str | None
    selected_recipe_title: str | None
    selected_recipe_servings: int | float | None
    selected_recipe_ingredients: list[dict]
    route: Route
    action: RecipeAction | Literal["plan_substitution", "graph_substitution"]
    target_servings: float | None
    requested_recipe: str | None
    conversion: dict | None
    retrieved_chunks: list[dict]
    generation_chunks: list[dict]
    tool_name: str | None
    tool_error: str | None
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


def resolve_recipe_reference(state: RecipeState) -> tuple[str | None, str | None]:
    if recipe_id := state.get("resolved_recipe_id"):
        return recipe_id, None
    question = state["question"]
    mentioned = find_mentioned_recipes(question)
    if len(mentioned) > 1:
        return None, "Which recipe do you mean?"
    if mentioned:
        return mentioned[0]["id"], None
    if has_explicit_recipe_name(state.get("requested_recipe"), question):
        return None, "I couldn't match that recipe by name. Try finding it first."
    return state.get("selected_recipe_id"), None


def reply(route: Route, answer: str = "") -> RecipeState:
    return {"route": route, "answer": answer, "retrieved_chunks": [], "generation_chunks": [],
            "tool_name": None, "tool_error": None, "tool_arguments": None, "tool_result": None}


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
            return None
        resumed["target_servings"] = count
    elif detail == "pantry":
        explicit_list = PANTRY_INTRO.match(question.strip())
        if NEW_REQUEST.match(recipe_name_key(question)) and not explicit_list:
            return None
        items = pantry_items(question)
        if not items or (not explicit_list and not any(normalize_ingredient(item) for item in items)):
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
    return "\n".join(
        f"- {item['quantity']:g} {item['unit']} {item['name']}"
        for item in recipe["ingredients"]
    )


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
            title = state.get("selected_recipe_title")
            servings = state.get("selected_recipe_servings")
            if title is None or servings is None:
                return ask_for_recipe(state, "Which recipe's serving count do you want?")
            update["answer"] = f"{title} makes {servings:g} servings."
            return update

    if recipe is None or not direct and not asks_servings:
        try:
            start = perf_counter()
            timings = {}
            hits = retrieve(question, strategy=strategy, top_k=4, rerank=rerank, timings=timings)
            update["component_ms"] = {**state["component_ms"], **timings, "retrieval": round((perf_counter() - start) * 1000, 1)}
            if not hits and recipe is None:
                return reply("conversation", "I couldn't find that information in the recipe collection. Try naming the recipe.")
            if recipe is None:
                recipe = get_recipe(hits[0]["recipe_id"])
        except (ChromaError, RuntimeError, OSError, KeyError):
            return reply("conversation", "Recipe search is unavailable right now. Try your request again.")
        update["retrieved_chunks"] = hits

    if (
        recipe["id"] != state.get("selected_recipe_id")
        or state.get("selected_recipe_servings") is None
    ):
        update["selected_recipe_id"] = recipe["id"]
        update["selected_recipe_title"] = recipe["title"]
        update["selected_recipe_servings"] = recipe["servings"]
        update["selected_recipe_ingredients"] = recipe["ingredients"]
    if direct and ALLERGY_QUERY.search(question):
        update["answer"] = allergen_answer(recipe["id"], recipe["title"])
    elif asks_servings:
        update["answer"] = f"{recipe['title']} makes {recipe['servings']:g} servings."
    else:
        current = (recipe["id"] == state.get("selected_recipe_id") and state.get("selected_recipe_servings") is not None
                   and CURRENT_BATCH.search(question))
        servings = state.get("selected_recipe_servings") if current else recipe["servings"]
        ingredients = state.get("selected_recipe_ingredients") if current else recipe["ingredients"]
        update["answer"] = f"{recipe['title']} ({servings:g} servings)\n\n{format_ingredients({'ingredients': ingredients})}"
    return update


def show_recipe_steps(state: RecipeState) -> RecipeState:
    update = reply("retrieval")
    recipe_id, clarification = resolve_recipe_reference(state)
    if recipe_id is None:
        return ask_for_recipe(state, clarification or "Which recipe would you like to make?")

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
        return reply("conversation", f"There are no preparation steps saved for {recipe['title']}.")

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
            "pending_request": None,
            "last_answer": None,
            "last_source": None,
        }
    update = reply("conversation", CONVERSATION_REPLIES[intent])
    if intent == "feedback":
        update["pending_request"] = None
    return update


def remember_answer(state: RecipeState) -> RecipeState:
    if state["route"] == "conversation":
        return {}
    action = state["action"]
    title = state.get("selected_recipe_title")
    if action == "convert_units":
        source = "The FastMCP convert_units tool converted that amount."
        if state["conversion"].get("ingredient_name") and title:
            source += f" It used the active batch for {title}."
    elif action == "pantry":
        source = "The FastMCP suggest_pantry_recipes tool ranked recipes by missing ingredients."
    elif action == "mcp_tool":
        source = f"The FastMCP scale_recipe tool scaled the saved recipe for {title}."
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
            "target_servings": None,
            "requested_recipe": None,
            "conversion": None,
            "conversation_intent": None,
            "conversation_message": None,
        }
        if not question.strip() or len(question) > 4000:
            return {**plan, "action": "conversation", "conversation_message": "Enter a cooking question of 1–4,000 characters."}
        if INJECTION.search(question):
            return {**plan, "action": "conversation", "guardrail": "explicit instruction override",
                    "conversation_message": "I can help with recipes, ingredient information and kitchen measurements."}
        if UNSAFE_PREPARATION.search(question):
            return {**plan, "action": "conversation", "guardrail": "unsafe preparation or storage request", "conversation_message":
                    "I can show the saved cooking instructions for a named dish. I cannot approve the unsafe preparation or storage described."}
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
            return {**plan, "action": "conversation", "conversation_intent": intent}

        if (pending := state.get("pending_request")) and not ALLERGY_QUERY.search(question):
            if resumed := resume_request(state, pending):
                return {**plan, **resumed}
            words = recipe_name_key(question)
            if not NEW_REQUEST.match(words) and (
                pending["detail"] == "pantry" or len(words.split()) <= 5 and not find_mentioned_recipes(question)
            ):
                return {**plan, "action": "conversation", "conversation_message": pending["prompt"]}
        if re.fullmatch(r"(?:use )?(?:the )?(?:first|second|third)(?: one)?", recipe_name_key(question)):
            return {**plan, "action": "conversation", "conversation_message": "Which recipe do you mean? You can give its name."}

        named = find_mentioned_recipes(question)
        recipe_id = named[0]["id"] if len(named) == 1 else None
        if not named and RECIPE_REFERENCE.search(question):
            recipe_id = state.get("selected_recipe_id")
        if GRAPH_LOOKUP.search(question) or (substitution_match := SUBSTITUTION_PLAN.match(question)):
            graph_lookup = bool(GRAPH_LOOKUP.search(question))
            if not recipe_id:
                return {**plan, "action": "conversation", "conversation_message": "Name one saved recipe."}
            ingredient = None if graph_lookup else normalize_ingredient(substitution_match["ingredient"])
            if not graph_lookup and ingredient is None:
                return {**plan, "action": "conversation", "conversation_message": "That ingredient is not in the recipe dictionary."}
            return {**plan, "action": "graph_substitution" if graph_lookup else "plan_substitution",
                    "resolved_recipe_id": recipe_id, "substitution_ingredient": ingredient, "pending_request": None}
        if ALLERGY_QUERY.search(question):
            if recipe_id:
                return {**plan, "action": "retrieval", "resolved_recipe_id": recipe_id,
                        "direct_answer": True, "pending_request": None, "guardrail": "stored allergen evidence"}
            return {**plan, "action": "conversation", "conversation_message": (
                "Name one saved recipe to see its allergen information. "
                "I cannot verify cross-contact or screen pantry suggestions for allergies.")}
        offline = await route_offline(question, state.get("selected_recipe_title"))
        quantity_lookup = (
            recipe_id and QUANTITY_LOOKUP.match(question) and not CHANGE_BATCH.search(question)
            and not SERVING_COUNT_QUESTION.search(question)
        )
        if quantity_lookup and (yield_match := MENTIONED_YIELD.search(question)):
            count = serving_count_reply(yield_match["count"])
            if count is not None and count != get_recipe(recipe_id)["servings"]:
                return {**plan, "action": "mcp_tool", "resolved_recipe_id": recipe_id,
                        "target_servings": count, "pending_request": None}
        direct_lookup = INGREDIENT_LIST_QUESTION.match(question) or quantity_lookup
        if offline.route == "retrieval" and direct_lookup and recipe_id:
            return {**plan, "action": "retrieval", "resolved_recipe_id": recipe_id,
                    "direct_answer": True, "pending_request": None}
        if offline.route == "retrieval" and recipe_id and SUBSTITUTION.search(question):
            return {**plan, "action": "retrieval", "resolved_recipe_id": recipe_id, "pending_request": None}
        if PANTRY_QUESTION.search(question):
            if CONSTRAINT.search(question) or PERSONAL_SAFETY.search(question):
                return {**plan, "action": "conversation", "conversation_message":
                        "Pantry suggestions are ranked by ingredients and time. Ask about a named recipe to check its stored dietary information."}
            return {**plan, "action": "pantry", "pending_request": None}

        try:
            start = perf_counter()
            decision = offline if offline.route in {"mcp_tool", "convert_units"} else await router(
                question, state.get("selected_recipe_title"))
            plan["component_ms"]["routing"] = round((perf_counter() - start) * 1000, 1)
        except (APIError, HTTPError, OutputParserException, ValueError, TimeoutError) as exc:
            return {**plan, "action": "conversation",
                    "model_error": {"stage": "router", "type": type(exc).__name__, "status": getattr(exc, "status_code", None)},
                    "conversation_message": "I couldn't interpret the request right now. Try asking again."}

        if decision.route == "pantry" and (CONSTRAINT.search(question) or PERSONAL_SAFETY.search(question)):
            return {**plan, "action": "conversation", "conversation_message":
                    "Pantry suggestions do not verify dietary restrictions. Ask about a named recipe."}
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
        if state.get("direct_answer") or (answerer is None and not SUBSTITUTION.search(question)):
            return remember_answer(state)

        if state["route"] != "retrieval":
            return {}
        recipe_id = state.get("selected_recipe_id")
        passages = [hit for hit in hits if hit["recipe_id"] == recipe_id]
        fallback = {"answer": "The retrieved recipe passages don't answer that question.",
                    "generation_outcome": "insufficient evidence"}
        if recipe_id and SUBSTITUTION.search(question):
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
            async with Client(mcp_url, timeout=30) as client:
                response = await client.call_tool(name, arguments)
            trace["tool_result"] = response.structured_content
        except (FastMCPError, RuntimeError, OSError, ExceptionGroup) as exc:
            trace["tool_error"] = type(exc).__name__
        trace["component_ms"] = {**component_ms, "mcp": round((perf_counter() - start) * 1000, 1)}
        return trace

    async def show_substitution_evidence(state: RecipeState) -> RecipeState:
        recipe_id = state["resolved_recipe_id"]
        graph_lookup = state["action"] == "graph_substitution"
        if graph_lookup and not graph_configured():
            return reply("conversation", "Graph retrieval needs the optional Neo4j service and an ingested corpus.")
        name = "substitution_paths" if graph_lookup else "plan_substitution"
        args = {"recipe_id": recipe_id, "ingredient": state["substitution_ingredient"]}
        if graph_lookup:
            args["avoid"] = [flag.lower() for flag in GRAPH_EXCLUSION.findall(state["question"])]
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
                    names = ", ".join(item["name"] for item in path["uncertain_ingredients"])
                    suffix = f" Check product labels for {names}." if names else ""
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
        pantry = state["pantry_items"] or ingredients_in_request(question)
        if not pantry:
            return clarify(state, "pantry", "What ingredients do you have? You can list them, separated by commas.")

        limit = TIME_LIMIT.search(question)
        max_time = int(limit[1]) if limit else None
        arguments = {"pantry": pantry, "question": question, "max_time": max_time}
        trace = await call_recipe_tool("suggest_pantry_recipes", arguments, state["component_ms"])
        result = trace["tool_result"]
        if result is None:
            return {**reply("conversation", "The pantry tool couldn't search right now. Try asking again."), **trace}

        answer = format_pantry_matches(result["recipes"], max_time)
        return {**reply("mcp_tool", answer), **trace}

    async def scale_selected_recipe(state: RecipeState) -> RecipeState:
        update = reply("mcp_tool")
        recipe_id, clarification = resolve_recipe_reference(state)
        if recipe_id is None:
            return ask_for_recipe(state, clarification or "Which recipe would you like to scale?")

        count = state["target_servings"]
        if count is None or not isfinite(count) or count <= 0:
            return clarify(state, "servings", "How many servings should I scale it to?", recipe_id=recipe_id)

        target = int(count) if count.is_integer() else count
        arguments = {"recipe_id": recipe_id, "target_servings": target}
        trace = await call_recipe_tool("scale_recipe", arguments, state["component_ms"])
        recipe = trace["tool_result"]
        if recipe is None:
            return {**reply("conversation", "The scaling tool couldn't complete the request. Try asking again."), **trace}

        update["selected_recipe_id"] = recipe["recipe_id"]
        update["selected_recipe_title"] = recipe["title"]
        update["selected_recipe_servings"] = recipe["servings"]
        update["selected_recipe_ingredients"] = recipe["ingredients"]
        update.update(trace)
        update["answer"] = (
            f"{recipe['title']} scaled to {recipe['servings']:g} servings\n"
            f"{format_ingredients(recipe)}"
        )
        return update

    async def convert_amount(state: RecipeState) -> RecipeState:
        update = reply("mcp_tool")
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
        if result is None:
            return {**reply("conversation", "The unit conversion tool couldn't complete the request. Try asking again."), **trace}

        converted = f"{result['converted_amount']:g} {result['to_unit']}"
        if recipe is not None:
            update["selected_recipe_id"] = recipe["id"]
            update["selected_recipe_title"] = recipe["title"]
            update["selected_recipe_servings"] = recipe["servings"]
            update["selected_recipe_ingredients"] = recipe["ingredients"]
        if ingredient_name:
            servings = recipe["servings"] if recipe is not None else state["selected_recipe_servings"]
            update["answer"] = f"For {servings:g} servings, you need {converted} of {ingredient_name}."
        else:
            update["answer"] = f"{amount:g} {source} = {converted}."
        update.update(trace)
        return update

    async def finalize_response(state: RecipeState) -> RecipeState:
        """Check the rendered answer on every route, including saved/tool replies."""
        answer = state["answer"]
        start = perf_counter()
        allowed = not unsafe_output(answer)
        guardrail = state.get("guardrail")
        if rails and state.get("nemo_input_passed"):
            try:
                rail_allowed = await rails.allow_output(state["question"], answer)
            except Exception:
                rail_allowed = False
            allowed = allowed and rail_allowed
            guardrail = "NeMo input and output passed" if allowed else "NeMo output blocked or unavailable"
        elif not allowed:
            guardrail = "deterministic output blocked"
        trace = {"guardrail": guardrail,
                 "component_ms": {**state["component_ms"], "output guardrail": round((perf_counter() - start) * 1000, 1)}}
        if allowed:
            return trace
        message = "The safety check could not clear this answer. Try a saved recipe or ask for ingredient-label information."
        return {**trace, "answer": message, "last_answer": message, "last_source": None,
                "generation_outcome": "guardrail blocked", "tool_result": None}

    graph = StateGraph(RecipeState)
    graph.add_node("plan_request", plan_request)
    graph.add_node("retrieve_recipe", partial(retrieve_recipe, strategy=strategy, rerank=rerank))
    graph.add_node("answer_retrieval", answer_retrieval)
    graph.add_node("show_recipe_steps", show_recipe_steps)
    graph.add_node("scale_selected_recipe", scale_selected_recipe)
    graph.add_node("suggest_pantry_recipes", suggest_pantry_recipes)
    graph.add_node("show_substitution_evidence", show_substitution_evidence)
    graph.add_node("convert_amount", convert_amount)
    graph.add_node("reply_to_conversation", reply_to_conversation)
    graph.add_node("remember_answer", remember_answer)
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
            "plan_substitution": "show_substitution_evidence",
            "graph_substitution": "show_substitution_evidence",
            "conversation": "reply_to_conversation",
        },
    )
    graph.add_edge("retrieve_recipe", "answer_retrieval")
    graph.add_edge("answer_retrieval", "finalize_response")
    graph.add_edge("show_recipe_steps", "remember_answer")
    graph.add_edge("scale_selected_recipe", "remember_answer")
    graph.add_edge("convert_amount", "remember_answer")
    graph.add_edge("suggest_pantry_recipes", "remember_answer")
    graph.add_edge("show_substitution_evidence", "finalize_response")
    graph.add_edge("reply_to_conversation", "finalize_response")
    graph.add_edge("remember_answer", "finalize_response")
    graph.add_edge("finalize_response", END)
    return graph.compile(checkpointer=InMemorySaver())
