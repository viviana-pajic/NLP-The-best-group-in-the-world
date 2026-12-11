"""Choose the next recipe action with either the local rule or Groq."""

import json
import re
from collections.abc import Awaitable, Callable
from os import getenv
from pathlib import Path
from typing import Literal, cast

from dotenv import dotenv_values
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict, StrictFloat

from .dialogue import ConversationIntent, local_intent, serving_count_reply

GROQ_MODEL = "openai/gpt-oss-20b"
PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
Route = Literal["retrieval", "mcp_tool", "conversation"]
RecipeAction = Literal["retrieval", "recipe_steps", "mcp_tool", "convert_units", "pantry", "conversation"]
MetricUnit = Literal["g", "kg", "ml", "l"]

UNIT_ALIASES: dict[str, MetricUnit] = {
    "g": "g", "gram": "g", "grams": "g",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
}
UNIT_NAMES = "|".join(UNIT_ALIASES)
CONVERSION_REQUEST = re.compile(
    r"^(?:how much\s+)?(?P<subject>(?:[^.!?;]|(?<=\d)\.(?=\d))+?)"
    r"(?:\s+(?:(?:do\s+)?(?:i|we)\s+need|is|would that be))?"
    rf"\s+(?:in|to)\s+(?P<unit>{UNIT_NAMES})\s*[?.!]?\s*$",
    re.IGNORECASE,
)
CONVERT_COMMAND = re.compile(r"^(?:(?:can|could|would) you (?:please )?|please )?convert\b\s*", re.IGNORECASE)
CONVERSION_TARGET = re.compile(
    r"(?:(?P<subject>.+)\s+)?(?:to|into|in)(?:\s+(?P<unit>[A-Za-z]+(?:[ -][A-Za-z]+)*))?",
    re.IGNORECASE,
)
EXPLICIT_AMOUNT = re.compile(r"(?P<amount>-?[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>[A-Za-z]+)?")

SCALE_COMMAND = re.compile(r"^(?:(?:can|could|would) you (?:please )?|please )?scale\b", re.IGNORECASE)
SCALE_REQUEST = re.compile(
    r"^scale(?:\s+(?P<recipe>.+?))?(?:\s+from\s+.+?)?\s+(?:to|for)\s+"
    r"(?P<count>.+?)(?:[?!]|\.(?=\s|$)|$)",
    re.IGNORECASE,
)
SCALE_CORRECTION = re.compile(
    r"^(?:(?:actually|instead)\s*,?\s+make(?:\s+(?:it|that))?|make\s+(?:it|that))\s+(?P<count>.+)$",
    re.IGNORECASE,
)
RECIPE_REFERENCE = re.compile(r"(?:it|that|(?:this|that|the)\s+recipe)", re.IGNORECASE)

STEPS_REQUEST = re.compile(
    r"^\s*(?:how (?:do|can|should) (?:i|we) (?:make|prepare|cook|bake)|"
    r"what are the steps(?: to (?:make|prepare|cook|bake))?|"
    r"(?:could you )?(?:show|give) me (?:the )?(?:steps|instructions)(?: for)?)"
    r"(?:\s+(?P<recipe>(?!please\b)[^?.!,]+?))?(?:,?\s+please)?\s*[?.!]?\s*$",
    re.IGNORECASE,
)

SOCIAL_PREFIX = re.compile(
    r"^(?:(?:thanks|thank you)(?:,\s+that was helpful)?|hi|hello|hey)"
    r"(?:[,!.]\s+|\s+(?=(?:scale|convert|how|what|show|give)\b))",
    re.IGNORECASE,
)

ROUTING_PROMPT = """Classify a cooking request for a recipe app.
If a message asks for a recipe, its steps, scaling, a conversion, or pantry suggestions, route that
request even if the message also includes a greeting, thanks, or feedback.
Use conversation for these intents, and set conversation_intent accordingly:
- thanks: "Thanks, that was helpful!"
- greeting: "Hello!"
- farewell: "See you later."
- help: "What can you do?"
- current_recipe: "Which recipe are we working on?"
- repeat: "Can you repeat your last answer?"
- source: "Where did that come from?"
- reset: "Start over."
- cancel: "Never mind."
- feedback: "That was wrong."
- off_topic: a request clearly outside the scope of cooking or recipes.
Set target_servings, recipe_name, and conversion to null on conversation.
Set conversation_intent to null on other routes.
Use retrieval for finding a recipe and for questions about ingredients, serving count,
allergens, dietary suitability, or substitutions. For example, "Which allergens are in
the mushroom risotto?" and "Can I make grah with canned beans instead of dried ones?"
are retrieval requests.
Use pantry to suggest meals based on ingredients the user already has. For example,
"What can I cook in 25 minutes with what I have?" is a pantry request. Use null
for target_servings, recipe_name, and conversion on pantry.
Use recipe_steps when the user asks to see the saved cooking steps, such as "How do I
make it?" or "What are the steps to prepare it?" Use mcp_tool to change the yield,
including phrases such as 'what if I need forty buns?' after discussing a recipe.
Use convert_units to express an amount in a different unit. A request for an
ingredient in kilograms changes its display unit and leaves the batch size as is.

Fill conversion only for convert_units. Copy an ingredient name from the question
into ingredient_name and use null for amount and from_unit so the app reads the
current batch. For a standalone amount, use amount and from_unit, with ingredient_name
set to null. Use g, kg, ml, or l for units, or null for a missing or unsupported unit.
For example, 'How much cassava starch do I need in kg?' means convert_units with
ingredient_name='cassava starch' and to_unit='kg'. 'Convert 50 mL to liters' means
convert_units with amount=50, from_unit='ml' and to_unit='l'.
Keep incomplete conversion requests on convert_units so the app can clarify.
'Convert the milk' has ingredient_name='milk' and no target unit. 'Convert to kg'
has to_unit='kg' and no ingredient or amount. 'Convert 300' has amount=300 and
both units missing. 'Convert 300 g to ounces' has amount=300, from_unit='g',
and to_unit=null because ounces are unsupported.

For mcp_tool, target_servings is the requested final number of servings or pieces.
Read number words such as 'forty' as numbers. Use null for a missing or ambiguous
count, a multiplier alone, or a weight or volume in place of a serving count.
Keep incomplete scaling requests on mcp_tool so the app can ask for the count.
With a recipe selected, 'Actually, make 30' is mcp_tool with target_servings=30
and no explicit recipe_name.
If the request explicitly names a recipe for steps, scaling, or unit conversion,
copy its name from the question into recipe_name. Use null for references such as
'it' or 'that'. Use null for target_servings outside mcp_tool and for recipe_name on retrieval.
The selected recipe title is context for understanding the request. Copy recipe_name
from the question itself, never from that title. For example, with chipá selected:
- "Could you adjust that recipe so it makes forty buns?" means mcp_tool, 40, null.
- "What would I need if I wanted enough for 40 people?" means mcp_tool, 40, null.
"""


class ConversionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingredient_name: str | None
    amount: StrictFloat | None
    from_unit: MetricUnit | None
    to_unit: MetricUnit | None


def _require_conversation_intent_in_schema(schema: dict) -> None:
    """Require the nullable field on the wire while accepting older Python callers."""
    schema["properties"]["conversation_intent"].pop("default", None)
    schema["required"].append("conversation_intent")


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_require_conversation_intent_in_schema)

    route: RecipeAction
    target_servings: StrictFloat | None
    recipe_name: str | None
    conversion: ConversionRequest | None
    conversation_intent: ConversationIntent | None = None


IntentRouter = Callable[[str, str | None], Awaitable[RouteDecision]]


def _conversion_decision(subject: str | None, target: str | None) -> RouteDecision:
    subject = re.sub(r"^the\s+", "", subject.strip(), flags=re.IGNORECASE) if subject else None
    amount = EXPLICIT_AMOUNT.fullmatch(subject) if subject else None
    ingredient = None
    if not amount and subject and subject.casefold() not in {"it", "that", "this"}:
        ingredient = subject
    request = ConversionRequest(
        ingredient_name=ingredient,
        amount=float(amount["amount"]) if amount else None,
        from_unit=UNIT_ALIASES.get((amount["unit"] or "").lower()) if amount else None,
        to_unit=UNIT_ALIASES.get(target.lower()) if target else None,
    )
    return RouteDecision(route="convert_units", target_servings=None, recipe_name=None, conversion=request)


async def route_offline(question: str, selected_title: str | None) -> RouteDecision:
    question = question.strip().strip('"“”').strip()
    conversation_intent = local_intent(question)
    question = SOCIAL_PREFIX.sub("", question)

    if scale := SCALE_COMMAND.match(question):
        match = SCALE_REQUEST.match("scale" + question[scale.end():])
        count_text = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", match["count"]) if match else ""
        recipe_name = match["recipe"] if match else None
        if recipe_name and RECIPE_REFERENCE.fullmatch(recipe_name):
            recipe_name = None
        return RouteDecision(
            route="mcp_tool",
            target_servings=serving_count_reply(count_text),
            recipe_name=recipe_name,
            conversion=None,
        )
    correction = SCALE_CORRECTION.fullmatch(question) if selected_title else None
    if correction and (count := serving_count_reply(
        re.sub(r"\s+instead[.!?]?\s*$", "", correction["count"], flags=re.IGNORECASE)
    )) is not None:
        return RouteDecision(route="mcp_tool", target_servings=count, recipe_name=None, conversion=None)

    command = CONVERT_COMMAND.match(question)
    if command:
        body = re.sub(r",?\s+please$", "", question[command.end():].rstrip(" .?!"), flags=re.IGNORECASE)
        target = CONVERSION_TARGET.fullmatch(body)
        if target:
            return _conversion_decision(target["subject"], target["unit"])
        return _conversion_decision(body, None)

    conversion = CONVERSION_REQUEST.match(question)
    if conversion:
        return _conversion_decision(conversion["subject"], conversion["unit"])

    steps = STEPS_REQUEST.match(question)
    if steps:
        return RouteDecision(route="recipe_steps", target_servings=None, recipe_name=steps["recipe"], conversion=None)
    if conversation_intent is not None:
        return RouteDecision(
            route="conversation",
            target_servings=None,
            recipe_name=None,
            conversion=None,
            conversation_intent=conversation_intent,
        )
    return RouteDecision(route="retrieval", target_servings=None, recipe_name=None, conversion=None)


def create_groq_model() -> ChatGroq:
    api_key = getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        api_key = (dotenv_values(PROJECT_ENV).get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in your terminal or the project .env file to use --groq.")

    return ChatGroq(
        api_key=api_key,
        model=GROQ_MODEL,
        temperature=0,
        reasoning_effort="low",
        model_kwargs={"include_reasoning": False},
        timeout=20,
        max_retries=1,
    )


def create_groq_router(model: ChatGroq | None = None) -> IntentRouter:
    if model is None:
        model = create_groq_model()
    classifier = model.with_structured_output(RouteDecision, method="json_schema", strict=True)

    async def route_with_groq(question: str, selected_title: str | None) -> RouteDecision:
        messages = [
            ("system", ROUTING_PROMPT),
            ("human", json.dumps({"question": question, "selected_recipe": selected_title}, ensure_ascii=False)),
        ]
        return cast(RouteDecision, await classifier.ainvoke(messages))

    return route_with_groq
