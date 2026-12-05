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

GROQ_MODEL = "openai/gpt-oss-20b"
PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
Route = Literal["retrieval", "mcp_tool"]
RecipeAction = Literal["retrieval", "recipe_steps", "mcp_tool", "convert_units"]
MetricUnit = Literal["g", "kg", "ml", "l"]

UNIT_ALIASES: dict[str, MetricUnit] = {
    "g": "g", "gram": "g", "grams": "g",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
}
UNIT_NAMES = "|".join(UNIT_ALIASES)
CONVERSION_REQUEST = re.compile(
    r"^(?:(?:convert|how much)\s+)?(?P<subject>.+?)"
    r"(?:\s+(?:(?:do\s+)?(?:i|we)\s+need|is|would that be))?"
    rf"\s+(?:in|to)\s+(?P<unit>{UNIT_NAMES})\s*[?.!]?\s*$",
    re.IGNORECASE,
)
EXPLICIT_AMOUNT = re.compile(rf"(?P<amount>-?[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>{UNIT_NAMES})", re.IGNORECASE)

SCALE_REQUEST = re.compile(
    r"^\s*scale\s+(?:that|it|(?:this|the)\s+recipe)\s+to\s+"
    r"(?P<count>[0-9]+(?:\.[0-9]+)?)\s*(?:buns?|servings?|portions?|people)?"
    r"\s*(?:[.?!](?=\s|$)|$)",
    re.IGNORECASE,
)

STEPS_REQUEST = re.compile(
    r"^\s*(?:how (?:do|can|should) (?:i|we) (?:make|prepare|cook|bake)|"
    r"what are the steps(?: to (?:make|prepare|cook|bake))?|"
    r"(?:could you )?(?:show|give) me (?:the )?(?:steps|instructions)(?: for)?)"
    r"(?:\s+(?P<recipe>(?!please\b)[^?.!,]+?))?(?:,?\s+please)?\s*[?.!]?\s*$",
    re.IGNORECASE,
)

ROUTING_PROMPT = """Classify a cooking request for a recipe app.
Use retrieval for finding a recipe or asking about its ingredients or serving count.
Use recipe_steps for instructions about making the dish, such as "How do I make it?"
or "What are the steps to prepare it?" Use mcp_tool for a request to change the yield,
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

For mcp_tool, target_servings is the requested final number of servings or pieces.
Read number words such as 'forty' as numbers. Use null for a missing or ambiguous
count, a multiplier alone, or a weight or volume in place of a serving count.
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


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: RecipeAction
    target_servings: StrictFloat | None
    recipe_name: str | None
    conversion: ConversionRequest | None


IntentRouter = Callable[[str, str | None], Awaitable[RouteDecision]]


async def route_offline(question: str, _selected_title: str | None) -> RouteDecision:
    if re.match(r"^\s*scale\b", question, re.IGNORECASE):
        match = SCALE_REQUEST.match(question)
        return RouteDecision(
            route="mcp_tool",
            target_servings=float(match["count"]) if match else None,
            recipe_name=None,
            conversion=None,
        )

    question = question.strip().strip('"“”')
    conversion = CONVERSION_REQUEST.match(question)
    if conversion:
        subject = conversion["subject"].strip()
        amount = EXPLICIT_AMOUNT.fullmatch(subject)
        request = ConversionRequest(
            ingredient_name=None if amount else subject,
            amount=float(amount["amount"]) if amount else None,
            from_unit=UNIT_ALIASES[amount["unit"].lower()] if amount else None,
            to_unit=UNIT_ALIASES[conversion["unit"].lower()],
        )
        return RouteDecision(route="convert_units", target_servings=None, recipe_name=None, conversion=request)

    steps = STEPS_REQUEST.match(question)
    if steps:
        return RouteDecision(route="recipe_steps", target_servings=None, recipe_name=steps["recipe"], conversion=None)
    return RouteDecision(route="retrieval", target_servings=None, recipe_name=None, conversion=None)


def create_groq_router() -> IntentRouter:
    api_key = getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        api_key = (dotenv_values(PROJECT_ENV).get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in your terminal or the project .env file to use --groq.")

    classifier = ChatGroq(
        api_key=api_key,
        model=GROQ_MODEL,
        temperature=0,
        reasoning_effort="low",
        model_kwargs={"include_reasoning": False},
        timeout=20,
        max_retries=1,
    ).with_structured_output(RouteDecision, method="json_schema", strict=True)

    async def route_with_groq(question: str, selected_title: str | None) -> RouteDecision:
        messages = [
            ("system", ROUTING_PROMPT),
            ("human", json.dumps({"question": question, "selected_recipe": selected_title}, ensure_ascii=False)),
        ]
        return cast(RouteDecision, await classifier.ainvoke(messages))

    return route_with_groq
