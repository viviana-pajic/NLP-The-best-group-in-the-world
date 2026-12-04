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
RecipeAction = Literal["retrieval", "recipe_steps", "mcp_tool"]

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

For mcp_tool, target_servings is the requested final number of servings or pieces.
Read number words such as 'forty' as numbers. Use null for a missing or ambiguous
count, a multiplier alone, or a weight or volume in place of a serving count.
If a recipe_steps or mcp_tool request explicitly names a recipe, copy its name from
the question into recipe_name. Use null for references to the selected recipe such
as 'it' or 'that'. Use null for target_servings on recipe_steps and for both fields on retrieval.
The selected recipe title is context for understanding the request. Copy recipe_name
from the question itself, never from that title. For example, with chipá selected:
- "Could you adjust that recipe so it makes forty buns?" means mcp_tool, 40, null.
- "What would I need if I wanted enough for 40 people?" means mcp_tool, 40, null.
"""


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: RecipeAction
    target_servings: StrictFloat | None
    recipe_name: str | None


IntentRouter = Callable[[str, str | None], Awaitable[RouteDecision]]


async def route_offline(question: str, _selected_title: str | None) -> RouteDecision:
    if re.match(r"^\s*scale\b", question, re.IGNORECASE):
        match = SCALE_REQUEST.match(question)
        return RouteDecision(
            route="mcp_tool",
            target_servings=float(match["count"]) if match else None,
            recipe_name=None,
        )
    steps = STEPS_REQUEST.match(question.strip().strip('"“”'))
    if steps:
        return RouteDecision(route="recipe_steps", target_servings=None, recipe_name=steps["recipe"])
    return RouteDecision(route="retrieval", target_servings=None, recipe_name=None)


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
