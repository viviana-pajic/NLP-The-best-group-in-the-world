"""Run the local Flavor Chef MCP server."""

from fastmcp import FastMCP
from pydantic import StrictFloat

from flavor_data import find_recipes_for_pantry
from flavor_data.semantics import replacement_for
from flavor_data.neo4j_graph import substitution_paths

from .conversions import convert_units as convert_amount
from .scaling import scale_recipe

mcp = FastMCP("Flavor Chef")
mcp.tool(scale_recipe)
mcp.tool(replacement_for, name="plan_substitution")
mcp.tool(substitution_paths, name="substitution_paths")


@mcp.tool
def convert_units(amount: StrictFloat, from_unit: str, to_unit: str) -> dict:
    """Convert a non-negative amount between g and kg or between ml and l."""
    return convert_amount(amount, from_unit, to_unit)


@mcp.tool
def suggest_pantry_recipes(
    pantry: list[str],
    question: str = "What can I cook for dinner?",
    max_time: int | None = None,
) -> dict:
    """Find recipes that fit the time limit, ranked by missing pantry ingredients."""
    return {"recipes": find_recipes_for_pantry(pantry, question, max_time=max_time)}


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
