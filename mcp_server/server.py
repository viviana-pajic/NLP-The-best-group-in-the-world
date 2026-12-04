"""Run the local Flavor Chef MCP server."""

from fastmcp import FastMCP
from pydantic import StrictFloat

from .conversions import convert_units as convert_amount
from .scaling import scale_recipe

mcp = FastMCP("Flavor Chef")
mcp.tool(scale_recipe)


@mcp.tool
def convert_units(amount: StrictFloat, from_unit: str, to_unit: str) -> dict:
    """Convert a non-negative amount between g and kg or between ml and l."""
    return convert_amount(amount, from_unit, to_unit)


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
