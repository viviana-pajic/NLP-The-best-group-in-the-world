"""Run the local Flavor Chef MCP server."""

from fastmcp import FastMCP

from .scaling import scale_recipe

mcp = FastMCP("Flavor Chef")
mcp.tool(scale_recipe)

if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
