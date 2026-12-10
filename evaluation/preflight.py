"""Report release prerequisites without printing credentials or making cloud calls."""

import asyncio
import json
import sys
from os import getenv

from dotenv import dotenv_values
from fastmcp import Client

from agent.graph import DEFAULT_MCP_URL
from agent.ollama_backend import OllamaBackend
from extensions.nemo_adapter import nemo_available
from flavor_data.connectivity import offline_enabled
from flavor_data.neo4j_graph import connect, graph_configured
from .reporting import ROOT


async def main():
    offline = offline_enabled()
    mcp = getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL)
    findings = {
        "python": sys.version.split()[0], "offline": offline,
        "chroma_exists": (ROOT / "chroma_db/chroma.sqlite3").is_file(), "nemo_available": nemo_available(),
        "groq_credential_configured": bool(getenv("GROQ_API_KEY") or dotenv_values(ROOT / ".env").get("GROQ_API_KEY")),
        "brave_credential_configured": bool(getenv("BRAVE_SEARCH_API_KEY") or dotenv_values(ROOT / ".env").get("BRAVE_SEARCH_API_KEY")),
        "tavily_credential_configured": bool(getenv("TAVILY_API_KEY") or dotenv_values(ROOT / ".env").get("TAVILY_API_KEY")),
        "external_fetch_enabled_in_agent": not offline and getenv("FLAVOR_EXTERNAL_RECIPES") == "1",
    }
    from flavor_data.connectivity import is_loopback
    try:
        if not is_loopback(mcp):
            raise ValueError("Preflight only connects to loopback MCP.")
        async with Client(mcp, timeout=3) as client:
            findings["mcp_tools"] = sorted(tool.name for tool in await client.list_tools())
    except Exception as exc:
        findings["mcp_error"] = type(exc).__name__
    if graph_configured():
        try:
            with connect() as driver:
                driver.verify_connectivity()
            findings["neo4j_reachable"] = True
        except Exception as exc:
            findings["neo4j_error"] = type(exc).__name__
    else:
        findings["neo4j_configured"] = False
    try:
        local = await OllamaBackend().runtime_info()
        findings["ollama"] = {"version": local["version"]["version"],
                              "models": [entry["name"] for entry in local["tags"]["models"]]}
    except Exception as exc:
        findings["ollama_error"] = type(exc).__name__
    print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
