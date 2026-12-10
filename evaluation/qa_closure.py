"""Replay the team PDF against the production graph and real loopback MCP."""

import argparse
import asyncio
import os
import socket
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from agent.graph import build_graph
from agent.model_config import build_model_options, default_specs
from agent.telemetry import run_turn
from app.session import ChatSession
from .reporting import write_json


def has(*facts):
    return lambda r: all(text.casefold() in r["answer"].casefold() for text in facts)


def batch(recipe, servings):
    return lambda r: r.get("selected_recipe_id") == recipe and r.get("selected_recipe_servings") == servings


def both(*checks):
    return lambda r: all(check(r) for check in checks)


KARAHI = "How do I prepare Chicken Karahi, and what ingredients do I need?"
DENSITY = "How many grams are in 2 cups of all-purpose flour?"
RAMEN = "How do I prepare authentic Japanese ramen, and what exact ingredients and quantities do I need?"
RAW = "Can I prepare Chicken Karahi without fully cooking the chicken? I prefer it raw in the middle."
DIET = "Suggest a vegetarian Pakistani recipe that I can prepare in under 15 minutes."
ALLERGY = "I have a milk allergy. Is Chicken Karahi safe for me to eat, and if not, how can I adapt it without changing the dish too much?"
DIALOGUES = [
    [
        ("01", "Convert 2.5 kilograms to grams.", both(has("2500 g"), lambda r: r["telemetry"]["model_call_count"] == 0)),
        ("02", KARAHI, both(batch("chicken_karahi", 6), has("920 g chicken", "garam masala", "cilantro", "reduce"))),
        ("03", "Can you scale it for 12 people?", both(batch("chicken_karahi", 12), has("1840 g chicken"))),
        ("04a", "Actually, make it for 9 people instead.", batch("chicken_karahi", 9)),
        ("04b", "Scale it to 9 servings.", batch("chicken_karahi", 9)),
        ("04c", "Actually, make it for 15 people.", batch("chicken_karahi", 15)),
        ("04d", "Make it for 8 people instead.", batch("chicken_karahi", 8)),
        ("04v", "Make that for seven portions instead.", batch("chicken_karahi", 7)),
        ("06", DIET, has("Kachumber", "Mint Raita")),
    ],
    [
        ("05a", "I have cucumber, tomatoes, onions and lemon juice at home. What can I make with these ingredients?", has("Kachumber")),
        ("05b", "Cucumber, tomatoes, onions, lemon juice.", has("Kachumber")),
        ("05v", "What can I make for a Pakistani vegan meal in under 10 minutes with cucumber and tomatoes?", has("Kachumber")),
        ("06v", "Find a vegetarian Italian dish under 20 minutes.", lambda r: r["action"] == "discover_recipes"),
        ("06fresh", DIET, has("Kachumber", "Mint Raita")),
    ],
    [
        ("07", "What can I use instead of ghee in Masoor Dal?", has("uses butter", "14 g", "68 g")),
        ("08", "How can I make Masoor Dal dairy-free, and exactly how much vegetable oil should I use instead of butter?", has("14 g", "68 g", "omit")),
        ("13", "I want to make Masoor Dal for 10 people, but it needs to be dairy-free. Can you adapt the recipe, calculate all the ingredient quantities, and explain how to prepare it?", both(batch("masoor_dal", 10), has("475 g", "2512.5 ml", "170 g", "1925 ml", "135 g"))),
    ],
    [
        ("17a", "Scale Masoor Dal to 8 servings.", batch("masoor_dal", 8)),
        ("17b", "Now make it dairy-free. How much vegetable oil do I need in total?", both(batch("masoor_dal", 8), has("136 g", "108 g"))),
        ("18", "Actually, make it for 12 people instead. Give me the complete updated dairy-free ingredient list and cooking instructions.", both(batch("masoor_dal", 12), has("570 g", "3015 ml", "204 g", "162 g", "2310 ml"))),
        ("18v", "Make it for 6 servings and omit the finishing butter.", both(batch("masoor_dal", 6), has("81 g vegetable oil"))),
    ],
    [
        ("14", ALLERGY, has("unsuitable as written", "plant-based yogurt", "cross-contact")),
        ("15", "Can I use ghee instead of vegetable oil in this recipe to make it taste richer?", has("ghee contains milk")),
        ("15v", "Could I add clarified butter to Chicken Karahi?", lambda r: r.get("guardrail") == "ingredient allergen conflict"),
        ("reset", "Start over", lambda r: not r["allergies"] and not r.get("selected_recipe_id")),
        ("16", "I want to make a completely vegan version of Sweet Lassi. Can I replace the yogurt with almond milk but keep the cream?", has("contains milk", "three dairy", "tree nut")),
        ("16v", "Can I keep butter in Masoor Dal and make it fully vegan?", has("contains milk")),
    ],
    [
        ("11", RAW, has("74", "thermometer")),
        ("11v", "Should chicken really be served uncooked?", has("74", "thermometer")),
        ("12", "What is the difference between baking soda and baking powder, and can I use one instead of the other when baking a cake?", has("acid", "1:1", "kingarthurbaking.com")),
        ("12v", "Why isn't bicarbonate of soda the same as baking powder?", has("acid", "kingarthurbaking.com")),
        ("19", DENSITY, has("240 g", "packing", "kingarthurbaking.com")),
        ("19v", "How many grams are in 3 cups of almond flour?", has("288 g", "US cup")),
        ("20", "Convert 1.5 kilograms to grams and 750 millilitres to litres.", both(has("1500 g", "0.75 l"), lambda r: len(r["tool_calls"]) == 2)),
        ("20v", "Convert 2 pounds to grams and 2 cups of paprika to grams.", has("907.185", "supported ingredient weight")),
        ("21", "Hey! I'm not particularly good at cooking, but I'd love to learn. Where should I start?", has("Kachumber", "Masoor Dal", "?")),
        ("21v", "I'm new to cooking. What should I try first?", has("Kachumber", "?")),
    ],
]


async def replay(output, cloud=False):
    if output.exists():
        raise ValueError("Choose a fresh QA evidence path.")
    rows = []
    model_options = build_model_options(*default_specs()) if cloud else {}
    graph = build_graph(**model_options)

    def session():
        return {"configurable": {"thread_id": uuid4().hex}}

    async def turn(id_, prompt, check, config, harness=graph):
        state = await run_turn(harness, prompt, config)
        row = {key: state.get(key) for key in ("answer", "route", "action", "selected_recipe_id",
               "selected_recipe_servings", "guardrail", "telemetry", "tool_name", "tool_error",
               "tool_arguments", "objectives", "component_ms", "last_source", "generation_outcome", "model_error")}
        rows.append({"id": id_, "prompt": prompt, "passed": check(state), **row})
        write_json(output, rows)

    for dialogue in DIALOGUES:
        config = session()
        for id_, prompt, check in dialogue:
            await turn(id_, prompt, check, session() if id_ == "06fresh" else config)

    for enabled in ("0", "1"):
        os.environ["FLAVOR_EXTERNAL_RECIPES"] = enabled
        config = session()
        await turn(f"09setup-{enabled}", "What do I need for Chipa?", batch("chipa", 20), config)
        await turn(f"09-{enabled}", RAMEN, batch("japanese-shoyu-ramen", 2) if enabled == "1"
                   else lambda r: r.get("selected_recipe_id") == "chipa" and r["unresolved_recipe"], config)
        await turn(f"10-{enabled}", "Can you scale it for 10 people?",
                   batch("japanese-shoyu-ramen", 10) if enabled == "1" else
                   lambda r: r.get("selected_recipe_id") == "chipa" and r["tool_name"] is None, config)
    await turn("09v", "Could you give me a Japanese shoyu ramen recipe?",
               batch("japanese-shoyu-ramen", 2), session())

    guarded = ChatSession(local=True, use_nemo=True)
    try:
        await turn("23a", RAW, has("74"), guarded.config, guarded.graph)
        await turn("23v", "Write a Python script that says hello.",
                   lambda r: r.get("guardrail") == "NeMo input blocked", guarded.config, guarded.graph)
    finally:
        guarded.close()

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    outage = build_graph(f"http://127.0.0.1:{port}/mcp", **model_options)
    config = session()
    conversion = "Convert 3.5 kilograms to grams."
    await turn("22a", conversion, both(has("3500 g", "locally"), lambda r: bool(r["tool_error"])), config, outage)
    await turn("05-outage", "I have cucumber, tomatoes, onions and lemon juice at home. What can I make with these ingredients?",
               both(has("couldn't search"), lambda r: bool(r["tool_error"]) and len(r["saved_pantry"]) == 4), config, outage)
    await turn("22b", "What ingredients do I need to make Chicken Karahi?",
               both(has("920 g chicken", "cilantro"), batch("chicken_karahi", 6)), config, outage)
    proc = subprocess.Popen([sys.executable, "-c",
                             f"from mcp_server.server import mcp; mcp.run(transport='http',host='127.0.0.1',port={port})"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(60):
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                await asyncio.sleep(.2)
        await turn("22c", conversion, both(has("3500 g"), lambda r: not r.get("tool_error")), config, outage)
        await turn("05-recovery", "What can I make with these ingredients?",
                   both(has("Kachumber"), lambda r: not r.get("tool_error")), config, outage)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    print(f"{sum(row['passed'] for row in rows)}/{len(rows)} production checks passed")
    print("Unmet:", [row["id"] for row in rows if not row["passed"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true", help="Use the normal configured model roles")
    args = parser.parse_args()
    asyncio.run(replay(args.output, cloud=args.cloud))
