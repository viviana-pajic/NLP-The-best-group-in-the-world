import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from agent.graph import build_graph
from agent.telemetry import run_turn
from mcp_server.conversions import convert_units
from mcp_server.external_recipes import ExternalRecipe, external_id, scale_external_recipe


KHACHAPURI_REQUEST = (
    "I want to prepare traditional Georgian Khachapuri Adjaruli for nine guests. Search the web for reliable recipes "
    "from at least two independent culinary sources, extract their actual ingredients, quantities, serving sizes and "
    "preparation instructions, and compare them before selecting the most suitable recipe. Three guests are vegan, "
    "one has a milk allergy, and another has a gluten intolerance. Adapt the selected recipe to accommodate everyone, "
    "scale it to nine servings, convert all solid ingredients to grams and liquids to milliliters, and provide complete "
    "preparation instructions. Verify that the substitutions do not introduce new dietary conflicts. Cite the original "
    "recipe and supporting sources for the adaptations. If any requirement cannot be reliably satisfied, explain the "
    "limitation rather than inventing information."
)


def recipe_fixture(slug, title, ingredients, steps):
    # These are intentionally synthetic cards and URLs. Tests exercise routing and contracts without a provider call.
    source = f"https://www.kingarthurbaking.com/recipes/{slug}-test-fixture"
    return ExternalRecipe(
        recipe_id=external_id(source), title=title, servings=6, source=source, provider="tavily",
        ingredients=[{"name": name, "quantity": quantity, "unit": unit} for name, quantity, unit in ingredients],
        steps=steps,
    )


KHACHAPURI = recipe_fixture(
    "khachapuri", "Georgian Khachapuri Adjaruli",
    [("bread flour", .4, "kg"), ("water", .2, "l"), ("sulguni cheese", .3, "kg"), ("egg", 2, "pc")],
    ["Shape the prepared dough into boats.", "Add the cheese and bake, then finish with egg."],
)
PAPRIKASH = recipe_fixture(
    "paprikash", "Hungarian Chicken Paprikash",
    [("chicken", 900, "g"), ("onion", 200, "g"), ("paprika", 10, "g")],
    ["Cook the onion and stir in the paprika.", "Cook the chicken with the onion mixture."],
)
UNRELATED_LOCAL_HIT = {
    "recipe_id": "chicken_karahi", "title": "Chicken Karahi", "section": "overview",
    "text": "Chicken Karahi is a saved Pakistani recipe.", "score": .77, "strategy": "section", "reranked": False,
}


class ExternalRecipeRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def turn(self, prompt, card=KHACHAPURI, *, offline=False, leads_only=False, local_hits=()):
        async def call_tool(name, arguments):
            if name == "discover_recipes":
                result = {
                    "provider": "tavily", "status": "leads" if leads_only else "validated",
                    "recipes": [{"title": card.title, "source": card.source}], "attempts": [],
                    "validation": [], "recipe": None if leads_only else card.model_dump(),
                }
            elif name == "scale_external_recipe":
                recipe = ExternalRecipe.model_validate(arguments["recipe"])
                self.assertEqual(recipe, card)
                result = scale_external_recipe(recipe, arguments["target_servings"])
            elif name == "convert_units":
                result = convert_units(**arguments)
            else:
                self.fail(f"Unexpected MCP call: {name}")
            return SimpleNamespace(structured_content=result)

        calls = AsyncMock(side_effect=call_tool)
        with (
            patch.dict(os.environ, {"FLAVOR_EXTERNAL_RECIPES": "1", "FLAVOR_OFFLINE": "1" if offline else "0"}),
            patch("agent.graph.Client") as client,
            patch("agent.graph.retrieve", return_value=list(local_hits)),
        ):
            client.return_value.__aenter__.return_value.call_tool = calls
            config = {"configurable": {"thread_id": uuid4().hex}}
            result = await run_turn(build_graph(), prompt, config)
        return result, [entry.args for entry in calls.await_args_list]

    async def test_unavailable_named_recipe_uses_discovery_without_a_web_command(self):
        for prompt in (
            "How do I make Hungarian chicken paprikash?",
            "I'd like to cook Hungarian chicken paprikash. Give me the ingredients and preparation.",
        ):
            with self.subTest(prompt=prompt):
                result, calls = await self.turn(prompt, PAPRIKASH, local_hits=[UNRELATED_LOCAL_HIT])
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], "discover_recipes")
                self.assertEqual(set(calls[0][1]), {"dish"})
                self.assertEqual(calls[0][1]["dish"].casefold(), "hungarian chicken paprikash")
                self.assertEqual(result["selected_recipe_id"], PAPRIKASH.recipe_id)
                self.assertEqual(result["external_retrieval"]["provider"], "tavily")
                self.assertIn(PAPRIKASH.source, result["answer"])
                self.assertNotIn("Chicken Karahi", result["answer"])

    async def test_named_local_recipe_stays_local(self):
        result, calls = await self.turn("What goes into Kachumber Salad?")
        self.assertEqual(calls, [])
        self.assertEqual(result["selected_recipe_id"], "kachumber")
        self.assertIn("120 g cucumber", result["answer"])

    async def test_offline_recipe_miss_does_not_send_a_discovery_request(self):
        result, calls = await self.turn("How do I make Hungarian chicken paprikash?", PAPRIKASH, offline=True)
        self.assertEqual(calls, [])
        self.assertIsNone(result.get("selected_recipe_id"))
        self.assertRegex(result["answer"].casefold(), r"\b(?:offline|disabled|unavailable)\b")

    async def test_incomplete_external_lead_cannot_be_scaled(self):
        result, calls = await self.turn("I want to make Hungarian chicken paprikash for six people.",
                                        PAPRIKASH, leads_only=True)
        self.assertEqual([name for name, _ in calls], ["discover_recipes"])
        self.assertIsNone(result.get("selected_recipe_id"))
        self.assertIn(PAPRIKASH.source, result["answer"])
        self.assertRegex(result["answer"].casefold(), r"(?:serving count|serving size|yield|measured recipe)")

    async def test_original_compound_request_scales_sources_and_bounds_unverified_objectives(self):
        result, calls = await self.turn(KHACHAPURI_REQUEST)
        self.assertEqual([name for name, _ in calls], ["discover_recipes", "scale_external_recipe"])
        self.assertEqual(set(calls[0][1]), {"dish"})
        self.assertRegex(calls[0][1]["dish"].casefold(), r"^(?:traditional )?(?:georgian )?khachapuri adjaruli$")
        self.assertEqual(calls[1][1]["target_servings"], 9)
        self.assertEqual(result["external_retrieval"]["provider"], "tavily")
        self.assertIn({"objective": "scale", "status": "completed", "servings": 9}, result["objectives"])

        self.assertIn(KHACHAPURI.source, result["answer"])
        answer = result["answer"].casefold()
        self.assertRegex(answer, r"\b(?:allerg\w*|dietary adaptation|gluten|dairy|vegan)\b")
        self.assertRegex(answer, r"\b(?:cannot|can't|couldn't|unverified|unsupported|not verified)\b")
        self.assertRegex(answer, r"\b(?:units?|conversion|convert|density)\b")
        self.assertRegex(answer, r"\b(?:comparison|compare|two (?:independent )?sources|second source)\b")
        self.assertIn("cross-contact", answer)
        self.assertIsNone(result.get("selected_recipe_id"))
        self.assertIsNone(result.get("selected_recipe_adaptation"))

    async def test_bulk_metric_conversion_changes_only_supported_units(self):
        result, calls = await self.turn(
            "I'd like to make Georgian Khachapuri Adjaruli for nine guests. Convert all solid ingredients to grams "
            "and liquids to milliliters and give me the complete recipe."
        )
        self.assertEqual([name for name, _ in calls], ["discover_recipes", "scale_external_recipe"])
        self.assertEqual(calls[1][1]["target_servings"], 9)
        self.assertEqual(result["selected_recipe_servings"], 9)
        conversions = {
            (objective["ingredient"], objective["to_unit"], round(objective["converted_amount"], 6))
            for objective in result["objectives"]
            if objective["objective"] == "conversion" and objective["status"] == "completed"
        }
        self.assertEqual(conversions, {("bread flour", "g", 600), ("water", "ml", 300), ("sulguni cheese", "g", 450)})
        answer = result["answer"]
        self.assertIn(KHACHAPURI.source, answer)
        self.assertIn("Shape the prepared dough into boats", answer)
        for amount in (r"600\s*g", r"300\s*ml", r"450\s*g", r"3\s*(?:pc|pieces?)"):
            self.assertRegex(answer.casefold(), rf"\b{amount}\b")
        self.assertNotRegex(answer.casefold(), r"\b\d+(?:\.\d+)?\s*g\s+eggs?\b")
        self.assertRegex(answer.casefold(), r"\b(?:units?|conversion|convert|density)\b")
