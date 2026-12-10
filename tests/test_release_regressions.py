import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agent.answering import RecipeAnswer
from agent.graph import build_graph
from agent.telemetry import run_turn
from mcp_server.scaling import scale_recipe


RAMEN = "How do I prepare authentic Japanese ramen, and what exact ingredients and quantities do I need?"
PANTRY = "I have cucumber, tomatoes, onions and lemon juice at home. What can I make with these ingredients?"


class ReleaseRegressions(unittest.IsolatedAsyncioTestCase):
    async def turn(self, graph, question, thread="release"):
        return await run_turn(graph, question, {"configurable": {"thread_id": thread}})

    async def test_unconfirmed_search_preserves_old_batch_and_blocks_implicit_scaling(self):
        answerer = AsyncMock(return_value=RecipeAnswer(answer=None, source_ids=[]))
        graph = build_graph(answerer=answerer)
        await self.turn(graph, "What goes into chipá?")
        wrong_hit = {"recipe_id": "punjene_paprike", "title": "Punjene Paprike",
                     "text": "Stuffed peppers", "section": "overview"}
        with (patch.dict(os.environ, {"FLAVOR_EXTERNAL_RECIPES": "0", "FLAVOR_OFFLINE": "0"}),
              patch("agent.graph.retrieve", return_value=[wrong_hit]), patch("agent.graph.Client") as client):
            miss = await self.turn(graph, RAMEN)
            follow_up = await self.turn(graph, "Can you scale it for 10 people?")
            client.assert_not_called()
        self.assertEqual(miss["generation_outcome"], "insufficient evidence")
        self.assertEqual(miss["selected_recipe_id"], "chipa")
        self.assertEqual(follow_up["route"], "conversation")
        self.assertIn("Which saved recipe", follow_up["answer"])
        self.assertEqual(follow_up["selected_recipe_id"], "chipa")
        self.assertIsNone(follow_up["tool_arguments"])

    async def test_allergy_survives_turns_is_isolated_and_resets(self):
        router = AsyncMock(side_effect=AssertionError("Should answer the known conflict locally"))
        graph = build_graph(router=router)
        recorded = await self.turn(graph, "I have a milk allergy.")
        rejected = await self.turn(graph, "Can I use ghee instead of vegetable oil in this recipe?")
        self.assertEqual(recorded["allergies"], ["milk"])
        self.assertIn("ghee contains milk", rejected["answer"].lower())
        self.assertEqual(rejected["telemetry"]["groq_calls"], 0)
        self.assertEqual((await self.turn(graph, "Thanks", "other"))["allergies"], [])
        self.assertEqual((await self.turn(graph, "Start over"))["allergies"], [])
        router.assert_not_awaited()

    async def test_generation_cannot_approve_a_known_allergen(self):
        answerer = AsyncMock(return_value=RecipeAnswer(answer="Stir in a little ghee.", source_ids=[1]))
        graph = build_graph(answerer=answerer)
        await self.turn(graph, "I have a milk allergy.")
        hit = {"recipe_id": "kachumber", "title": "Kachumber", "text": "Use lemon juice.", "section": "ingredients"}
        with patch("agent.graph.retrieve", return_value=[hit]):
            result = await self.turn(graph, "Can I replace lemon juice in Kachumber?")
        self.assertEqual(result["generation_outcome"], "guardrail blocked")
        self.assertIsNone(result.get("selected_recipe_id"))
        self.assertNotIn("Stir in", result["answer"])

    async def test_vegan_lassi_cannot_keep_cream(self):
        router = AsyncMock(side_effect=AssertionError("Should answer the known conflict locally"))
        graph = build_graph(router=router)
        result = await self.turn(
            graph, "I want a completely vegan version of Sweet Lassi. Can I replace the yogurt with almond milk but keep the cream?",
        )
        self.assertEqual(result["guardrail"], "ingredient allergen conflict")
        self.assertIn("contains milk", result["answer"])
        router.assert_not_awaited()

    async def test_adapted_masoor_dal_uses_the_mcp_batch_and_survives_rescaling(self):
        graph = build_graph()
        with patch("agent.graph.Client") as client:
            tool = client.return_value.__aenter__.return_value.call_tool
            tool.side_effect = lambda name, args: SimpleNamespace(structured_content=scale_recipe(**args))
            ten = await self.turn(
                graph, "I want to make Masoor Dal for 10 people, but it needs to be dairy-free. "
                "Can you adapt the recipe, calculate all the ingredient quantities, and explain how to prepare it?",
            )
            eight = await self.turn(graph, "Scale it to 8 servings.")
            twelve = await self.turn(graph, "Actually, make it for 12 people instead.")
            steps = await self.turn(graph, "How do I make it?")
            self.assertEqual([call.args[1]["target_servings"] for call in tool.await_args_list], [10, 8, 12])
        self.assertIn("475 g split red lentils", ten["answer"])
        self.assertIn("170 g vegetable oil", ten["answer"])
        self.assertIn("1925 ml water", ten["answer"])
        self.assertNotIn("butter", ten["answer"].lower())
        self.assertIn("136 g vegetable oil", eight["answer"])
        self.assertIn("204 g vegetable oil", twelve["answer"])
        self.assertIn("2310 ml water", steps["answer"])
        self.assertEqual(steps["selected_recipe_servings"], 12)

    async def test_pantry_uses_the_first_turn_ingredients(self):
        graph = build_graph()
        with patch("agent.graph.Client") as client:
            tool = client.return_value.__aenter__.return_value.call_tool
            tool.return_value = SimpleNamespace(structured_content={"recipes": []})
            result = await self.turn(graph, PANTRY)
        self.assertIsNone(result.get("pending_request"))
        tool.assert_awaited_once_with("suggest_pantry_recipes", {
            "pantry": ["cucumber", "tomatoes", "onions", "lemon juice"],
            "question": PANTRY,
            "max_time": None,
        })

    async def test_structured_discovery_avoids_search_and_does_not_select_an_old_batch(self):
        graph = build_graph()
        await self.turn(graph, "What goes into Chicken Karahi?")
        query = "Suggest a vegetarian Pakistani recipe that I can prepare in under 15 minutes."
        with patch("agent.graph.retrieve") as retrieve, patch("agent.graph.Client") as client:
            result = await self.turn(graph, query)
            follow_up = await self.turn(graph, "Can you scale it for 10 people?")
            retrieve.assert_not_called()
            client.assert_not_called()
        self.assertIn("Kachumber", result["answer"])
        self.assertIn("Mint Raita", result["answer"])
        self.assertNotIn("Karahi", result["answer"])
        self.assertEqual(follow_up["route"], "conversation")
        self.assertIsNone(follow_up["tool_arguments"])

    async def test_catalog_lists_all_recipes_and_applies_strict_time_limit(self):
        graph = build_graph()
        with patch("agent.graph.retrieve") as retrieve, patch("agent.graph.Client") as client:
            catalog = await self.turn(graph, "What recipes do you have?")
            timed = await self.turn(graph, "List all the recipes that take less than 30 minutes to cook.")
            retrieve.assert_not_called()
            client.assert_not_called()
        self.assertIn("45 saved recipes", catalog["answer"])
        self.assertIn("12 saved recipes", timed["answer"])
        self.assertEqual(len([line for line in catalog["answer"].splitlines() if line.startswith("- ")]), 45)
        self.assertNotIn("Chipa", timed["answer"])
        self.assertIsNone(timed["tool_name"])
        self.assertEqual(timed["telemetry"]["groq_calls"], 0)

    async def test_catalog_uses_allergy_from_the_same_turn_and_later_turns(self):
        router = AsyncMock(side_effect=AssertionError("Catalog queries should run locally"))
        graph = build_graph(router=router)
        result = await self.turn(graph, "I'm allergic to milk, but I want to cook something in under 25 minutes.")
        self.assertEqual(result["allergies"], ["milk"])
        self.assertEqual(result["guardrail"], "catalog allergen screening")
        self.assertIn("3 saved recipes with no recorded conflict", result["answer"])
        for title in ("Kachumber", "Ensalada Criolla", "Spaghetti Aglio e Olio"):
            self.assertIn(title, result["answer"])
        self.assertNotIn("Sweet Lassi", result["answer"])
        self.assertIn("cross-contact", result["answer"])

        follow_up = await self.turn(graph, "List all recipes under 30 minutes.")
        self.assertIn("Check labels for breadcrumbs", follow_up["answer"])
        self.assertIn("Tomatican Cuyano", follow_up["answer"])
        self.assertNotIn("Milanesa Napolitana", follow_up["answer"])
        unfiltered = await self.turn(graph, "List all recipes under 30 minutes.", "fresh")
        self.assertIn("12 saved recipes", unfiltered["answer"])
        self.assertIn("Sweet Lassi", unfiltered["answer"])
        router.assert_not_awaited()

    async def test_catalog_does_not_assume_an_unrecognized_allergy_was_screened(self):
        result = await self.turn(
            build_graph(), "I'm allergic to milk and strawberries, but I want to cook something in under 25 minutes.",
        )
        self.assertEqual(result["route"], "conversation")
        self.assertIn("couldn't match every allergen", result["answer"])
        self.assertNotIn("no recorded conflict", result["answer"])
