import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agent.graph import build_graph
from agent.routing import route_offline
from agent.telemetry import run_turn
from mcp_server.scaling import scale_recipe


SUGAR_REQUEST = "What could I cook in less than 40 minutes without sugar"
SUGAR_RECIPES = ("Sweet Lassi", "Doodh Chai", "Panqueques con Dulce de Leche", "Sooji ka Halwa")


class CatalogConversationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {"configurable": {"thread_id": "catalog-conversation"}}

    def assert_catalog_excludes_sugar_under(self, result, limit):
        self.assertEqual(result["route"], "retrieval")
        self.assertIsNone(result["tool_name"])
        self.assertEqual(result["telemetry"]["groq_calls"], 0)
        self.assertIn("Kachumber", result["answer"])
        for title in SUGAR_RECIPES:
            self.assertNotIn(title, result["answer"])
        rows = []
        for line in result["answer"].splitlines():
            if line.startswith("- ") and (time := re.search(r"\((\d+) min\)", line)):
                self.assertLess(int(time[1]), limit)
                rows.append(line)
        self.assertTrue(rows)
        return rows

    async def test_reported_four_turn_browser_conversation(self):
        router = AsyncMock(side_effect=route_offline)
        answerer = AsyncMock(side_effect=AssertionError("Catalog responses should not invoke a writer"))
        graph = build_graph(router=router, answerer=answerer)
        questions = (
            SUGAR_REQUEST,
            "I have all the ingredients",
            "I said without sugar",
            "I am allergic to sugar, what can I cook under 45 minutes?",
        )
        with patch("agent.graph.retrieve", return_value=[]) as retrieve, patch("agent.graph.Client") as client:
            turns = [await run_turn(graph, question, self.config) for question in questions]
        router.assert_not_awaited()
        answerer.assert_not_awaited()
        retrieve.assert_not_called()
        client.assert_not_called()

        first_options = self.assert_catalog_excludes_sugar_under(turns[0], 40)
        self.assertNotIn("Bhindi Masala", turns[0]["answer"])
        for question, turn in zip(questions[1:3], turns[1:3]):
            with self.subTest(question=question):
                self.assertEqual(self.assert_catalog_excludes_sugar_under(turn, 40), first_options)

        allergy_turn = turns[3]
        self.assert_catalog_excludes_sugar_under(allergy_turn, 45)
        self.assertIn("Bhindi Masala", allergy_turn["answer"])
        self.assertNotIn("Masoor Dal", allergy_turn["answer"])
        limitation = allergy_turn["answer"].casefold()
        self.assertRegex(limitation, r"\b(?:listed|recorded|stored|catalog|saved)\b")
        self.assertRegex(limitation, r"\b(?:cannot|can't|couldn't|unable to)\s+(?:verify|confirm|guarantee)\b[^.]*\ballerg")

    async def test_time_correction_keeps_the_ingredient_exclusion(self):
        router = AsyncMock(side_effect=route_offline)
        graph = build_graph(router=router)
        with patch("agent.graph.retrieve", return_value=[]) as retrieve, patch("agent.graph.Client") as client:
            first = await run_turn(graph, SUGAR_REQUEST, self.config)
            revised = await run_turn(graph, "actually under 45 minutes", self.config)

        router.assert_not_awaited()
        retrieve.assert_not_called()
        client.assert_not_called()
        self.assert_catalog_excludes_sugar_under(first, 40)
        self.assert_catalog_excludes_sugar_under(revised, 45)
        self.assertNotIn("Bhindi Masala", first["answer"])
        self.assertIn("Bhindi Masala", revised["answer"])
        self.assertNotIn("Masoor Dal", revised["answer"])

    async def test_pantry_asks_for_concrete_items_and_keeps_mixed_lists(self):
        graph = build_graph()
        with patch("agent.graph.retrieve", return_value=[]), patch("agent.graph.Client") as client:
            call_tool = AsyncMock(return_value=SimpleNamespace(structured_content={"recipes": []}))
            client.return_value.__aenter__.return_value.call_tool = call_tool
            prompt = await run_turn(graph, "What can I cook in 25 minutes with what I have?", self.config)
            unknown = await run_turn(graph, "I have dragon fruit.", self.config)
            call_tool.assert_not_awaited()
            ordinary = await run_turn(graph, "I have pasta, garlic and dragon fruit.", self.config)

        self.assertEqual(prompt["route"], "conversation")
        self.assertEqual(unknown["route"], "conversation")
        self.assertIsNone(unknown["tool_name"])
        self.assertEqual(ordinary["route"], "mcp_tool")
        self.assertEqual(ordinary["tool_name"], "suggest_pantry_recipes")
        call_tool.assert_awaited_once()
        self.assertEqual(call_tool.await_args.args[1]["pantry"], ["pasta", "garlic", "dragon fruit"])
        self.assertEqual(call_tool.await_args.args[1]["max_time"], 25)

    async def test_all_ingredients_switches_pending_pantry_to_catalog(self):
        graph = build_graph()
        with patch("agent.graph.Client") as client:
            prompt = await run_turn(graph, "What can I cook in less than 40 minutes with what I have?", self.config)
            catalog = await run_turn(graph, "I already have everything", self.config)
            revised = await run_turn(graph, "Actually, without sugar", self.config)

        client.assert_not_called()
        self.assertEqual(prompt["pending_request"]["detail"], "pantry")
        self.assertIsNone(catalog["pending_request"])
        self.assertIn("Chipa", catalog["answer"])
        self.assertNotIn("Bhindi Masala", catalog["answer"])
        self.assert_catalog_excludes_sugar_under(revised, 40)

    async def test_filtered_catalog_can_wait_for_a_scale_choice(self):
        graph = build_graph()
        with patch("agent.graph.Client") as client:
            tool = client.return_value.__aenter__.return_value.call_tool
            tool.return_value = SimpleNamespace(structured_content=scale_recipe("kachumber", 8))
            catalog = await run_turn(
                graph, "List Pakistani recipes under 15 minutes without sugar and scale one to 8 servings.", self.config,
            )
            tool.assert_not_awaited()
            scaled = await run_turn(graph, "the first one", self.config)

        self.assertIn("Choose a recipe to scale to 8 servings", catalog["answer"])
        self.assertNotIn("Sweet Lassi", catalog["answer"])
        self.assertNotIn("Doodh Chai", catalog["answer"])
        tool.assert_awaited_once_with("scale_recipe", {"recipe_id": "kachumber", "target_servings": 8})
        self.assertEqual(scaled["selected_recipe_servings"], 8)
