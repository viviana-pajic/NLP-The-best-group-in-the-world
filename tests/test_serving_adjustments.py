import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent.adaptations import apply_diet_variant
from agent.dialogue import serving_adjustment
from agent.graph import build_graph
from agent.telemetry import run_turn
from mcp_server.scaling import scale_recipe


class ServingAdjustmentParsingTests(unittest.TestCase):
    def test_only_serving_context_supplies_a_count(self):
        for text in (
            "Cook it at 200 °C for 30 minutes.",
            "Double the cooking time.",
            "Can I use 300 g of chicken?",
            "The recipe says it serves 6.",
        ):
            with self.subTest(text=text):
                self.assertEqual(serving_adjustment(text, 9), (False, None))
        for text in (
            "We're expecting 12 or 15 guests.",
            "There will be between eight and twelve of us.",
            "Scale it to 12 guests or 15.",
            "We're expecting 12 guests, or 15.",
            "We expect 12 guests. Make it for 15 people.",
            "Adjust everything accordingly.",
            "Make enough for everyone.",
        ):
            with self.subTest(text=text):
                self.assertEqual(serving_adjustment(text, 9), (True, None))
        self.assertEqual(serving_adjustment("Make half as much.", 9), (True, 4.5))
        self.assertEqual(serving_adjustment("Two more people are joining us.", None), (True, None))


@unittest.skipUnless(os.getenv("FLAVOR_LIVE_TESTS") == "1", "requires live MCP")
class ServingAdjustmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.graph = build_graph()
        self.config = {"configurable": {"thread_id": uuid4().hex}}
        await self.turn("Show me the complete recipe for Pakistani Chicken Karahi including ingredients and preparation instructions.")
        await self.turn("Make it for 9 people instead.")
        adapted = await self.turn("One of my guests has a milk allergy. Can you adapt this recipe accordingly "
                                  "and give me the complete ingredients and preparation instructions?")
        self.assertEqual(adapted["selected_recipe_adaptation"], "dairy-free")

    async def turn(self, prompt):
        return await run_turn(self.graph, prompt, self.config)

    def check_batch(self, result, servings):
        self.assertEqual(result["tool_name"], "scale_recipe")
        self.assertEqual(result["tool_arguments"], {"recipe_id": "chicken_karahi", "target_servings": servings})
        self.assertEqual(result["tool_result"]["servings"], servings)
        self.assertEqual(result["selected_recipe_servings"], servings)
        self.assertEqual(result["selected_recipe_id"], "chicken_karahi")
        self.assertEqual(result["selected_recipe_adaptation"], "dairy-free")
        self.assertEqual(result["allergies"], ["milk"])
        expected = [item for item in scale_recipe("chicken_karahi", servings)["ingredients"] if item["name"] != "plain yogurt"]
        self.assertEqual(result["selected_recipe_ingredients"], expected)
        self.assertEqual(len(result["selected_recipe_steps"]), 4)
        self.assertIn("74 °C", " ".join(result["selected_recipe_steps"]))
        self.assertIn("pakistaneats.com", result["answer"])
        self.assertIn("cross-contact", result["answer"])
        self.assertEqual(result["objectives"][0], {"objective": "scale", "status": "completed", "servings": servings})
        self.assertEqual(result["telemetry"]["model_call_count"], 0)

    async def test_party_size_relative_and_compound_requests(self):
        for text, count in (
            ("Actually, we'll have 12 guests. Adjust everything accordingly and show me the complete recipe again.", 12),
            ("We're expecting 15 guests now.", 15),
            ("There will be eight of us.", 8),
            ("Actually, only five people are coming.", 5),
            ("I need enough for a dozen people.", 12),
            ("Double the current batch.", 24),
            ("Make half as much.", 12),
            ("Two more people are joining us.", 14),
            ("Make it for 10 people and give me the full recipe.", 10),
        ):
            with self.subTest(text=text):
                self.check_batch(await self.turn(text), count)

    async def test_clarifies_without_scaling_and_preserves_pending_batch(self):
        for text in ("We're expecting 12 or 15 guests. Adjust the batch.", "Adjust everything accordingly."):
            result = await self.turn(text)
            self.assertIsNone(result.get("tool_arguments"))
            self.assertEqual(result["objectives"], [])
            self.assertEqual(result["selected_recipe_servings"], 9)
            self.assertEqual(result["pending_request"]["detail"], "servings")
            self.assertIn("How many servings", result["answer"])
        self.check_batch(await self.turn("There will be twelve of us."), 12)
        for text in ("Cook it at 200 °C for 30 minutes.", "What if I use 300 g of chicken?"):
            result = await self.turn(text)
            self.assertNotEqual(result.get("tool_name"), "scale_recipe")
            self.assertEqual(result["selected_recipe_servings"], 12)

    async def test_does_not_confirm_a_stale_post_adaptation_serving_count(self):
        def incorrect_adaptation(base, batch, diet):
            return {**apply_diet_variant(base, batch, diet), "servings": 9}

        with patch("agent.graph.apply_diet_variant", side_effect=incorrect_adaptation):
            result = await self.turn("We're expecting 15 guests now.")
        self.assertEqual(result["tool_arguments"]["target_servings"], 15)
        self.assertEqual(result["selected_recipe_servings"], 9)
        self.assertEqual(result["tool_error"], "InvalidToolResult")
        self.assertEqual(result["objectives"], [])
        self.assertIn("did not match", result["answer"])
