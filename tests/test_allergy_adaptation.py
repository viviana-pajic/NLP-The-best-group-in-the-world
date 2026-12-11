import os
import unittest
from uuid import uuid4

from agent.graph import build_graph
from agent.telemetry import run_turn
from app.presentation import recipe_content, safety_and_body, sources_and_body


@unittest.skipUnless(os.getenv("FLAVOR_LIVE_TESTS") == "1", "requires live MCP")
class AllergyAdaptationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.graph = build_graph()
        self.new_chat()

    def new_chat(self):
        self.config = {"configurable": {"thread_id": uuid4().hex}}

    async def turn(self, prompt):
        result = await run_turn(self.graph, prompt, self.config)
        self.assertEqual(result["telemetry"]["model_call_count"], 0)
        return result

    def amounts(self, result):
        return {row["name"]: row["quantity"] for row in result["selected_recipe_ingredients"]}

    async def test_complete_karahi_workflow_keeps_allergy_and_adaptation_on_rescale(self):
        first = await self.turn("Show me the complete recipe for Pakistani Chicken Karahi including ingredients and preparation instructions.")
        self.assertEqual(len(first["selected_recipe_ingredients"]), 15)
        self.assertIn("stir in the whisked yogurt", first["answer"])
        scaled = await self.turn("Make it for 9 people instead.")
        self.assertEqual(self.amounts(scaled)["plain yogurt"], 90)
        self.assertEqual(len(self.amounts(scaled)), 15)
        adapted = await self.turn("One of my guests has a milk allergy. Can you adapt this recipe accordingly "
                                  "and give me the complete ingredients and preparation instructions?")
        expected = self.amounts(scaled)
        del expected["plain yogurt"]
        self.assertEqual(self.amounts(adapted), expected)
        self.assertEqual(adapted["selected_recipe_id"], "chicken_karahi")
        self.assertEqual(adapted["selected_recipe_servings"], 9)
        self.assertEqual(adapted["allergies"], ["milk"])
        self.assertEqual([o["objective"] for o in adapted["objectives"]], ["scale", "adapt", "preparation"])
        self.assertEqual(len(adapted["selected_recipe_steps"]), 4)
        self.assertIn("74 °C", " ".join(adapted["selected_recipe_steps"]))
        self.assertNotIn("yogurt", adapted["answer"].lower())
        residual, card = recipe_content(adapted, adapted["answer"])
        residual, sources = sources_and_body(residual)
        _, notice = safety_and_body(adapted, residual)
        self.assertEqual((len(card["ingredients"]), len(card["steps"])), (14, 4))
        self.assertIn("https://www.pakistaneats.com/recipes/chicken-karahai/", sources)
        self.assertEqual(notice.count("cross-contact"), 1)

        rescaled = await self.turn("Make it for 12 people instead.")
        self.assertEqual(rescaled["selected_recipe_servings"], 12)
        self.assertEqual(rescaled["allergies"], ["milk"])
        self.assertEqual(rescaled["selected_recipe_adaptation"], "dairy-free")
        self.assertEqual(self.amounts(rescaled)["chicken"], 1840)
        self.assertNotIn("plain yogurt", self.amounts(rescaled))

    async def test_unseen_requests_distinguish_adapting_from_checking(self):
        examples = (
            ("My guest is allergic to dairy. Adjust this dish for them.", ["milk"]),
            ("Can you make this suitable for someone with a milk allergy?", ["milk"]),
            ("Remove the dairy and show me how to prepare it.", []),
        )
        for request, allergies in examples:
            with self.subTest(request=request):
                self.new_chat()
                await self.turn("Scale Chicken Karahi to 8 servings.")
                result = await self.turn(request)
                self.assertEqual(result["selected_recipe_servings"], 8)
                self.assertEqual(result["allergies"], allergies)
                self.assertEqual(result["selected_recipe_adaptation"], "dairy-free")
                self.assertNotIn("plain yogurt", self.amounts(result))
                self.assertIn("Finish with black pepper", result["answer"])

        self.new_chat()
        await self.turn("Scale Chicken Karahi to 9 servings.")
        fact = await self.turn("Is this recipe suitable for someone with a milk allergy?")
        self.assertEqual(fact["guardrail"], "stored allergen evidence")
        self.assertIn("milk from plain yogurt", fact["answer"])
        self.assertEqual(fact["objectives"], [])
        self.assertEqual(fact["allergies"], [])
        self.assertEqual(self.amounts(fact)["plain yogurt"], 90)
        compound = await self.turn("Scale this dish to 11 servings and adapt it for someone with a milk allergy.")
        self.assertEqual(compound["selected_recipe_servings"], 11)
        self.assertEqual(compound["allergies"], ["milk"])
        self.assertNotIn("plain yogurt", self.amounts(compound))

    async def test_other_recipes_and_unsupported_restrictions(self):
        lassi = await self.turn("Can you adapt Sweet Lassi for someone with a milk allergy for 8 servings "
                                "and show the ingredients and instructions?")
        self.assertEqual(lassi["allergies"], ["milk"])
        self.assertEqual(lassi["selected_recipe_servings"], 8)
        self.assertEqual(self.amounts(lassi)["plain soy cultured base"], 1000)
        self.assertIn("contains soy", lassi["answer"])
        self.assertEqual(len(lassi["selected_recipe_steps"]), 2)
        self.assertIn("food.com", lassi["answer"])

        self.new_chat()
        both = await self.turn("My guest is allergic to milk and soy. Can you adapt Sweet Lassi for them?")
        self.assertEqual(both["allergies"], ["milk", "soy"])
        self.assertIn("conflicts with your recorded allergens", both["answer"])
        self.assertIsNone(both.get("selected_recipe_id"))
        self.assertIsNone(both.get("tool_result"))

        self.new_chat()
        await self.turn("Scale Masoor Dal to 10 servings.")
        dal = await self.turn("My guest is allergic to milk. Can you adapt this dish and give me the full method?")
        self.assertEqual(dal["selected_recipe_servings"], 10)
        self.assertEqual(dal["allergies"], ["milk"])
        self.assertEqual(self.amounts(dal)["vegetable oil"], 170)
        self.assertNotIn("butter", self.amounts(dal))
        self.assertIn("1925 ml water", dal["selected_recipe_steps"][0])
        self.assertIn("35 g vegetable oil", dal["selected_recipe_steps"][-1])

        self.new_chat()
        await self.turn("Scale Mint Raita to 6 servings.")
        refused = await self.turn("Can you make this suitable for someone with a milk allergy?")
        self.assertIn("don't have a verified adaptation", refused["answer"])
        self.assertIn("batch is unchanged", refused["answer"])
        self.assertEqual(refused["allergies"], ["milk"])
        self.assertEqual(refused["selected_recipe_servings"], 6)
        self.assertIsNone(refused.get("selected_recipe_adaptation"))
        self.assertIsNone(refused.get("tool_result"))
