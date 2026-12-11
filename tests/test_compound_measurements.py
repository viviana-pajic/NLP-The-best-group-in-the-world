import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastmcp import Client

from agent.graph import build_graph
from agent.measurements import recipe_conversions
from agent.telemetry import run_turn


ORIGINAL = ("Three of our guests have cancelled. How much chicken and oil will I need now? "
            "Give me the chicken in kilograms and the oil in grams.")


class MeasurementClauseTests(unittest.TestCase):
    def test_non_measurement_clauses_do_not_create_objectives(self):
        for request in ("How much cooking time do I need?", "How much time does Chicken Karahi take?",
                        "Give me the directions in short.", "Cook for 20 minutes."):
            with self.subTest(request=request):
                self.assertEqual(recipe_conversions(request), [])


@unittest.skipUnless(os.getenv("FLAVOR_LIVE_TESTS") == "1", "requires live MCP")
class CompoundMeasurementTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.graph = build_graph()
        self.config = {"configurable": {"thread_id": uuid4().hex}}

    async def turn(self, prompt):
        result = await run_turn(self.graph, prompt, self.config)
        self.assertEqual(result["telemetry"]["model_call_count"], 0)
        return result

    async def karahi(self):
        await self.turn("Scale Chicken Karahi to 12 servings.")
        await self.turn("I have a milk allergy. Adapt this recipe for me.")

    def calls(self, result):
        return [(call["tool_name"], call["tool_arguments"]) for call in result["tool_calls"]]

    async def test_cancelled_guests_then_two_requested_units(self):
        await self.karahi()
        result = await self.turn(ORIGINAL)
        self.assertEqual(self.calls(result), [
            ("scale_recipe", {"recipe_id": "chicken_karahi", "target_servings": 9}),
            ("convert_units", {"amount": 1380, "from_unit": "g", "to_unit": "kg"}),
            ("convert_units", {"amount": 81, "from_unit": "g", "to_unit": "g"}),
        ])
        self.assertEqual(result["selected_recipe_servings"], 9)
        self.assertEqual(result["selected_recipe_adaptation"], "dairy-free")
        self.assertEqual(result["allergies"], ["milk"])
        self.assertEqual(len(result["selected_recipe_ingredients"]), 14)
        self.assertEqual(len(result["selected_recipe_steps"]), 4)
        self.assertIn("Chicken: 1.38 kg", result["answer"])
        self.assertIn("Vegetable oil: 81 g", result["answer"])
        self.assertIn("pakistaneats.com", result["answer"])
        self.assertIn("cross-contact", result["answer"])
        self.assertNotIn("**Preparation**", result["answer"])
        self.assertEqual([o["objective"] for o in result["objectives"]],
                         ["scale", "adapt", "ingredient quantity", "conversion", "ingredient quantity", "conversion"])
        self.assertTrue(all(o["status"] == "completed" for o in result["objectives"]))

    async def test_other_recipes_and_quantity_only_operations(self):
        await self.turn("Scale Chapati to 8 servings.")
        flour = await self.turn("Two guests can't make it anymore. How much flour do I need in kilograms?")
        self.assertEqual(flour["selected_recipe_servings"], 6)
        self.assertIn("Atta flour: 0.336 kg", flour["answer"])
        self.assertEqual(self.calls(flour)[1], ("convert_units", {"amount": 336, "from_unit": "g", "to_unit": "kg"}))

        await self.turn("Scale Masoor Dal to 4 servings.")
        doubled = await self.turn("Double the batch and tell me how much oil and water I need.")
        self.assertEqual(doubled["selected_recipe_servings"], 8)
        self.assertEqual(self.calls(doubled), [("scale_recipe", {"recipe_id": "masoor_dal", "target_servings": 8})])
        self.assertIn("Vegetable oil: 108 g", doubled["answer"])
        self.assertIn("Water: 2010 ml", doubled["answer"])

        await self.turn("Scale Chapati to 4 servings.")
        corrected = await self.turn("We're now six instead of four. Give me the updated ingredient list.")
        self.assertEqual(corrected["tool_arguments"]["target_servings"], 6)
        self.assertIn("336 g atta flour", corrected["answer"])
        only_units = await self.turn("Convert the water to litres and the atta flour to kg.")
        self.assertEqual([call["tool_result"]["converted_amount"] for call in only_units["tool_calls"]], [.2724, .336])
        self.assertEqual(only_units["selected_recipe_servings"], 6)
        only_scale = await self.turn("Two guests have cancelled.")
        self.assertEqual(only_scale["selected_recipe_servings"], 4)
        numeric = await self.turn("Convert 750 ml to litres.")
        self.assertEqual(numeric["tool_result"]["converted_amount"], .75)
        self.assertEqual(numeric["selected_recipe_servings"], 4)

    async def test_ambiguity_failure_and_recovery(self):
        await self.karahi()
        changed = await self.turn("Make it for eight people, keep it dairy-free, and express the main ingredient in kilograms.")
        self.assertIn("Chicken: 1.22667 kg", changed["answer"])
        self.assertEqual(changed["selected_recipe_servings"], 8)
        self.assertEqual(changed["allergies"], ["milk"])

        ambiguous = await self.turn("Two or three guests have cancelled. How much chicken do I need in kilograms?")
        self.assertEqual(ambiguous["pending_request"]["detail"], "servings")
        self.assertFalse(ambiguous["tool_calls"])
        self.assertEqual(ambiguous["selected_recipe_servings"], 8)
        recovered = await self.turn("Six servings.")
        self.assertIn("Chicken: 0.92 kg", recovered["answer"])
        self.assertEqual(recovered["selected_recipe_servings"], 6)

        partial = await self.turn("Three guests have cancelled. Give me the dragonfruit in grams and the chicken in litres.")
        self.assertEqual(partial["selected_recipe_servings"], 3)
        self.assertIn("Dragonfruit: name one ingredient", partial["answer"])
        self.assertIn("Cross-unit conversions need a supported ingredient weight", partial["answer"])
        self.assertEqual(len(partial["tool_calls"]), 1)
        self.assertIn("unsupported", [o["status"] for o in partial["objectives"]])

    async def test_mcp_failure_does_not_make_dependent_results_look_completed(self):
        await self.karahi()

        class FailingConversion(Client):
            async def call_tool(self, name, arguments, **options):
                if name == "convert_units" and arguments["to_unit"] == "kg":
                    raise RuntimeError("Simulated dependent MCP failure")
                return await super().call_tool(name, arguments, **options)

        with patch("agent.graph.Client", FailingConversion):
            partial = await self.turn(ORIGINAL)
        self.assertEqual(partial["selected_recipe_servings"], 9)
        self.assertIn("Calculated locally", partial["answer"])
        self.assertEqual(partial["tool_calls"][1]["tool_error"], "RuntimeError")
        self.assertEqual([o["status"] for o in partial["objectives"] if o["objective"] == "conversion"],
                         ["local fallback", "completed"])

        with patch("agent.graph.Client", side_effect=RuntimeError("Simulated scale failure")):
            blocked = await self.turn("Two guests have cancelled. How much chicken do I need in kilograms?")
        self.assertEqual(blocked["selected_recipe_servings"], 9)
        self.assertEqual([c["tool_name"] for c in blocked["tool_calls"]], ["scale_recipe"])
        self.assertIn("blocked by scale", [o["status"] for o in blocked["objectives"]])
        self.assertNotIn("1.38 kg", blocked["answer"])

        recovered = await self.turn("Two guests have cancelled. How much chicken do I need in kilograms?")
        self.assertEqual(recovered["selected_recipe_servings"], 7)
        self.assertIn("Chicken: 1.07333 kg", recovered["answer"])
