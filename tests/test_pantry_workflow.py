import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.telemetry import run_turn
from flavor_data.pantry import listed_exclusion_conflicts, matches_constraints
from flavor_data.recipes import get_recipe


ORIGINAL = ("I have cucumbers, tomatoes, onions and lemon juice at home. Can you recommend a Pakistani "
            "vegetarian dish that takes less than 15 minutes? Tell me what other ingredients I would need.")


@unittest.skipUnless(os.getenv("FLAVOR_LIVE_TESTS") == "1", "requires live MCP")
class PantryWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.graph = build_graph(os.getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL))
        self.config = {"configurable": {"thread_id": uuid4().hex}}

    async def turn(self, prompt):
        result = await run_turn(self.graph, prompt, self.config)
        self.assertEqual(result["telemetry"]["model_call_count"], 0)
        return result

    def rows(self, result):
        self.assertEqual(result["tool_name"], "suggest_pantry_recipes")
        self.assertIsNone(result.get("tool_error"))
        rows = result["tool_result"]["recipes"]
        args = result["tool_arguments"]
        for row in rows:
            self.assertTrue(row["have"])
            self.assertTrue(matches_constraints(get_recipe(row["recipe_id"]), args.get("max_time"),
                                                set(args.get("diet", ())), set(args.get("cuisine", ())),
                                                set(args.get("avoid", ()))))
        return rows

    async def test_reported_request_and_three_turn_sequence(self):
        result = await self.turn(ORIGINAL)
        rows = self.rows(result)
        self.assertEqual(result["tool_arguments"], {
            "pantry": ["cucumbers", "tomatoes", "onions", "lemon juice"],
            "question": ORIGINAL, "max_time": 14, "diet": ["vegetarian"], "cuisine": ["Pakistani"],
        })
        self.assertEqual(rows[0]["recipe_id"], "kachumber")
        self.assertCountEqual(rows[0]["have"], ["cucumber", "tomatoes", "onion", "lemon juice"])
        self.assertEqual(rows[0]["missing"], ["cilantro"])
        self.assertCountEqual(rows[0]["staples"], ["salt", "black pepper"])
        self.assertIn("teaforturmeric.com/kachumber-salad", result["answer"])
        self.assertIsNone(result.get("selected_recipe_id"))
        self.assertIsNone(result.get("pending_request"))

        self.config = {"configurable": {"thread_id": uuid4().hex}}
        for question in ("I have cucumbers, tomatoes, onions and lemon juice. What can I make?",
                         "Which vegetarian dishes can I make with these ingredients?",
                         "Which of those are Pakistani and take less than 15 minutes?"):
            result = await self.turn(question)
            self.assertEqual(self.rows(result)[0]["recipe_id"], "kachumber")
        self.assertEqual(result["tool_arguments"]["diet"], ["vegetarian"])
        self.assertEqual(result["tool_arguments"]["max_time"], 14)
        self.assertIn("You need: cilantro", result["answer"])
        self.assertEqual([row["recipe_id"] for row in self.rows(result)], ["kachumber"])

    async def test_inventory_changes_keep_filters_and_allow_selection(self):
        first = await self.turn("I have kheera, fresh tomatoes, yellow onion and lemon juice. Can you suggest a Pakistani vegan dish under 5 minutes?")
        self.assertEqual(self.rows(first), [])
        self.assertEqual(first["tool_arguments"]["max_time"], 4)
        inclusive = await self.turn("Which of those take 5 minutes or less?")
        self.assertEqual(self.rows(inclusive)[0]["recipe_id"], "kachumber")
        self.assertEqual(inclusive["tool_arguments"]["max_time"], 5)
        added = await self.turn("I also have coriander leaves.")
        self.assertEqual(self.rows(added)[0]["missing"], [])
        self.assertIn("cilantro", self.rows(added)[0]["have"])
        removed = await self.turn("I ran out of cucumbers.")
        self.assertNotIn("kheera", removed["tool_arguments"]["pantry"])
        self.assertEqual(self.rows(removed)[0]["missing"], ["cucumber"])
        self.assertEqual(removed["tool_arguments"]["diet"], ["vegan"])
        self.assertEqual(removed["tool_arguments"]["cuisine"], ["Pakistani"])
        chosen = await self.turn("I'll make the first one.")
        self.assertEqual(chosen["selected_recipe_id"], "kachumber")
        self.assertIn("Dice the tomato", chosen["answer"])
        scaled = await self.turn("Scale it to 8 servings.")
        self.assertEqual(scaled["tool_arguments"], {"recipe_id": "kachumber", "target_servings": 8})
        self.assertIn("240 g cucumber", scaled["answer"])

    async def test_allergy_empty_results_and_recovery(self):
        medical = await self.turn("I have a milk allergy. I have cucumbers, tomatoes, onions, fresh okra and lemon juice. "
                                  "Can you recommend a Pakistani vegetarian dish?")
        self.assertEqual(medical["allergies"], ["milk"])
        self.assertEqual(medical["tool_arguments"]["avoid"], ["milk"])
        self.assertIn("Kachumber", medical["answer"])
        self.assertNotIn("Bhindi Masala", [row["title"] for row in self.rows(medical)])
        self.assertIn("labels and cross-contact", medical["answer"])
        with patch("agent.graph.Client", side_effect=RuntimeError("MCP offline")):
            unavailable = await self.turn("Which of those take less than 15 minutes?")
        self.assertIsNone(unavailable["tool_result"])
        self.assertIn("tool couldn't search", unavailable["answer"])
        recovered = await self.turn("Try again.")
        self.assertEqual(self.rows(recovered)[0]["recipe_id"], "kachumber")
        self.assertEqual(recovered["tool_arguments"]["max_time"], 14)
        self.assertEqual(recovered["tool_arguments"]["avoid"], ["milk"])

        self.config = {"configurable": {"thread_id": uuid4().hex}}
        isolated = await self.turn("Which vegetarian dishes can I make with these ingredients?")
        self.assertEqual(isolated["pending_request"]["detail"], "pantry")
        self.assertFalse(isolated["allergies"])
        self.assertIsNone(isolated["tool_name"])
        no_overlap = await self.turn("I have canned tomatoes. Can you suggest a Pakistani vegan dish in 5 minutes?")
        self.assertEqual(self.rows(no_overlap), [])
        self.assertIn("uses a listed pantry ingredient", no_overlap["answer"])

        self.config = {"configurable": {"thread_id": uuid4().hex}}
        comma_list = await self.turn("kheera, tomatoes, onions, lemon juice")
        self.assertEqual(self.rows(comma_list)[0]["recipe_id"], "kachumber")
        without_cilantro = await self.turn("I have a cilantro allergy. Which of those are vegetarian?")
        self.assertEqual(without_cilantro["tool_arguments"]["exclude_ingredients"], ["cilantro"])
        self.assertNotIn("kachumber", [row["recipe_id"] for row in self.rows(without_cilantro)])
        self.assertIn("packaged product ingredients and cross-contact", without_cilantro["answer"])

    async def test_inventory_and_ingredient_exclusions_in_one_request(self):
        examples = (
            ("What can I cook in 45 minutes with okra without sugar?", ["okra"]),
            ("What can I cook with okra and milk, but no sugar?", ["okra", "milk"]),
        )
        for question, pantry in examples:
            with self.subTest(question=question):
                self.config = {"configurable": {"thread_id": uuid4().hex}}
                result = await self.turn(question)
                rows = self.rows(result)
                self.assertEqual(result["tool_arguments"]["pantry"], pantry)
                self.assertEqual(result["tool_arguments"]["exclude_ingredients"], ["sugar"])
                self.assertTrue(rows)
                for row in rows:
                    self.assertFalse(listed_exclusion_conflicts(
                        get_recipe(row["recipe_id"])["ingredients"], {"sugar"},
                    ))

    async def test_switching_to_catalog_keeps_pantry_filters(self):
        self.assertEqual(self.rows(await self.turn(ORIGINAL))[0]["recipe_id"], "kachumber")
        catalog = await self.turn("I have all the ingredients.")
        self.assertEqual(catalog["action"], "discover_recipes")
        self.assertIsNone(catalog["tool_name"])
        filters = catalog["catalog_filters"]
        self.assertEqual(filters["tags"], ["vegetarian"])
        self.assertEqual([name.casefold() for name in filters["cuisines"]], ["pakistani"])
        self.assertEqual(filters["minutes"], 15)
        self.assertTrue(filters["strict"])
        self.assertIn("Kachumber", catalog["answer"])
        self.assertNotIn("Ensalada Criolla", catalog["answer"])

    async def test_unresolved_product_labels_are_excluded_only_for_medical_screening(self):
        ordinary = await self.turn("I have fresh okra and vegetable oil. Can you suggest a Pakistani dairy-free dish?")
        self.assertIn("bhindi_masala", [row["recipe_id"] for row in self.rows(ordinary)])
        self.assertNotIn("avoid", ordinary["tool_arguments"])
        medical = await self.turn("My guest has a milk allergy. Which of those are vegetarian?")
        self.assertEqual(medical["tool_arguments"]["avoid"], ["milk"])
        self.assertNotIn("bhindi_masala", [row["recipe_id"] for row in self.rows(medical)])
        self.assertIn("labels and cross-contact", medical["answer"])
