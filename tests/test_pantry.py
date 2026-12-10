import unittest

from agent.pantry import find_discovery_matches, ingredients_in_request, is_pantry_request, looks_like_discovery
from flavor_data.recipes import load_recipes


class PantryRequestsTests(unittest.TestCase):
    def test_pantry_declaration_and_reference_in_one_turn(self):
        question = (
            "I have cucumber, tomatoes, onions and lemon juice at home. "
            "What can I make with these ingredients?"
        )
        self.assertTrue(is_pantry_request(question))
        self.assertEqual(ingredients_in_request(question), ["cucumber", "tomatoes", "onions", "lemon juice"])

    def test_pantry_direct_and_missing_items(self):
        self.assertEqual(ingredients_in_request("What can I cook in 25 minutes with pasta and olive oil?"),
                         ["pasta", "olive oil"])
        question = "What can I cook in 25 minutes with what I have?"
        self.assertTrue(is_pantry_request(question))
        self.assertEqual(ingredients_in_request(question), [])


class RecipeDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipes = load_recipes()

    def test_pakistani_vegetarian_discovery(self):
        question = "Suggest a vegetarian Pakistani recipe that I can prepare in under 15 minutes."
        self.assertFalse(is_pantry_request(question))
        self.assertEqual([recipe["id"] for recipe in find_discovery_matches(question, self.recipes)],
                         ["kachumber", "sweet_lassi", "doodh_chai", "mint_raita"])

    def test_time_boundaries(self):
        self.assertEqual(find_discovery_matches("Suggest a Pakistani recipe under 5 minutes.", self.recipes), [])
        self.assertEqual([recipe["id"] for recipe in find_discovery_matches(
            "Suggest a Pakistani recipe in at most 5 minutes.", self.recipes)], ["kachumber", "sweet_lassi"])

    def test_full_catalog_requests(self):
        for question in ("List all the recipes you have", "What recipes do you have?"):
            with self.subTest(question=question):
                self.assertTrue(looks_like_discovery(question))
                matches = find_discovery_matches(question, self.recipes)
                self.assertCountEqual([recipe["id"] for recipe in matches], [recipe["id"] for recipe in self.recipes])

    def test_list_recipes_with_natural_cooking_time(self):
        for question, includes_boundary in (
            ("list all the recipes that take less than 30 minutes to cook", False),
            ("List all the recipes that take 30 minutes or less to cook", True),
        ):
            with self.subTest(question=question):
                self.assertTrue(looks_like_discovery(question))
                matches = find_discovery_matches(question, self.recipes)
                expected = [
                    recipe["id"] for recipe in self.recipes
                    if not recipe.get("time_prerequisite")
                    and (recipe["cooking_time_min"] < 30
                         or (includes_boundary and recipe["cooking_time_min"] == 30))
                ]
                self.assertCountEqual([recipe["id"] for recipe in matches], expected)

    def test_timing_prerequisites_are_excluded_only_when_bounded(self):
        bounded = find_discovery_matches("List all Bosnian recipes under 120 minutes", self.recipes)
        unbounded = find_discovery_matches("List all Bosnian recipes", self.recipes)
        self.assertNotIn("bosnian_grah", [recipe["id"] for recipe in bounded])
        self.assertIn("bosnian_grah", [recipe["id"] for recipe in unbounded])

    def test_time_only_cooking_objective(self):
        question = "I want to cook something in under 25 minutes"
        self.assertTrue(looks_like_discovery(question))
        self.assertFalse(is_pantry_request(question))
        matches = find_discovery_matches(question, self.recipes)
        expected = [recipe["id"] for recipe in self.recipes
                    if recipe["cooking_time_min"] < 25 and not recipe.get("time_prerequisite")]
        self.assertCountEqual([recipe["id"] for recipe in matches], expected)

    def test_discovery_does_not_take_named_lookups_or_pantry(self):
        self.assertIsNone(find_discovery_matches("Suggest a ramen recipe under 15 minutes.", self.recipes))
        self.assertIsNone(find_discovery_matches("What can I cook with onions and tomatoes?", self.recipes))
        self.assertIsNone(find_discovery_matches("Under 30 minutes", self.recipes))
