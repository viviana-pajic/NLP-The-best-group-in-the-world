import unittest

from agent.pantry import find_discovery_matches, ingredients_in_request, is_pantry_request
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

    def test_discovery_does_not_take_named_lookups_or_pantry(self):
        self.assertIsNone(find_discovery_matches("Suggest a ramen recipe under 15 minutes.", self.recipes))
        self.assertIsNone(find_discovery_matches("What can I cook with onions and tomatoes?", self.recipes))
