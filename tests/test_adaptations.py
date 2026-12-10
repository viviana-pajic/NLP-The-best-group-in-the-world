import unittest

from agent.adaptations import adapt_dairy_free_masoor_dal
from flavor_data import get_recipe
from mcp_server.scaling import scale_recipe


class MasoorDalAdaptationTests(unittest.TestCase):
    def test_ten_servings_adapt_ingredients_and_steps_without_changing_original(self):
        recipe = get_recipe("masoor_dal")
        scaled = scale_recipe(recipe["id"], 10)
        adapted = adapt_dairy_free_masoor_dal(recipe, scaled)

        ingredients = {item["name"]: item["quantity"] for item in adapted["ingredients"]}
        self.assertEqual(adapted["servings"], 10)
        self.assertEqual(adapted["adaptation"], "dairy-free")
        self.assertEqual(ingredients["split red lentils"], 475)
        self.assertEqual(ingredients["water"], 2512.5)
        self.assertEqual(ingredients["vegetable oil"], 170)
        self.assertNotIn("butter", ingredients)
        self.assertNotIn("butter", " ".join(adapted["steps"]))
        expected = ("1925 ml", "135 g vegetable oil", "587.5 ml", "35 g vegetable oil")
        for text, step in zip(expected, adapted["steps"], strict=True):
            self.assertIn(text, step)
        self.assertEqual(scaled, scale_recipe(recipe["id"], 10))
        self.assertEqual(recipe, get_recipe(recipe["id"]))

    def test_eight_and_twelve_servings_use_fresh_canonical_batches(self):
        for count, oil, water, simmer_water in ((8, 136, 2010, 1540), (12, 204, 3015, 2310)):
            with self.subTest(servings=count):
                scaled = scale_recipe("masoor_dal", count)
                adapted = adapt_dairy_free_masoor_dal("masoor_dal", scaled)
                ingredients = {item["name"]: item["quantity"] for item in adapted["ingredients"]}
                self.assertEqual(ingredients["vegetable oil"], oil)
                self.assertEqual(ingredients["water"], water)
                self.assertIn(f"{simmer_water} ml", adapted["steps"][0])
                self.assertIn(f"{water - simmer_water} ml", adapted["steps"][2])

    def test_omitting_the_finishing_fat_preserves_the_original_cooking_oil(self):
        scaled = scale_recipe("masoor_dal", 10)
        adapted = adapt_dairy_free_masoor_dal("masoor_dal", scaled, omit_finishing_fat=True)
        oil = next(item for item in adapted["ingredients"] if item["name"] == "vegetable oil")
        self.assertEqual(oil["quantity"], 135)
        self.assertNotIn("oil", adapted["steps"][-1])
        self.assertNotIn("butter", " ".join(adapted["steps"]))

    def test_a_previously_adapted_batch_cannot_be_used_as_the_source(self):
        scaled = scale_recipe("masoor_dal", 8)
        adapted = adapt_dairy_free_masoor_dal("masoor_dal", scaled)
        with self.assertRaisesRegex(ValueError, "fresh scale_recipe result"):
            adapt_dairy_free_masoor_dal("masoor_dal", adapted, omit_finishing_fat=True)
