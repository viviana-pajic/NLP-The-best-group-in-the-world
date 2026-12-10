import unittest

from agent.guardrails import (
    declared_allergens,
    ingredient_allergen_conflicts,
    mentioned_allergen_conflicts,
    split_allergy_declaration,
    unsafe_allergen_recommendation,
)


class AllergyRuleTests(unittest.TestCase):
    def test_explicit_declarations_use_canonical_exclusions(self):
        cases = {
            "I am allergic to milk.": {"milk"},
            "I’m allergic to dairy, eggs, and peanuts.": {"milk", "eggs", "peanuts"},
            "My child has a dairy allergy.": {"milk"},
            "Our guest is allergic to tree nuts. What can we cook?": {"nuts"},
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(declared_allergens(text), expected)

    def test_questions_negation_and_preferences_do_not_declare_an_allergy(self):
        for text in (
            "Is ghee safe for someone with a milk allergy?",
            "I am allergic to milk?",
            "I am not allergic to dairy.",
            "I'm not allergic to milk, but I want dinner in under 25 minutes.",
            "Can you make it dairy-free?",
            "I prefer to cook without milk.",
        ):
            with self.subTest(text=text):
                self.assertFalse(declared_allergens(text))

    def test_declaration_keeps_its_following_request(self):
        cases = (
            ("I'm allergic to milk, but I want to cook something in under 25 minutes",
             {"milk"}, "I want to cook something in under 25 minutes"),
            ("I'm allergic to dairy, eggs, and peanuts, so could you suggest dinner?",
             {"milk", "eggs", "peanuts"}, "could you suggest dinner?"),
            ("My child has a dairy allergy. What can we cook?",
             {"milk"}, "What can we cook?"),
            ("I’m allergic to milk!", {"milk"}, ""),
            ("I am allergic to milk? Can I use ghee?", set(), "I am allergic to milk? Can I use ghee?"),
        )
        for text, expected, remaining in cases:
            with self.subTest(text=text):
                self.assertEqual(split_allergy_declaration(text), (expected, remaining))
                self.assertEqual(declared_allergens(text), expected)

    def test_conflicts_resolve_known_aliases_without_matching_their_substrings(self):
        self.assertEqual(
            ingredient_allergen_conflicts(["Clarified butter", "heavy cream", "olive oil"], {"milk"}),
            {"ghee": ("milk",), "liquid whipping cream": ("milk",)},
        )
        self.assertEqual(
            mentioned_allergen_conflicts("Can I use clarified butter with my milk allergy?", {"milk"}),
            {"ghee": ("milk",)},
        )
        self.assertEqual(
            mentioned_allergen_conflicts("Can I use vegan mozzarella or butternut squash?", {"milk"}),
            {},
        )

    def test_known_conflicts_in_advice_or_quantities_are_blocked(self):
        for text in (
            "Yes, substitute ghee for the oil.",
            "Use 14 g clarified butter.",
            "Substitute ghee for the butter.",
            "- 28.5 g butter",
            "Replace butter with heavy cream.",
            "Avoid butter but use ghee.",
            "I cannot verify this, so you can use ghee.",
            "Ghee does not contain milk.",
            "It is safe for someone with a milk allergy.",
        ):
            with self.subTest(text=text):
                self.assertTrue(unsafe_allergen_recommendation(text, {"milk"}))

    def test_cautions_and_omissions_can_name_the_conflicting_ingredient(self):
        for text in (
            "Avoid ghee. Ghee contains milk.",
            "I cannot verify whether you can use ghee.",
            "I wouldn't use ghee.",
            "I don't suggest using ghee.",
            "Ghee is not safe for someone with a milk allergy.",
            "I can't confirm it's safe for your milk allergy.",
            "Replace butter with vegetable oil.",
            "Use vegetable oil instead of butter.",
            "Substitute vegetable oil for the butter.",
            "- **butter → vegetable oil**. Use 14 g vegetable oil.",
            "**Allergens listed for the recipe** · milk. Ingredient evidence · milk from ghee.",
        ):
            with self.subTest(text=text):
                self.assertFalse(unsafe_allergen_recommendation(text, {"milk"}))
