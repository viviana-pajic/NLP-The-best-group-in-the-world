"""Pantry matching: which recipes can I cook with what I have?

Tomislav's plan: "Retrieve recipes that fit the user's time and preferences,
then rank candidates by how many ingredients are missing. Show what's on hand
and what's missing."

The ranking is plain Python (no LLM), so the result can be checked:
the LLM explains the result, it does not decide it.
"""
from .index import retrieve
from .ingredients import normalize
from .recipes import get_recipe
from .semantics import ingredient_form

# Assumed to be in every kitchen, so never reported as missing.
STAPLES = {"salt", "black pepper", "water"}

# A recipe ingredient that is covered when the pantry has another ingredient.
# Example: whoever has eggs also has egg yolks.
COVERED_BY = {"egg yolk": "eggs", "lemon juice": "lemon"}


def clean_pantry(pantry: list[str]) -> tuple[set[str], list[str]]:
    """Map pantry items (any alias, e.g. "pasta", "luk") to canonical ingredient names.
    Returns (known canonical names, items we did not recognise)."""
    known, unknown = set(), []
    for item in pantry:
        canonical = normalize(item)
        if canonical:
            known.add(canonical)
        else:
            unknown.append(item)
    return known, unknown


def match_pantry(recipe_id: str, pantry: list[str]) -> dict:
    """Compare one recipe with the pantry.

    match_pantry("spaghetti_aglio_olio", ["pasta", "garlic", "olive oil"])
    -> {"recipe_id": "spaghetti_aglio_olio", "title": "Spaghetti Aglio e Olio",
        "cooking_time_min": 17,
        "have": ["spaghetti", "olive oil", "garlic"],
        "missing": ["chili flakes", "parsley"],
        "unknown_pantry_items": []}
    """
    recipe = get_recipe(recipe_id)
    have_names, unknown = clean_pantry(pantry)
    have, missing = [], []
    for ingredient in recipe["ingredients"]:
        name = ingredient_form(ingredient["name"], ingredient["unit"])
        if name in STAPLES:
            continue
        if name in have_names or COVERED_BY.get(name) in have_names:
            have.append(name)
        else:
            missing.append(name)
    return {
        "recipe_id": recipe["id"],
        "title": recipe["title"],
        "cooking_time_min": recipe["cooking_time_min"],
        "have": have,
        "missing": missing,
        "unknown_pantry_items": unknown,
    }


def find_recipes_for_pantry(pantry: list[str], question: str = "What can I cook for dinner?",
                            max_time: int | None = None, diet: list[str] | None = None,
                            top_n: int = 3) -> list[dict]:
    """Pantry-to-dinner: "What can I cook in 25 minutes with what I have?"

    1. Retrieve recipes that fit the question, time and diet (vector search + metadata filters).
    2. Rank them by how many ingredients are missing (fewest first),
       then by cooking time (quickest first).

    find_recipes_for_pantry(["pasta", "garlic", "olive oil"], max_time=25)
    -> list of match_pantry() results, best first
    """
    hits = retrieve(question, strategy="section", top_k=40, diet=diet, max_time=max_time)
    recipe_ids = list(dict.fromkeys(hit["recipe_id"] for hit in hits))  # unique, keep order
    matches = [match_pantry(recipe_id, pantry) for recipe_id in recipe_ids]
    matches.sort(key=lambda m: (len(m["missing"]), m["cooking_time_min"]))
    return matches[:top_n]
