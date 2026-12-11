"""Pantry matching: which recipes can I cook with what I have?

Tomislav's plan: "Retrieve recipes that fit the user's time and preferences,
then rank candidates by how many ingredients are missing. Show what's on hand
and what's missing."

The ranking is plain Python (no LLM), so the result can be checked:
the LLM explains the result, it does not decide it.
"""
from .ingredients import normalize_pantry_item
from .recipes import get_recipe, load_recipes
from .semantics import ingredient_flags, ingredient_form

# Assumed to be in every kitchen, so never reported as missing.
STAPLES = {"salt", "black pepper", "water"}
SUGAR_INGREDIENTS = {"sugar", "powdered sugar", "dulce de leche"}

# A recipe ingredient that is covered when the pantry has another ingredient.
# Example: whoever has eggs also has egg yolks.
COVERED_BY = {"egg yolk": "eggs", "lemon juice": "lemon"}


def clean_pantry(pantry: list[str]) -> tuple[set[str], list[str]]:
    """Map pantry items (any alias, e.g. "pasta", "luk") to canonical ingredient names.
    Returns (known canonical names, items we did not recognise)."""
    known, unknown = set(), []
    for item in pantry:
        canonical = normalize_pantry_item(item)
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
    return _match_recipe(get_recipe(recipe_id), *clean_pantry(pantry))


def _match_recipe(recipe, have_names, unknown):
    have, missing, staples = [], [], []
    for ingredient in recipe["ingredients"]:
        name = ingredient_form(ingredient["name"], ingredient["unit"])
        if name in STAPLES:
            if name not in have_names:
                staples.append(name)
            continue
        if name in have_names or COVERED_BY.get(name) in have_names:
            have.append(name)
        else:
            missing.append(name)
    return {
        "recipe_id": recipe["id"],
        "title": recipe["title"],
        "cooking_time_min": recipe["cooking_time_min"],
        "cuisine": recipe["cuisine"],
        "dietary_tags": recipe["dietary_tags"],
        "have": have,
        "missing": missing,
        "staples": staples,
        "unknown_pantry_items": unknown,
    }


def find_recipes_for_pantry(pantry: list[str], question: str = "What can I cook for dinner?",
                            max_time: int | None = None, diet: list[str] | None = None,
                            top_n: int = 3, *, cuisine: list[str] | None = None,
                            avoid: list[str] | None = None, exclude_ingredients: list[str] | None = None,
                            candidate_ids: list[str] | None = None) -> list[dict]:
    """Filter the saved corpus and rank recipes with a non-staple pantry match."""
    diets, cuisines, exclusions = set(diet or ()), set(cuisine or ()), set(avoid or ())
    names = {normalize_pantry_item(name) for name in exclude_ingredients or ()}
    if None in names:
        return []
    known, unknown = clean_pantry(pantry)
    candidates = set(candidate_ids) if candidate_ids is not None else None
    matches = [_match_recipe(r, known, unknown) for r in load_recipes()
               if (candidates is None or r["id"] in candidates)
               and matches_constraints(r, max_time, diets, cuisines, exclusions)
               and not listed_exclusion_conflicts(r["ingredients"], names)]
    matches = [match for match in matches if match["have"]]
    matches.sort(key=lambda m: (len(m["missing"]), -len(m["have"]), m["cooking_time_min"], m["title"].casefold()))
    return matches[:top_n]


def listed_exclusion_conflicts(ingredients: list[dict], excluded: set[str]) -> set[str]:
    names = excluded | SUGAR_INGREDIENTS if "sugar" in excluded else excluded
    return names.intersection(item["name"] for item in ingredients)


def matches_constraints(recipe, max_time, diet, cuisine, exclusions):
    if (diet - set(recipe["dietary_tags"]) or (cuisine and recipe["cuisine"] not in cuisine)
            or (max_time is not None and (recipe.get("time_prerequisite") or recipe["cooking_time_min"] > max_time))):
        return False
    if not exclusions:
        return True
    if exclusions.intersection(recipe["allergens"]):
        return False
    flags = ingredient_flags()
    for item in recipe["ingredients"]:
        entry = flags.get(ingredient_form(item["name"], item["unit"]))
        if entry is None or exclusions.intersection(entry.get("contains", ())):
            return False
        if "check_label" in entry and (not entry["check_label"] or exclusions.intersection(entry["check_label"])):
            return False
    return True
