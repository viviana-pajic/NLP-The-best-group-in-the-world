"""Report ingredient-based allergen flags for a stored recipe."""

import json
from pathlib import Path

from .recipes import get_recipe

ALLERGEN_MAP_FILE = Path(__file__).resolve().parent.parent / "data" / "ingredient_allergens.json"


def get_allergen_flags(recipe_id: str) -> dict:
    """Return declared tags, ingredient evidence, and product labels to check."""
    ingredient_map = json.loads(ALLERGEN_MAP_FILE.read_text(encoding="utf-8"))["ingredients"]
    return _recipe_flags(get_recipe(recipe_id), ingredient_map)


def _recipe_flags(recipe: dict, ingredient_map: dict) -> dict:
    contains = {}
    check_label = {}
    unmapped = []

    for name in dict.fromkeys(ingredient["name"] for ingredient in recipe["ingredients"]):
        entry = ingredient_map.get(name)
        if entry is None:
            unmapped.append(name)
            continue

        for allergen in entry.get("contains", []):
            contains.setdefault(allergen, []).append(name)
        if "check_label" in entry:
            check_label[name] = entry["check_label"]

    return {
        "recipe_id": recipe["id"],
        "declared": recipe["allergens"],
        "contains": contains,
        "check_label": check_label,
        "unmapped": unmapped,
    }


def screen_recipes_for_allergens(
    recipes: list[dict], allergens: list[str],
) -> tuple[list[dict], list[tuple[dict, list[str]]]]:
    """Omit known conflicts and separate recipes with unresolved ingredient labels."""
    excluded = set(allergens)
    if not excluded or not recipes:
        return recipes, []

    ingredient_map = json.loads(ALLERGEN_MAP_FILE.read_text(encoding="utf-8"))["ingredients"]
    matches, needs_check = [], []
    for recipe in recipes:
        flags = _recipe_flags(recipe, ingredient_map)
        if excluded.intersection(flags["declared"]) or excluded.intersection(flags["contains"]):
            continue
        checks = set(flags["unmapped"])
        checks.update(name for name, possible in flags["check_label"].items()
                      if not possible or excluded.intersection(possible))
        if checks:
            needs_check.append((recipe, sorted(checks)))
        else:
            matches.append(recipe)
    return matches, needs_check
