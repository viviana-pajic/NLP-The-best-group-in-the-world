"""Report ingredient-based allergen flags for a stored recipe."""

import json
from pathlib import Path

from .recipes import get_recipe

ALLERGEN_MAP_FILE = Path(__file__).resolve().parent.parent / "data" / "ingredient_allergens.json"


def get_allergen_flags(recipe_id: str) -> dict:
    """Return declared tags, ingredient evidence, and product labels to check."""
    recipe = get_recipe(recipe_id)
    ingredient_map = json.loads(ALLERGEN_MAP_FILE.read_text(encoding="utf-8"))["ingredients"]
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
