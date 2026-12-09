"""Canonical substitution records scoped to the documented recipe."""
import json
from functools import lru_cache
from math import isclose, isfinite
from pathlib import Path

from .allergens import ALLERGEN_MAP_FILE
from .ingredients import load_ingredients, normalize
from .recipes import get_recipe, load_recipes

RULES_PATH = Path(__file__).resolve().parents[1] / "data/substitution_rules.json"


@lru_cache(maxsize=1)
def recipe_knowledge():
    return json.loads(RULES_PATH.with_name("recipe_knowledge.json").read_text(encoding="utf-8"))


def load_rules():
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def ingredient_form(name, unit):
    """Interpret legacy team records where lemon is measured as a liquid."""
    return "lemon juice" if name == "lemon" and unit in {"ml", "l"} else name


def normalized_target(value):
    if value == "no flour":
        return []
    if value == "mixed beef and lamb mince":
        return ["minced beef", "minced lamb"]
    if value == "fresh cabbage leaves":
        return ["cabbage"]
    if canonical := normalize(value):
        return [canonical]
    return [normalize(part) for part in value.split(" and ")]


def ingredient_flags():
    return json.loads(ALLERGEN_MAP_FILE.read_text(encoding="utf-8"))["ingredients"]


def validate_semantics():
    ingredients, flags, rules = load_ingredients(), ingredient_flags(), load_rules()
    seen = set()
    for name, aliases in ingredients.items():
        for alias in (name, *aliases):
            key = alias.strip().casefold()
            if key in seen:
                raise ValueError(f"Ambiguous ingredient alias {alias}")
            seen.add(key)
        if name not in flags:
            raise ValueError(f"Missing allergen mapping for {name}")
    recipes = {r["id"]: r for r in load_recipes()}
    if rules.keys() - recipes.keys():
        raise ValueError("A substitution rule points to an unknown recipe.")
    aliases = set()
    for recipe_id, entry in recipe_knowledge().items():
        stages = entry["stages"]
        keys = {alias.strip().casefold() for alias in entry["aliases"]}
        if (recipe_id not in recipes or len(keys) != len(entry["aliases"]) or keys & aliases
                or any(not 0 < stage["min"] <= stage["max"] for stage in stages)
                or sum(stage["max"] for stage in stages) > recipes[recipe_id]["cooking_time_min"]):
            raise ValueError(f"{recipe_id} has conflicting aliases or inconsistent elapsed time.")
        aliases.update(keys)
    for recipe_id, recipe in recipes.items():
        for substitution in recipe["substitutions"]:
            if any(name not in ingredients for name in normalized_target(substitution["substitute"])):
                raise ValueError(f"{recipe_id} has an unresolved substitution target: {substitution['substitute']}")
        for name, rule in rules.get(recipe_id, {}).items():
            matches = [i for i in recipe["ingredients"] if (i["name"], i["unit"]) == (name, rule["unit"])]
            targets = [set(normalized_target(s["substitute"])) for s in recipe["substitutions"] if s["ingredient"] == name]
            weight = rule["parts"]
            if (len(matches) != 1 or not weight or set(weight) not in targets
                    or not all(isfinite(x) and x > 0 for x in weight.values())
                    or not isclose(sum(weight.values()), 1)
                    or not rule["source"].startswith("https://") or not rule["purpose"] or not rule["preparation"]):
                raise ValueError(f"{recipe_id} has an invalid proportional rule for {name}")


def replacement_for(recipe_id: str, ingredient: str, quantity: float | None = None) -> dict:
    """Apply one documented ratio and expose the replacement allergen evidence."""
    canonical = normalize(ingredient)
    rule = load_rules().get(recipe_id, {}).get(canonical)
    if rule is None:
        raise ValueError("There is no documented proportional substitution for this recipe and ingredient.")
    if quantity is None:
        recipe = get_recipe(recipe_id)
        quantity = next(i["quantity"] for i in recipe["ingredients"] if i["name"] == canonical)
    if not isfinite(quantity) or quantity <= 0:
        raise ValueError("Replacement quantity must be positive and finite.")
    flags = ingredient_flags()
    items = [{"name": name, "quantity": round(quantity * ratio, 6), "allergens": flags[name].get("contains", []),
              "check_label": "check_label" in flags[name]} for name, ratio in rule["parts"].items()]
    return {"recipe_id": recipe_id, "ingredient": canonical, "quantity": quantity, **rule, "replacements": items}
