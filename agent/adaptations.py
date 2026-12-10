"""Apply documented recipe transformations to a fresh canonical batch."""

import re
import json
from functools import lru_cache
from pathlib import Path
from flavor_data import get_recipe
from flavor_data.ingredients import load_ingredients
from flavor_data.semantics import load_rules, replacement_for

MASOOR_DAL_ID = "masoor_dal"
LENTIL_SIMMER_WATER_ML = 770


@lru_cache(maxsize=1)
def diet_variants():
    path = Path(__file__).resolve().parents[1] / "data" / "diet_variants.json"
    return json.loads(path.read_text(encoding="utf-8"))


def apply_diet_variant(base, batch, diet):
    profile = diet_variants()[base["id"]][diet]
    if "ingredients" in profile:
        factor = batch["servings"] / profile["servings"]
        ingredients = [{**item, "quantity": item["quantity"] * factor} for item in profile["ingredients"]]
    else:
        ingredients = [{**item, "name": profile.get("replace", {}).get(item["name"], item["name"])}
                       for item in batch["ingredients"] if item["name"] not in profile.get("omit", ())]
    steps = list(profile.get("steps", base["steps"]))
    for index, value in profile.get("step_edits", {}).items():
        steps[int(index)] = value
    return {**batch, "title": profile.get("title", batch["title"]),
            "ingredients": ingredients, "steps": steps, "adaptation": diet, "diet_variant": diet,
            "variant_allergens": profile.get("allergens", []), "source": profile["source"], "basis": profile["basis"]}


def requested_replacements(recipe_id: str, question: str) -> list[str]:
    if not re.search(r"\b(?:replace|swap|substitute)\b", question, re.I):
        return []
    aliases = load_ingredients()
    return [ingredient for ingredient in load_rules().get(recipe_id, {})
            if any(re.search(rf"\b{re.escape(name)}\b", question, re.I)
                   for name in (ingredient, *aliases.get(ingredient, ())))]


def incompatible_replacement(recipe_id: str, ingredients: list[str], question: str) -> bool:
    """Keep unknown explicitly requested targets from silently becoming a different recipe."""
    target = re.search(r"\b(?:replace|swap|substitute)\b.{0,80}?\b(?:with|for)\s+([^,.!?]+)", question, re.I)
    if not target:
        return False
    requested = re.split(r"\s+(?:for \d|and (?:scale|make|explain)|in\s+)", target[1], maxsplit=1, flags=re.I)[0]
    if re.match(r"^(?:\d|one\b|two\b|three\b|four\b|five\b|ten\b)", requested, re.I):
        return False  # The phrase contains a serving count, not a replacement name.
    accepted_parts = set().union(*(load_rules()[recipe_id][name]["parts"].keys() for name in ingredients))
    return not all(re.search(rf"\b{re.escape(name)}\b", requested, re.I) for name in accepted_parts)


def apply_replacements(recipe: dict, batch: dict, replacements: list[str]) -> dict:
    """Scale first, then apply ratios and merge identical ingredient/unit pairs."""
    steps = list(recipe["steps"])
    ingredients = {}
    sources = []
    for item in batch["ingredients"]:
        name, unit, quantity = item["name"], item["unit"], item["quantity"]
        if name in replacements:
            rule = replacement_for(recipe["id"], name, quantity)
            parts = {replacement["name"]: replacement["quantity"] for replacement in rule["replacements"]}
            display = " and ".join(parts)
            aliases = sorted((name, *load_ingredients().get(name, ())), key=len, reverse=True)
            pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b", re.I)
            steps = [pattern.sub(display, step) for step in steps]
            steps.insert(0, rule["preparation"])
            sources.append(rule["source"])
        else:
            parts = {name: quantity}
        for part, weight in parts.items():
            ingredients[part, unit] = ingredients.get((part, unit), 0) + weight
    return {**batch, "ingredients": [{"name": name, "unit": unit, "quantity": amount}
                                       for (name, unit), amount in ingredients.items()],
            "steps": steps, "adaptation": "documented ingredient replacement", "replacements": replacements,
            "source": sources[0] if sources else None}

def adapt_dairy_free_masoor_dal(
    recipe: dict | str,
    scaled_batch: dict,
    *,
    omit_finishing_fat: bool = False,
) -> dict:
    """Use a fresh scale_recipe result, replacing the finishing butter gram for gram."""
    recipe_id = recipe if isinstance(recipe, str) else recipe["id"]
    if recipe_id != MASOOR_DAL_ID or scaled_batch["recipe_id"] != recipe_id:
        raise ValueError("The dairy-free Masoor Dal adaptation requires a Masoor Dal batch.")
    if isinstance(recipe, str):
        recipe = get_recipe(recipe_id)

    scaled_ingredients = {item["name"]: item for item in scaled_batch["ingredients"]}
    if "butter" not in scaled_ingredients:
        raise ValueError("Start with a fresh scale_recipe result for the original Masoor Dal.")
    frying_oil = scaled_ingredients["vegetable oil"]["quantity"]
    finishing_oil = 0 if omit_finishing_fat else scaled_ingredients["butter"]["quantity"]
    ingredients = [
        {**item, "quantity": frying_oil + finishing_oil} if name == "vegetable oil" else item.copy()
        for name, item in scaled_ingredients.items()
        if name != "butter"
    ]

    factor = scaled_batch["servings"] / recipe["servings"]
    simmer_water = LENTIL_SIMMER_WATER_ML * factor
    remaining_water = scaled_ingredients["water"]["quantity"] - simmer_water
    finish = f"Stir in the remaining {finishing_oil:g} g vegetable oil. " if finishing_oil else ""
    steps = [
        f"Rinse the lentils. Simmer in {simmer_water:g} ml water with the lid ajar for about 30 minutes until soft.",
        f"In another pan heat {frying_oil:g} g vegetable oil and the cumin seeds, then brown the chopped onion "
        "for 7 minutes. Briefly fry the minced garlic and ginger.",
        "Cook the tomato, chili, ground spices and salt in the onion mixture for 3 minutes. "
        f"Stir in the lentils and the remaining {remaining_water:g} ml water.",
        f"Simmer together for 5 minutes. {finish}Take off the heat and add lemon juice and chopped cilantro.",
    ]
    return {**scaled_batch, "ingredients": ingredients, "steps": steps, "adaptation": "dairy-free"}
