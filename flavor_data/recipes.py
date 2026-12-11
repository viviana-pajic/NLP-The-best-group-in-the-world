"""Load and check the recipe JSON files, and turn a recipe into text."""
import json
from functools import lru_cache
from math import isfinite
from pathlib import Path

from .ingredients import load_ingredients

RECIPE_DIR = Path(__file__).resolve().parent.parent / "data" / "recipes"


@lru_cache(maxsize=1)
def publisher_links():
    links = {}
    docs = RECIPE_DIR.parents[1] / "docs"
    for filename in ("pakistani_recipe_sources.json", "argentinian_recipe_sources.json"):
        ledger = json.loads((docs / filename).read_text(encoding="utf-8"))
        for item in ledger["recipes"]:
            links[item.get("id") or item["recipe_id"]] = item.get("url") or item["source_url"]
    return links

REQUIRED_FIELDS = ["id", "title", "cuisine", "servings", "cooking_time_min", "calories_per_serving",
                   "dietary_tags", "allergens", "ingredients", "steps", "substitutions"]
DIETARY_TAGS = ["vegan", "vegetarian", "pescatarian", "gluten-free", "dairy-free",
                "nut-free", "high-protein", "low-carb"]
ALLERGENS = ["gluten", "eggs", "milk", "nuts", "peanuts", "soy", "sesame", "fish",
             "crustaceans", "celery", "mustard"]
UNITS = ["g", "kg", "ml", "l", "tsp", "tbsp", "piece", "clove", "pinch"]


def check_recipe(recipe: dict, file_name: str) -> list[str]:
    """Return a list of problems (empty list = recipe is OK)."""
    problems = [f"{file_name}: missing field '{f}'" for f in REQUIRED_FIELDS if f not in recipe]
    if problems:
        return problems

    if file_name != recipe["id"] + ".json":
        problems.append(f"{file_name}: file name must be '{recipe['id']}.json'")
    for field in ("servings", "cooking_time_min", "calories_per_serving"):
        value = recipe[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            problems.append(f"{file_name}: '{field}' must be a positive finite number")
    if "time_prerequisite" in recipe and (not isinstance(recipe["time_prerequisite"], str) or not recipe["time_prerequisite"].strip()):
        problems.append(f"{file_name}: 'time_prerequisite' must be a non-empty description")
    for tag in recipe["dietary_tags"]:
        if tag not in DIETARY_TAGS:
            problems.append(f"{file_name}: unknown dietary tag '{tag}'")
    for allergen in recipe["allergens"]:
        if allergen not in ALLERGENS:
            problems.append(f"{file_name}: unknown allergen '{allergen}'")

    if not recipe["substitutions"]:
        problems.append(f"{file_name}: add at least 1 substitution")

    known = load_ingredients()
    for ing in recipe["ingredients"]:
        name = ing.get("name")
        if name not in known:
            problems.append(f"{file_name}: ingredient '{name}' is not in data/ingredients.json")
        if ing.get("unit") not in UNITS:
            problems.append(f"{file_name}: '{name}' has unit '{ing.get('unit')}', allowed: {UNITS}")
        quantity = ing.get("quantity")
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or not isfinite(quantity) or quantity <= 0:
            problems.append(f"{file_name}: '{name}' quantity must be a positive finite number")
    return problems


def load_recipes() -> list[dict]:
    """Load all recipes. Stops with a clear list of problems if any file is wrong."""
    recipes, problems = [], []
    for path in sorted(RECIPE_DIR.glob("*.json")):
        try:
            recipe = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            problems.append(f"{path.name}: not valid JSON (line {e.lineno}: {e.msg})")
            continue
        problems += check_recipe(recipe, path.name)
        recipes.append(recipe)
    if problems:
        raise ValueError("Fix these problems first:\n  - " + "\n  - ".join(problems))
    return recipes


def get_recipe(recipe_id: str) -> dict:
    """One full recipe with quantities (used by the MCP scale_recipe tool)."""
    for recipe in load_recipes():
        if recipe["id"] == recipe_id:
            return recipe
    raise KeyError(f"No recipe with id '{recipe_id}'")


def _number(x) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def recipe_sections(recipe: dict) -> dict[str, str]:
    """The recipe as text, one block per section.
    Every block starts with the recipe title, so a chunk always says which recipe it is from."""
    title = recipe["title"]
    tags = ", ".join(recipe["dietary_tags"]) or "none"
    allergens = ", ".join(recipe["allergens"]) or "none"
    prerequisite = f"{recipe['time_prerequisite']} " if recipe.get("time_prerequisite") else ""
    return {
        "overview": f"{title}. {recipe['cuisine']} dish. Serves {recipe['servings']}. "
                    f"Cooking time: {_number(recipe['cooking_time_min'])} minutes. {prerequisite}"
                    f"About {_number(recipe['calories_per_serving'])} kcal per serving. "
                    f"Dietary: {tags}. Allergens: {allergens}.",
        "ingredients": f"Ingredients for {title} (serves {recipe['servings']}):\n" + "\n".join(
            f"- {_number(i['quantity'])} {i['unit']} {i['name']}" for i in recipe["ingredients"]),
        "steps": f"Steps for {title}:\n" + "\n".join(
            f"{n}. {step}" for n, step in enumerate(recipe["steps"], start=1)),
        "substitutions": f"Substitutions for {title}:\n" + "\n".join(
            f"- Instead of {s['ingredient']} use {s['substitute']}. {s.get('note', '')}".strip()
            for s in recipe["substitutions"]),
    }


def recipe_text(recipe: dict) -> str:
    """The whole recipe as one text (input for fixed-size chunking)."""
    return "\n\n".join(recipe_sections(recipe).values())
