"""Scale the ingredient quantities of a recipe to a new serving count."""

from math import inf

from flavor_data import get_recipe


def _validate_servings(value: int | float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < inf:
        raise ValueError(f"{name} must be a positive, finite number.")


def scale_recipe(recipe_id: str, target_servings: int | float) -> dict:
    """Return the recipe ID, title, target servings, and scaled ingredients."""
    _validate_servings(target_servings, "Target servings")
    recipe = get_recipe(recipe_id)
    original_servings = recipe["servings"]
    _validate_servings(original_servings, "Original servings")

    factor = target_servings / original_servings
    ingredients = []
    for ingredient in recipe["ingredients"]:
        scaled_quantity = ingredient["quantity"] * factor
        ingredients.append({**ingredient, "quantity": scaled_quantity})

    return {
        "recipe_id": recipe["id"],
        "title": recipe["title"],
        "servings": target_servings,
        "ingredients": ingredients,
    }
