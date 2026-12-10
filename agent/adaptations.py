"""Apply the saved dairy-free Masoor Dal option to a scaled recipe batch."""

from flavor_data import get_recipe

MASOOR_DAL_ID = "masoor_dal"
LENTIL_SIMMER_WATER_ML = 770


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
