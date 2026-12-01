# Recipe format

One recipe = one JSON file in `data/recipes/`. Copy an existing file (e.g. `spaghetti_aglio_olio.json`) and change it.

```json
{
  "id": "spaghetti_aglio_olio",
  "title": "Spaghetti Aglio e Olio",
  "cuisine": "Italian",
  "servings": 2,
  "cooking_time_min": 17,
  "calories_per_serving": 650,
  "dietary_tags": ["vegan", "vegetarian", "dairy-free"],
  "allergens": ["gluten"],
  "ingredients": [
    {"name": "spaghetti", "quantity": 200, "unit": "g"},
    {"name": "garlic", "quantity": 4, "unit": "clove"}
  ],
  "steps": [
    "Cook the spaghetti in salted boiling water until al dente, about 10 minutes.",
    "Warm the olive oil over low heat and cook the sliced garlic for 3 to 4 minutes."
  ],
  "substitutions": [
    {"ingredient": "spaghetti", "substitute": "gluten-free spaghetti", "note": "Makes the dish gluten-free."}
  ]
}
```

## Rules

| Field | Rule |
|---|---|
| `id` | lowercase with underscores. **File name = id + `.json`** (`greek_salad.json`) |
| `title`, `cuisine` | plain text in English |
| `servings`, `cooking_time_min` | **numbers**: `4`, not `"4 people"`. Cooking time = total minutes, including soaking, resting, rising or chilling |
| `calories_per_serving` | **number**, approximate kcal for one serving, rounded to 10 (see below) |
| `dietary_tags` | only: `vegan`, `vegetarian`, `pescatarian`, `gluten-free`, `dairy-free`, `nut-free`, `high-protein`, `low-carb` |
| `allergens` | only: `gluten`, `eggs`, `milk`, `nuts`, `peanuts`, `soy`, `sesame`, `fish`, `crustaceans`, `celery`, `mustard`. `[]` if none |
| `ingredients` | `name` + `quantity` (number, `0.5` not `"1/2"`) + `unit` |
| `unit` | only: `g`, `kg`, `ml`, `l`, `tsp`, `tbsp`, `piece`, `clove`, `pinch` (no cups) |
| ingredient `name` | simple lowercase base name (`"garlic"`, not `"2 fresh garlic cloves, minced"`). How to cut it goes into the steps. **Must exist in `data/ingredients.json`** |
| `steps` | one action per step, with times and temperatures ("Simmer for 30 minutes") |
| `substitutions` | at least 1 per recipe. `ingredient` must be one of this recipe's ingredients |

## Calories

`calories_per_serving` = (sum of the kcal of all ingredients) / `servings`, rounded to 10.
Use standard nutrition values per 100 g (e.g. USDA FoodData Central) and normal weights
(1 onion ≈ 150 g, 1 egg ≈ 50 g, 1 tbsp oil ≈ 13.5 g, 1 clove garlic ≈ 4 g).
It is an estimate: syrups and frying oil that are not fully eaten are still counted.

## New ingredient?

Add it to `data/ingredients.json` as `"canonical name": ["alias", "alias"]`, for example:

```json
"feta": ["feta cheese", "sir feta"],
```

Aliases = other ways people say it (other languages, plural, brand-free names). Each alias may belong to only one ingredient.

## Check your recipes

```bash
python build_index.py
```

If something is wrong, it lists every problem with the file name, for example:

```
- greek_salad.json: 'servings' must be a number, not "2 people"
- greek_salad.json: ingredient 'feta' is not in data/ingredients.json
```

## Variety (45 recipes in total)

Mix cuisines, several vegan / vegetarian / gluten-free recipes, several under 20 minutes, and recipes that **share ingredients** (that makes pantry matching meaningful). Every recipe needs a real source or is our own. Note it in the GenAI log if AI helped write it.
