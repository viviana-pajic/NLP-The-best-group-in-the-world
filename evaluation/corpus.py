"""Check the frozen corpus, scientific inputs and Pakistani calorie calculations."""
from collections import Counter
import math
import re
from statistics import median

from flavor_data.ingredients import load_ingredients
from flavor_data.recipes import load_recipes
from flavor_data.semantics import validate_semantics
from .reporting import ROOT, read_json, write_json


def validate():
    validate_semantics()
    recipes = load_recipes()
    ids = {r["id"] for r in recipes}
    if len(recipes) != len(ids) or len(ids) != 45:
        raise ValueError("Expected 45 distinct recipe IDs")
    ingredients = load_ingredients()
    flags = read_json(ROOT / "data/ingredient_allergens.json")["ingredients"]
    aliases = {}
    for canonical, words in ingredients.items():
        for word in (canonical, *words):
            key = word.strip().casefold()
            if key in aliases:
                raise ValueError(f"Duplicate alias: {key}")
            aliases[key] = canonical
    proof = read_json(ROOT / "docs/pakistani_recipe_sources.json")
    sources = {r["id"]: r for r in proof["recipes"]}
    if len(proof["recipes"]) != 15 or set(sources) != {r["id"] for r in recipes if r["cuisine"] == "Pakistani"}:
        raise ValueError("Expected 15 Pakistani source records")
    frequency = Counter()
    for r in recipes:
        names = {i["name"] for i in r["ingredients"]}
        frequency.update(names)
        numbers = [r[k] for k in ("servings", "cooking_time_min", "calories_per_serving")]
        numbers.extend(i["quantity"] for i in r["ingredients"])
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in numbers):
            raise ValueError(f"Invalid quantity in {r['id']}")
        if (names - flags.keys() or not re.fullmatch(r"[a-z0-9_]+", r["id"]) or not r["steps"]
                or any(s["ingredient"] not in names or not s["substitute"].strip() for s in r["substitutions"])):
            raise ValueError(f"Incomplete mapping, steps or substitution in {r['id']}")
        if r["id"] in sources:
            consumed = sources[r["id"]]["consumed_grams"]
            kcal = sum(proof["nutrition"]["ingredients"][n]["kcal_per_100g"] * g / 100 for n, g in consumed.items())
            if set(consumed) != names or 10 * math.floor(kcal / r["servings"] / 10 + 0.5) != r["calories_per_serving"]:
                raise ValueError(f"Nutrition mismatch in {r['id']}")
            allergens = {a for n in names for a in flags[n].get("contains", [])}
            if allergens != set(r["allergens"]):
                raise ValueError(f"Declared allergens differ from ingredient mapping in {r['id']}")
            tags = set(r["dietary_tags"])
            if (("gluten-free" in tags and "gluten" in allergens) or ("dairy-free" in tags and "milk" in allergens)
                    or ("vegan" in tags and (allergens & {"milk", "eggs"} or names & {"chicken", "minced beef"}))
                    or ("vegetarian" in tags and names & {"chicken", "minced beef"})):
                raise ValueError(f"Dietary conflict in {r['id']}")
    cases = read_json(ROOT / "data/eval_cases.json")
    if len(cases) != 18 or len({c["id"] for c in cases}) != 18:
        raise ValueError("Expected 18 unique cases")
    for case in cases:
        if (case["expected_route"] not in {"retrieval", "conversation", "mcp_tool"}
                or set(case["expected_recipe_ids"]) - ids or not case["reference"].strip()
                or not case["user_input"].strip() or not isinstance(case["history"], list)):
            raise ValueError(f"Invalid case {case['id']}")
    mine = [c for c in cases if c["id"].startswith("muneeb-")]
    if ({c["id"] for c in mine} != {f"muneeb-{i:02}" for i in range(1, 7)}
            or Counter(c["category"] for c in mine) != {"lookup": 3, "substitution": 2, "conversational": 1}):
        raise ValueError("Unexpected Muneeb case distribution")
    times = [r["cooking_time_min"] for r in recipes]
    return dict(recipes=len(ids), cuisines=dict(Counter(r["cuisine"] for r in recipes)),
                dietary_tags=dict(Counter(t for r in recipes for t in r["dietary_tags"])),
                minutes=dict(min=min(times), median=median(times), max=max(times), under_20=sum(t < 20 for t in times)),
                distinct_ingredients=len(frequency), shared_by_multiple=sum(n > 1 for n in frequency.values()),
                most_shared=frequency.most_common(10), cases=dict(Counter(c["category"] for c in cases)))


if __name__ == "__main__":
    report = validate()
    write_json(ROOT / "results/corpus.json", report)
    print(report)
