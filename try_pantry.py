"""Try pantry matching. Run after build_index.py:  python try_pantry.py"""
from flavor_data import find_recipes_for_pantry, match_pantry

my_pantry = ["pasta", "garlic", "olive oil", "chili flakes", "eggs", "pecorino",
             "dried white beans", "suho meso", "onions", "carrots", "sunflower oil",
             "paprika", "tomato puree", "bay leaves", "tomatoes", "dragon fruit"]
print("My pantry:", my_pantry, "\n")

print("--- What can I cook? ---")
results = find_recipes_for_pantry(my_pantry)
for m in results:
    print(f"{m['title']}  ({m['cooking_time_min']} min)")
    print(f"   have:    {m['have']}")
    print(f"   missing: {m['missing']}")
print("not recognised:", results[0]["unknown_pantry_items"])

print("\n--- Max 25 minutes ---")
for m in find_recipes_for_pantry(my_pantry, question="quick dinner", max_time=25):
    print(f"{m['title']}  ({m['cooking_time_min']} min)  missing: {m['missing']}")

print("\n--- Remove the beans from the pantry and check Bosnian Grah again ---")
smaller = [p for p in my_pantry if p != "dried white beans"]
print("missing:", match_pantry("bosnian_grah", smaller)["missing"])
