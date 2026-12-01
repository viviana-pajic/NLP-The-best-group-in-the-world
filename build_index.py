"""Check all recipes and build the Chroma vector store.
Run again every time a recipe or data/ingredients.json changes.

    python build_index.py
"""
from flavor_data.index import FIXED_CHUNK_SIZE, FIXED_OVERLAP, STRATEGIES, build_index
from flavor_data.recipes import load_recipes

try:
    recipes = load_recipes()
except ValueError as problems:
    print(problems)
    raise SystemExit(1)

print(f"{len(recipes)} recipes OK")
for strategy in STRATEGIES:
    print(f"building '{strategy}' ...", end=" ", flush=True)
    print(f"{build_index(strategy)} chunks")
print(f"(fixed = {FIXED_CHUNK_SIZE} tokens per chunk, {FIXED_OVERLAP} overlap)")
