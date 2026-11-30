"""Ingredient names and aliases (data/ingredients.json).

Every recipe uses one canonical name per ingredient ("spaghetti").
Users may type an alias ("pasta", "špageti"); normalize() maps it back.
Pantry matching (have / missing) will be added in the next step.
"""
import json
from pathlib import Path

INGREDIENTS_FILE = Path(__file__).resolve().parent.parent / "data" / "ingredients.json"


def load_ingredients() -> dict[str, list[str]]:
    """canonical name -> list of aliases"""
    return json.loads(INGREDIENTS_FILE.read_text(encoding="utf-8"))


def normalize(name: str) -> str | None:
    """Return the canonical ingredient name, or None if it is unknown.
    normalize("Pasta") -> "spaghetti",  normalize("suho meso") -> "smoked beef"
    """
    name = name.strip().lower()
    for canonical, aliases in load_ingredients().items():
        if name == canonical or name in aliases:
            return canonical
    return None
