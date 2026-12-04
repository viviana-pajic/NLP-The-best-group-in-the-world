"""Flavor Chef data layer (owner: Vivi).

Use it from any other part of the project:

    from flavor_data import retrieve, get_recipe, normalize, match_pantry, find_recipes_for_pantry
"""
from .index import build_index, retrieve
from .ingredients import load_ingredients, normalize
from .pantry import find_recipes_for_pantry, match_pantry
from .recipes import get_recipe, load_recipes

__all__ = ["retrieve", "build_index", "get_recipe", "load_recipes", "normalize", "load_ingredients",
           "match_pantry", "find_recipes_for_pantry"]
