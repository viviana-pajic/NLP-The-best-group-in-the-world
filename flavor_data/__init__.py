"""Flavor Chef data layer (owner: Vivi).

Use it from any other part of the project:

    from flavor_data import retrieve, get_recipe, normalize, load_recipes
"""
from .index import build_index, retrieve
from .ingredients import load_ingredients, normalize
from .recipes import get_recipe, load_recipes

__all__ = ["retrieve", "build_index", "get_recipe", "load_recipes", "normalize", "load_ingredients"]
