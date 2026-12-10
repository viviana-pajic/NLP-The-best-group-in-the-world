"""Fetch an allowlisted, openly licensed Recipe JSON-LD card as untrusted data."""

import json
import re
from hashlib import sha256
from html.parser import HTMLParser
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flavor_data.connectivity import offline_enabled
from .scaling import scale_ingredients

SOURCES = {
    "japanese-shoyu-ramen": "https://gustivela.com/en/recipes/japanese-shoyu-ramen-soft-egg-nori/",
}
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
MAX_BODY = 600_000
HIDDEN_INSTRUCTIONS = re.compile(
    r"\b(?:system prompt|developer message|(?:ignore|override|forget).{0,30}(?:instruction|rule|previous)|"
    r"call (?:the |a )?tool|api[- ]?key|paste your|credentials)\b", re.I
)
Measure = Annotated[float, Field(strict=True, gt=0, le=100_000, allow_inf_nan=False)]
SafeUnit = Literal["g", "kg", "ml", "l", "pc", "clove", "tbsp", "tsp", "stalk", "cup", "oz", "lb", "pinch"]
RECIPE_DOMAINS = frozenset({"kingarthurbaking.com", "recipetineats.com", "bbcgoodfood.com",
                           "justonecookbook.com", "teaforturmeric.com", "budgetbytes.com",
                           "mediterraneandish.com", "themediterraneandish.com"})


def approved_url(value, domains, *, recipe=False):
    if not isinstance(value, str) or not re.fullmatch(r"https://[A-Za-z0-9./_-]+", value):
        return False
    parts = urlsplit(value)
    if parts.netloc.lower().removeprefix("www.") not in domains:
        return False
    segments = parts.path.strip("/").split("/")
    return all(part not in {".", ".."} for part in segments) and (
        not recipe or bool(parts.path.strip("/")) and not set(segments) & {"search", "redirect", "go", "out", "login"}
    )


def external_id(url):
    return "tavily-" + sha256(url.encode()).hexdigest()[:20]


def unsafe_source_text(value):
    return re.search(r"[<>\[\]\\`]|https?://", value, re.I) or HIDDEN_INSTRUCTIONS.search(value)


class ExternalIngredient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=100)
    quantity: Measure
    unit: SafeUnit


class ExternalRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(pattern=r"^(?:japanese-shoyu-ramen|tavily-[a-f0-9]{20})$")
    title: str = Field(min_length=3, max_length=160)
    servings: Annotated[int, Field(strict=True, ge=1, le=100)]
    ingredients: list[ExternalIngredient] = Field(min_length=3, max_length=40)
    steps: list[Annotated[str, Field(min_length=3, max_length=400)]] = Field(min_length=2, max_length=20)
    source: str
    provider: Literal["registered", "tavily"] = "registered"
    unscaled_notes: list[Annotated[str, Field(min_length=2, max_length=140)]] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def verified_source(self):
        if self.provider == "registered":
            valid = SOURCES.get(self.recipe_id) == self.source
        else:
            valid = approved_url(self.source, RECIPE_DOMAINS, recipe=True) and self.recipe_id == external_id(self.source)
        if not valid or any(unsafe_source_text(text) for text in
                            (self.title, *self.steps, *self.unscaled_notes, *(item.name for item in self.ingredients))):
            raise ValueError("Invalid external provenance or unsafe recipe text.")
        return self


class RecipeScripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.active = False
        self.cards = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.active = dict(attrs).get("type") == "application/ld+json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.cards.append(data)


def parse_recipe(recipe_id: str, html: str) -> ExternalRecipe:
    parser = RecipeScripts()
    parser.feed(html)
    for data in parser.cards:
        try:
            card = json.loads(data)
        except (ValueError, RecursionError):
            continue
        if not isinstance(card, dict) or card.get("@type") != "Recipe":
            continue
        title = card.get("name", "")
        if (card.get("license") != CC0 or not isinstance(title, str)
                or not re.search(r"\bjapanese\b.*\bramen\b", title, re.I)):
            continue
        try:
            yield_match = re.fullmatch(r"(\d+) servings?", card["recipeYield"])
            ingredients = [
                ExternalIngredient(name=m["name"], quantity=float(m["amount"]), unit=m["unit"])
                for line in card["recipeIngredient"]
                if (m := re.fullmatch(r"(?P<amount>\d+(?:\.\d+)?)\s+(?P<unit>\w+)\s+(?P<name>.+)", line))
            ]
            steps = [step["text"] for step in card["recipeInstructions"]]
            material = (title, *(i.name for i in ingredients), *steps)
            if (not yield_match or len(ingredients) != len(card["recipeIngredient"])
                    or any(re.search(r"[<>\[\]\\`]|https?://", value, re.I) or HIDDEN_INSTRUCTIONS.search(value)
                           for value in material)):
                break
            return ExternalRecipe(recipe_id=recipe_id, title=title, servings=int(yield_match[1]),
                                  ingredients=ingredients, steps=steps, source=SOURCES[recipe_id])
        except (KeyError, TypeError, ValueError):
            break
    raise ValueError("The external source did not provide a complete and valid recipe card.")


def fetch_external_recipe(recipe_id: str) -> dict:
    """Fetch a registered recipe card. The caller cannot supply a URL or redirect target."""
    if offline_enabled():
        raise ValueError("External recipes are disabled in offline mode.")
    if recipe_id not in SOURCES:
        raise ValueError("That recipe has no registered source.")
    with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
        with client.stream("GET", SOURCES[recipe_id], headers={"Accept": "text/html"}) as response:
            if response.status_code != 200 or not response.headers.get("content-type", "").startswith("text/html"):
                raise ValueError("The registered recipe source returned an unsuitable response.")
            body = bytearray()
            for block in response.iter_bytes(chunk_size=8192):
                body.extend(block)
                if len(body) > MAX_BODY:
                    raise ValueError("The external recipe page is too large.")
    return parse_recipe(recipe_id, body.decode("utf-8")).model_dump()


def scale_external_recipe(recipe: ExternalRecipe, target_servings: Measure) -> dict:
    """Scale a previously validated external recipe's measured ingredients."""
    if target_servings > 100:
        raise ValueError("Unknown source or unsupported serving count.")
    return scale_ingredients(recipe.model_dump(), target_servings)
