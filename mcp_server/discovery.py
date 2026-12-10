"""Bounded culinary discovery through official provider endpoints."""

import json
import re
from os import getenv
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from flavor_data.connectivity import offline_enabled
from .external_recipes import HIDDEN_INSTRUCTIONS
from .tavily import TavilyUnavailable, extract_recipe, request as tavily_request, search as tavily_search

MEALDB = "https://www.themealdb.com/api/json/v1/{key}/search.php"
BRAVE = "https://api.search.brave.com/res/v1/web/search"
EVIDENCE_DOMAINS = {
    "kingarthurbaking.com", "seriouseats.com", "fsis.usda.gov", "ask.fsis.usda.gov",
    "foodsafety.gov", "food.gov.uk", "fda.gov", "justonecookbook.com", "teaforturmeric.com",
}


def setting(name):
    return getenv(name) or dotenv_values(".env").get(name)


def clean(value, limit):
    if not isinstance(value, str) or re.search(r"[<>\[\]`]|https?://", value, re.I) or HIDDEN_INSTRUCTIONS.search(value):
        return ""
    return " ".join(value.split())[:limit]


def get_json(url, params, headers=None):
    with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
        with client.stream("GET", url, params=params, headers=headers) as response:
            if response.status_code != 200:
                # Provider URLs can contain credential material. Retain the status only.
                raise ValueError(f"Discovery provider returned HTTP {response.status_code}.")
            body = bytearray()
            for block in response.iter_bytes(chunk_size=8192):
                body.extend(block)
                if len(body) > 400_000:
                    raise ValueError("Discovery provider response exceeded the size limit.")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("Unexpected provider response.")
    return value


def validate_recipe_hits(key, hits, attempts):
    validations = []
    candidates = list({hit["source"].rstrip("/"): hit for hit in hits}.values())[:3]
    for batch in (candidates[:2], candidates[2:]):
        if not batch:
            break
        selected = {hit["source"].rstrip("/"): hit for hit in batch}
        operation = "extract" if not validations else "corrective extract"
        try:
            extracts, timing = tavily_request("extract", key, {
                "urls": [hit["source"] for hit in batch], "extract_depth": "basic",
                "format": "markdown", "include_usage": True,
            })
            attempts.append({"provider": "tavily", "operation": operation, **timing})
        except TavilyUnavailable as exc:
            attempts.append({"provider": "tavily", "operation": operation, "error": str(exc)})
            break
        by_url = {row["url"].rstrip("/"): row.get("raw_content")
                  for row in (extracts.get("results") or [])[:len(batch)]
                  if isinstance(row, dict) and isinstance(row.get("url"), str)}
        for key_url, hit in selected.items():
            try:
                recipe = extract_recipe(hit, by_url.get(key_url)).model_dump()
            except (ValueError, ZeroDivisionError, TypeError):
                validations.append({"source": hit["source"], "status": "unverified recipe structure"})
            else:
                validations.append({"source": hit["source"], "status": "validated"})
                return recipe, validations
    return None, validations


def discover_recipes(dish: str) -> dict:
    """Search for a validated publisher card or return unconfirmed leads."""
    if offline_enabled():
        return {"status": "offline", "recipes": []}
    if not re.fullmatch(r"[\w' -]{2,65}", dish) or not any(c.isalpha() for c in dish):
        raise ValueError("Supply just the dish name.")
    attempts = []
    tavily = setting("TAVILY_API_KEY")
    if tavily:
        try:
            hits, timing = tavily_search(tavily, dish, recipe=True)
            attempts.append({"provider": "tavily", "operation": "search", **timing})
            if hits:
                # Only approved URLs from the original Search reach Extract.
                recipe, validations = validate_recipe_hits(tavily, hits, attempts)
                return {"provider": "tavily", "status": "validated" if recipe else "insufficient structure",
                        "recipe": recipe, "recipes": hits, "attempts": attempts, "validation": validations}
            attempts.append({"provider": "tavily", "status": "no relevant sources"})
        except TavilyUnavailable as exc:
            attempts.append({"provider": "tavily", "operation": "search", "error": str(exc)})
    key = setting("MEALDB_API_KEY") or "1"
    if not re.fullmatch(r"[\w-]{1,60}", key):
        raise ValueError("Invalid MealDB configuration.")
    response = get_json(MEALDB.format(key=key), {"s": dish})
    rows = []
    for candidate in (response.get("meals") or [])[:5]:
        if not isinstance(candidate, dict):
            continue
        meal_id, title = candidate.get("idMeal"), clean(candidate.get("strMeal"), 100)
        if not isinstance(meal_id, str) or not meal_id.isdecimal() or not title:
            continue
        area = clean(candidate.get("strArea"), 45)
        ingredients = []
        for i in range(1, 21):
            name, measure = clean(candidate.get(f"strIngredient{i}"), 70), clean(candidate.get(f"strMeasure{i}"), 45)
            if name:
                ingredients.append({"name": name, "measure": measure})
        rows.append({"title": title, "area": area, "ingredients": ingredients,
                     "source": f"https://www.themealdb.com/meal/{meal_id}",
                     "measured_yield": None})
    return {"provider": "themealdb", "status": "ok" if rows else "no match", "recipes": rows, "attempts": attempts}


def discover_culinary_evidence(topic: str) -> dict:
    """Search approved culinary domains for attributed excerpts."""
    if offline_enabled():
        return {"status": "offline", "passages": []}
    safe_topic = clean(topic, 140)
    if not safe_topic or not re.fullmatch(r"[\w\s?,.'()-]+", safe_topic):
        raise ValueError("Supply a short public culinary topic.")
    attempts = []
    if tavily := setting("TAVILY_API_KEY"):
        try:
            hits, timing = tavily_search(tavily, safe_topic)
            attempts.append({"provider": "tavily", "operation": "search", **timing})
            passages = [hit for hit in hits if hit["text"]]
            if passages:
                return {"provider": "tavily", "status": "ok", "passages": passages[:4], "attempts": attempts}
        except TavilyUnavailable as exc:
            attempts.append({"provider": "tavily", "operation": "search", "error": str(exc)})
    key = setting("BRAVE_SEARCH_API_KEY")
    if not key:
        status = ("unavailable" if attempts[-1].get("error") else "insufficient evidence") if attempts else "credential required"
        return {"provider": "tavily" if attempts else None, "status": status, "passages": [], "attempts": attempts}
    query = "cooking " + safe_topic
    result = get_json(BRAVE, {"q": query, "count": 10, "safesearch": "strict", "text_decorations": "false"},
                      {"Accept": "application/json", "X-Subscription-Token": key})
    passages = []
    for item in (result.get("web") or {}).get("results", [])[:10]:
        url = item.get("url", "")
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").removeprefix("www.")
            if (parts.scheme != "https" or host not in EVIDENCE_DOMAINS or parts.username or parts.port is not None
                    or any(ch.isspace() or ch in "<>[]()" for ch in url)):
                continue
        except ValueError:
            continue
        text = clean(item.get("description"), 500)
        title = clean(item.get("title"), 110)
        if text and title:
            passages.append({"title": title, "section": "Search excerpt", "text": text, "source": url})
    return {"provider": "brave", "status": "ok" if passages else "no approved source",
            "passages": passages[:4], "attempts": attempts}
