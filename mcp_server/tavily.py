"""Low-credit Tavily transport and validation of untrusted recipe extracts."""

import json
import re
from collections import OrderedDict, deque
from fractions import Fraction
from hashlib import sha256
from threading import RLock
from time import monotonic

import httpx

from .external_recipes import ExternalRecipe, RECIPE_DOMAINS, approved_url, external_id, unsafe_source_text

EVIDENCE_DOMAINS = RECIPE_DOMAINS | {"seriouseats.com", "ask.fsis.usda.gov", "fsis.usda.gov",
                                    "food.gov.uk", "foodsafety.gov", "fda.gov"}
MAX_BODY = 600_000
CACHE = OrderedDict()
REQUESTS = deque()
LOCK = RLock()
COOLDOWN = 0.0
MAX_REQUESTS_PER_MINUTE = 12


class TavilyUnavailable(ValueError):
    """A sanitized provider failure suitable for application telemetry."""


def request(endpoint, key, payload):
    """Return bounded response data and observable request metadata."""
    global COOLDOWN
    if endpoint not in {"search", "extract"}:
        raise ValueError("Unsupported Tavily endpoint.")
    cache_key = (sha256(key.encode()).digest(), endpoint, json.dumps(payload, sort_keys=True))
    with LOCK:
        started = monotonic()
        if (cached := CACHE.get(cache_key)) and started - cached[0] < 900:
            CACHE.move_to_end(cache_key)
            return cached[1], {"ms": 0.0, "cache_hit": True, "credits": 0}
        while REQUESTS and started - REQUESTS[0] >= 60:
            REQUESTS.popleft()
        if started < COOLDOWN or len(REQUESTS) >= MAX_REQUESTS_PER_MINUTE:
            raise TavilyUnavailable("local rate limit or cooldown")
        REQUESTS.append(started)
        try:
            with httpx.Client(timeout=12, trust_env=False, follow_redirects=False) as client:
                with client.stream("POST", f"https://api.tavily.com/{endpoint}",
                                   headers={"Authorization": f"Bearer {key}"}, json=payload) as response:
                    if response.status_code == 429:
                        retry_after = response.headers.get("Retry-After", "")
                        COOLDOWN = monotonic() + (max(1, int(retry_after)) if retry_after.isdecimal() else 60)
                    if response.status_code != 200:
                        raise TavilyUnavailable(f"HTTP {response.status_code}")
                    data = bytearray()
                    for chunk in response.iter_bytes(chunk_size=8192):
                        data.extend(chunk)
                        if len(data) > MAX_BODY:
                            raise TavilyUnavailable("response too large")
            value = json.loads(data)
            if not isinstance(value, dict):
                raise TavilyUnavailable("invalid response")
        except TavilyUnavailable:
            raise
        except (httpx.HTTPError, ValueError, RecursionError) as exc:
            raise TavilyUnavailable(type(exc).__name__) from None
        CACHE[cache_key] = (monotonic(), value)
        CACHE.move_to_end(cache_key)
        if len(CACHE) > 40:
            CACHE.popitem(last=False)
        usage = value.get("usage")
        credits = usage.get("credits") if isinstance(usage, dict) else None
        return value, {"ms": round((monotonic() - started) * 1000, 1),
                       "cache_hit": False, "credits": credits if isinstance(credits, (int, float)) else None}


def words(text):
    stop = {"the", "a", "an", "and", "recipe", "recipes", "easy", "classic", "how", "why", "with", "for", "does",
            "what", "is", "it", "in", "to", "of", "do", "you", "ingredients", "servings", "cooking"}
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stop}


def matched(query, text, *, recipe=True):
    required = words(query)
    return bool(required) and (len(required & words(text)) * 3 >= 2 * len(required) if recipe
                               else len(required & words(text)) * 2 >= len(required))


def search(key, query, *, recipe=False):
    domains = RECIPE_DOMAINS if recipe else EVIDENCE_DOMAINS
    data, timing = request("search", key, {"query": query, "search_depth": "basic", "include_answer": False,
                           "auto_parameters": False, "max_results": 5, "safe_search": True,
                           "include_domains": sorted(domains), "include_usage": True})
    hits = []
    for row in (data.get("results") or [])[:5]:
        if not isinstance(row, dict):
            continue
        url, title, content = (row.get(k) for k in ("url", "title", "content"))
        if not approved_url(url, domains, recipe=recipe) or not isinstance(title, str) or unsafe_source_text(title):
            continue
        candidate = plain(content) if isinstance(content, str) else ""
        text = candidate if not unsafe_source_text(candidate) else ""
        if not matched(query, title if recipe else title + " " + text, recipe=recipe):
            continue
        hits.append({"source": url, "title": title[:155], "text": " ".join(text.split())[:650], "section": "Web search excerpt"})
    return hits, timing


MARKDOWN_LINK = re.compile(r"!?\[([^\]\n]*)\]\([^\n)]*\)")
YIELD = re.compile(r"^(?:(?:serves|servings|yield|makes)\s*[:\-]?\s*(\d{1,3})(?:\s+(?:servings?|people|portions?|scones|cookies|pieces|muffins|biscuits|pancakes|rolls))?|(\d{1,3})\s+servings?)$", re.I | re.M)
BULLET = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+")
FRACTIONS = str.maketrans({"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅓": " 1/3", "⅔": " 2/3", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8"})
AMOUNT = r"(?:\d+ +\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
MEASURE = re.compile(rf"^(?P<n>{AMOUNT})\s*(?P<u>kilograms?|grams?|millilit[er]+s?|lit[er]+s?|tablespoons?|teaspoons?|cups?|ounces?|pounds?|cloves?|stalks?|pinch(?:es)?|kg|ml|tbsp|tsp|lb|oz|g|l)\b\s*(?P<name>.+)", re.I)
COUNT = re.compile(rf"^(?P<n>{AMOUNT})\s+(?P<name>(?!\s*(?:[-–—/]|to\s+\d))[^\d].+)", re.I)
CANONICAL = {"gram": "g", "kilogram": "kg", "millilitre": "ml", "milliliter": "ml", "litre": "l", "liter": "l",
             "tablespoon": "tbsp", "teaspoon": "tsp", "ounce": "oz", "pound": "lb", "pinche": "pinch"}


def plain(text):
    return MARKDOWN_LINK.sub(r"\1", text).replace("**", "").replace("__", "").strip()


def extract_recipe(hit, raw):
    """Normalize an extracted publisher recipe only when its explicit yield and sections agree."""
    if not isinstance(raw, str) or len(raw) > 90_000:
        raise ValueError("invalid extraction size")
    text = plain(raw)
    start = re.search(r"^\s*(?:(?:#+\s*)?ingredients(?:\s*\([^\n]*\))?:?|skip to ingredients)\s*$", text, re.I | re.M)
    if not start:
        raise ValueError("missing ingredient section")
    heading = re.search(r"^\s*#\s+([^\n]+)", text[:start.start()], re.M)
    if heading and not matched(hit["title"], heading[1]):
        raise ValueError("extract title differs from search result")
    end = re.search(r"^\s*(?:#+\s*)?(?:method|instructions|directions|preparation):?\s*$", text[start.end():], re.I | re.M)
    if not end:
        raise ValueError("missing instruction section")
    yields = {int(m[1] or m[2]) for m in YIELD.finditer(text[:start.start()])}
    if len(yields) != 1:
        raise ValueError("missing or ambiguous serving yield")
    ingredient_text = text[start.end():start.end() + end.start()]
    ingredient_text = re.split(r"^\s*(?:#+\s*)?nutrition\b", ingredient_text, maxsplit=1, flags=re.I | re.M)[0]
    ingredients, notes = [], []
    for line in ingredient_text.splitlines():
        if not BULLET.match(line):
            continue
        entry = BULLET.sub("", line).translate(FRACTIONS).strip()
        match = MEASURE.fullmatch(entry) or COUNT.fullmatch(entry)
        if not match:
            notes.append(entry)
            continue
        units, name = match.groupdict().get("u") or "pc", match["name"]
        unit = units.lower().rstrip("s")
        name = name.removeprefix("of ").strip(" ,")
        if name.startswith(("/", "-", "–", "—")) or re.match(r"^to\s+\d", name):
            notes.append(entry)
            continue
        quantity = sum(Fraction(part) for part in match["n"].split())
        ingredients.append({"quantity": float(quantity), "unit": CANONICAL.get(unit, unit), "name": name})
    if len(ingredients) < 3 or len(notes) > min(5, len(ingredients) // 2):
        raise ValueError("insufficient measured ingredients")
    instructions = text[start.end() + end.end():]
    instructions = re.split(r"^\s*#+\s*(?!step\s*\d)\S.*$", instructions, maxsplit=1, flags=re.I | re.M)[0]
    steps = []
    for paragraph in re.split(r"(?:^|\n)\s*(?:[-*]\s+(?:#+\s*step\s*\d+)?|\d+\.\s+|#+\s*step\s*\d+)", instructions, flags=re.I):
        if step := " ".join(paragraph.strip().split()):
            if len(step) <= 400:
                steps.append(step)
            else:
                steps.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z])", step))
    source = hit["source"]
    return ExternalRecipe(recipe_id=external_id(source), title=hit["title"], source=source, provider="tavily",
                          servings=yields.pop(), ingredients=ingredients, steps=steps, unscaled_notes=notes)
