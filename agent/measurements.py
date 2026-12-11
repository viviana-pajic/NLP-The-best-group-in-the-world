"""Extract explicit, bounded conversion objectives without needing recipe state."""

import re
from fractions import Fraction

from flavor_data.ingredients import normalize as normalize_ingredient
from mcp_server.conversions import convert_units

from .routing import UNIT_ALIASES

UNITS = {**UNIT_ALIASES, "cup": "cup", "cups": "cup", "us cup": "cup", "us cups": "cup",
         "teaspoon": "tsp", "teaspoons": "tsp", "tsp": "tsp",
         "tablespoon": "tbsp", "tablespoons": "tbsp", "tbsp": "tbsp",
         "ounce": "oz", "ounces": "oz", "oz": "oz", "pound": "lb", "pounds": "lb", "lb": "lb", "lbs": "lb",
         "fluid ounce": "fl oz", "fluid ounces": "fl oz", "fl oz": "fl oz",
         "imperial fluid ounce": "imperial fl oz", "imperial fluid ounces": "imperial fl oz"}
UNITS_PATTERN = "|".join(re.escape(x) for x in sorted(UNITS, key=len, reverse=True))
AMOUNT = r"[-+]?(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
MEASUREMENT = rf"(?P<amount>{AMOUNT})\s*(?P<source>{UNITS_PATTERN})\b"
NAME = r"[\w -]{1,60}?"
FORWARD = rf"{MEASUREMENT}(?:\s+of\s+(?P<ingredient>{NAME}))?\s+(?:to|in|into)\s+(?P<target>{UNITS_PATTERN})\b"
REVERSE = rf"(?P<target>{UNITS_PATTERN})\s+(?:are\s+)?in\s+{MEASUREMENT}(?:\s+of\s+(?P<ingredient>{NAME})(?=\s+and\s+\d|[?!.,;]|$))?"
PATTERNS = tuple(re.compile(value, re.I) for value in (FORWARD, REVERSE))
CONVERSION_REQUEST = re.compile(r"\b(?:convert|equivalent|how (?:many|much)|what is|give me|express)\b", re.I)
MAX_OPERATIONS = 6
_MEASURE_CLAUSE = re.compile(
    r"[!?;]|\.(?!\d)|(?:,\s*|\s+and\s+)(?=(?:tell me|show me|give me|express|convert|how (?:much|many))\b)", re.I
)
_MEASURE_REQUEST = re.compile(
    r"^(?:(?:can|could) you\s+)?(?:please\s+)?(?:(?:tell|give|show) me\s+)?"
    r"(?:(?P<quantity>how (?:much|many))\s+|(?:give me|express|convert)\s+)", re.I
)
_NEEDED = re.compile(r"\s+(?:(?:do|will|would|should)\s+)?(?:i|we) need(?: now)?(?=\s+in\s|$)", re.I)
_METRIC_BATCH = re.compile(
    r"\b(?:convert|express|list|give)\b[^.!?;]{0,160}?\b"
    r"(?:(?:solids?|dry)(?: ingredients)?\s+(?:in|to)\s+(?P<mass>g|grams?)|"
    r"liquids?(?: ingredients)?\s+(?:in|to)\s+(?P<volume>ml|millilit[er]+s?))\b"
    r"(?:[^.!?;]{0,50}?\b(?:and\s+)?liquids?(?: ingredients)?\s+(?:in|to)\s+(?P<also_volume>ml|millilit[er]+s?)\b)?",
    re.I,
)
_LIQUID = re.compile(r"(?:(?:warm |cold |lukewarm )?water|(?:whole |skimmed )?milk|"
                     r"(?:olive|vegetable|sunflower|canola|grapeseed|grape seed) oil|"
                     r"(?:lemon|lime|orange) juice|(?:chicken|vegetable|beef) (?:stock|broth))", re.I)
_MEASURE_ITEM = re.compile(
    rf"^(?:the\s+)?(?P<ingredient>[^\W\d_][\w -]{{0,59}}?)"
    rf"(?:\s+(?:to|into|in)\s+(?P<target>{UNITS_PATTERN}|[a-z]{{2,24}}))?$", re.I
)


def explicit_conversions(question: str) -> list[dict]:
    if not CONVERSION_REQUEST.search(question):
        return []
    matches = sorted((m for pattern in PATTERNS for m in pattern.finditer(question)), key=lambda m: m.start())
    operations = []
    for match in matches:
        amount = match["amount"].split()
        try:
            number = float(Fraction(amount[0]) + (Fraction(amount[1]) if len(amount) > 1 else 0))
        except (ValueError, ZeroDivisionError, OverflowError):
            number = -1
        operation = {"amount": number, "from_unit": UNITS[match["source"].lower()],
                     "to_unit": UNITS[match["target"].lower()]}
        if match["ingredient"]:
            operation["ingredient"] = match["ingredient"].strip()
        operations.append(operation)
    return operations


def recipe_conversions(question: str) -> list[dict]:
    """Extract bounded ingredient lookups and their optional display units by clause."""
    operations = {}
    for clause in _MEASURE_CLAUSE.split(question):
        phrase = clause.strip(" ,")
        command = _MEASURE_REQUEST.match(phrase)
        if not command:
            continue
        body, needed = _NEEDED.subn("", phrase[command.end():])
        items = re.split(r"\s+and\s+|,\s*", body, flags=re.I)
        matches = [_MEASURE_ITEM.fullmatch(item.strip()) for item in items if item.strip()]
        if not matches or not all(matches):
            continue
        if not command["quantity"] and not any(match["target"] for match in matches):
            continue
        for match in matches:
            name, unit = match["ingredient"].casefold(), match["target"]
            if re.search(r"\b(?:for|of us|will|need|now|recipe|instructions)\b", name):
                continue
            known = name in {"oil", "flour", "main ingredient", "primary ingredient"} or normalize_ingredient(name)
            if name in {"time", "cooking time", "prep time", "heat", "temperature"}:
                continue
            if not known and (unit and unit.casefold() not in UNITS or not unit and not needed):
                continue
            operation = operations.setdefault(name, {"ingredient_name": name})
            if unit:
                target = UNITS.get(unit.casefold(), unit.casefold())
                if operation.get("to_unit", target) != target:
                    operation["ambiguous_unit"] = True
                operation["to_unit"] = target
    return list(operations.values())


def metric_batch_request(question: str) -> tuple[bool, bool]:
    matches = list(_METRIC_BATCH.finditer(question))
    return any(match["mass"] for match in matches), any(match["volume"] or match["also_volume"] for match in matches)


def metric_ingredients(ingredients: list[dict], mass: bool, volume: bool) -> tuple[list[dict], list[str], list[dict]]:
    """Change display units using source measurements and documented densities only."""
    converted, unconverted, conversions = [], [], []
    for item in ingredients:
        name, unit = item["name"], item["unit"]
        normalized = normalize_ingredient(name) or name.casefold()
        liquid = unit in {"ml", "l", "fl oz", "imperial fl oz"} or bool(_LIQUID.fullmatch(normalized))
        target = "ml" if liquid else "g"
        if (volume if liquid else mass) and target != unit:
            try:
                result = convert_units(item["quantity"], unit, target, normalized)
            except ValueError:
                unconverted.append(name)
            else:
                conversions.append({"objective": "conversion", "status": "completed", "ingredient": name, **result})
                item = {**item, "quantity": result["converted_amount"], "unit": target}
        converted.append(item)
    return converted, unconverted, conversions
