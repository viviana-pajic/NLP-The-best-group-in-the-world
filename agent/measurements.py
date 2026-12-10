"""Extract explicit, bounded conversion objectives without needing recipe state."""

import re
from fractions import Fraction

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
CONVERSION_REQUEST = re.compile(r"\b(?:convert|equivalent|how (?:many|much)|what is)\b", re.I)
MAX_OPERATIONS = 6
RECIPE_MEASURE = re.compile(rf"^(?:the\s+)?(?P<ingredient>[\w -]+?)\s+(?:to|into|in)\s+(?P<target>{UNITS_PATTERN})\b", re.I)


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
    command = re.match(r"^\s*(?:(?:can|could) you\s+)?convert\s+", question, re.I)
    if not command:
        return []
    clauses = re.split(r"\s+(?:and|or)\s+|\s*;\s*", question[command.end():], maxsplit=MAX_OPERATIONS, flags=re.I)
    matches = [RECIPE_MEASURE.match(clause.strip()) for clause in clauses]
    if len(matches) < 2 or not all(matches):
        return []
    return [{"ingredient_name": match["ingredient"], "to_unit": UNITS[match["target"].lower()]} for match in matches]
