"""Read pantry requests and find recipes by explicit catalog filters."""

import re

from flavor_data.recipes import DIETARY_TAGS

PANTRY_QUESTION = re.compile(
    r"\b(?:what|which)\s+(?:(?:recipes?|meals?)\s+)?(?:can|could|should)\s+"
    r"(?:i|we)\s+(?:cook|make|prepare)\b"
    r".*?\b(?:with|using|from)\s+(?P<items>.+)",
    re.IGNORECASE | re.DOTALL,
)
PANTRY_INTRO = re.compile(r"^(?:(?:i|we) have(?: got)?\s+|(?:my|our) pantry:\s*)", re.IGNORECASE)
PANTRY_REFERENCE = re.compile(
    r"(?:what|(?:the )?ingredients?) (?:i|we) have(?: on hand)?|"
    r"(?:my|our|the) (?:pantry|fridge)|(?:these|my|our) ingredients",
    re.IGNORECASE,
)
PANTRY_LOCATION = re.compile(r"\s+(?:at home|on hand|in (?:my|our|the) (?:pantry|fridge))$", re.IGNORECASE)
STRICT_TIME = r"(?:in\s+)?(?:under|less than)"
INCLUSIVE_TIME = r"(?:in\s+)?(?:up to|at most|no more than)|in|within"
MINUTE_COUNT = r"(?P<minutes>[1-9]\d*)\s*(?:minutes?|mins?)\b"
TIME_LIMIT = re.compile(rf"\b(?:(?P<strict>{STRICT_TIME})|{INCLUSIVE_TIME})\s+{MINUTE_COUNT}", re.IGNORECASE)
DISCOVERY_REQUEST = re.compile(
    r"^\s*(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?:suggest|recommend|find|show|give)\s+(?:(?:me|us)\s+)?(?:(?:a|an|some|all)\s+)?"
    r"(?:(?P<filters>[\w-]+(?:[\s,]+[\w-]+)*)\s+)?(?:recipes?|dish(?:es)?|meals?)\b"
    r"(?P<tail>[^.!?]*)[.!?]?\s*$",
    re.IGNORECASE,
)
DISCOVERY_TIME = re.compile(
    rf"(?:(?:(?:that\s+)?(?:i|we)\s+can\s+(?:cook|make|prepare)|(?:that\s+is\s+)?ready|"
    rf"with a cooking time)\s+)?(?:(?P<strict>{STRICT_TIME})|{INCLUSIVE_TIME})\s+"
    rf"{MINUTE_COUNT}(?:\s+or less)?",
    re.IGNORECASE,
)


def pantry_items(text: str) -> list[str]:
    """Read a list such as 'I have pasta, garlic and olive oil'."""
    text = PANTRY_INTRO.sub("", text.strip())
    items = re.split(r"[,;\n]|\s+\band\b\s+", text, flags=re.IGNORECASE)
    return list(dict.fromkeys(item for part in items if (item := part.strip(" .!?"))))


def ingredients_in_request(question: str) -> list[str]:
    match = PANTRY_QUESTION.search(question)
    if not match:
        return []
    text = TIME_LIMIT.sub("", match["items"]).strip(" ,.?!")
    text = re.split(r"\s*(?:[.?!]|\b(?:and make it|it must be|preferably|but (?:keep it|no))\b)", text,
                    maxsplit=1, flags=re.I)[0].strip(" ,")
    if not PANTRY_REFERENCE.fullmatch(text):
        return pantry_items(text)
    declaration = question[:match.start()].strip().rstrip(".!?").strip()
    if PANTRY_INTRO.match(declaration) and not re.search(r"[.!?]", declaration):
        return pantry_items(PANTRY_LOCATION.sub("", declaration))
    return []


def is_pantry_request(question: str) -> bool:
    """Recognize a clear ingredient-based cooking request before model routing."""
    return PANTRY_QUESTION.search(question) is not None


def looks_like_discovery(question: str) -> bool:
    """Check for a recipe suggestion before loading the catalog."""
    return not is_pantry_request(question) and DISCOVERY_REQUEST.fullmatch(question) is not None


def _filter_name(text: str) -> str:
    return re.sub(r"[-\s]+", " ", text.strip().casefold())


def pantry_filters(question: str, recipes: list[dict]) -> dict:
    cleaned = _filter_name(question)
    diet = sorted(tag for tag in DIETARY_TAGS if re.search(rf"\b{re.escape(_filter_name(tag))}\b", cleaned))
    cuisine = sorted({recipe["cuisine"] for recipe in recipes
                      if re.search(rf"\b{re.escape(_filter_name(recipe['cuisine']))}\b", cleaned)})
    return {key: values for key, values in (("diet", diet), ("cuisine", cuisine)) if values}


def find_discovery_matches(question: str, recipes: list[dict]) -> list[dict] | None:
    """Return catalog matches, or None if the question is outside filter discovery."""
    match = DISCOVERY_REQUEST.fullmatch(question)
    if not match or is_pantry_request(question):
        return None

    tail = match["tail"].strip()
    limit = DISCOVERY_TIME.fullmatch(tail) if tail else None
    if tail and not limit:
        return None
    max_time = int(limit["minutes"]) if limit else None
    strict = bool(limit and limit["strict"])

    cuisines = {_filter_name(recipe["cuisine"]) for recipe in recipes}
    tags = {_filter_name(tag): tag for tag in DIETARY_TAGS}
    qualifiers = _filter_name(match["filters"] or "")
    names = sorted(cuisines | tags.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    filters = set(pattern.findall(qualifiers))
    if re.sub(r"\band\b|[\s,]", "", pattern.sub("", qualifiers)) or not (filters or limit):
        return None

    selected_cuisines = filters & cuisines
    required_tags = {tags[name] for name in filters & tags.keys()}
    matches = []
    for recipe in recipes:
        if selected_cuisines and _filter_name(recipe["cuisine"]) not in selected_cuisines:
            continue
        if not required_tags.issubset(recipe["dietary_tags"]):
            continue
        minutes = recipe["cooking_time_min"]
        if max_time is not None and (recipe.get("time_prerequisite") or minutes > max_time or (strict and minutes == max_time)):
            continue
        matches.append(recipe)
    return sorted(matches, key=lambda recipe: (recipe["cooking_time_min"], recipe["title"].casefold()))


def format_pantry_matches(matches: list[dict], max_time: int | None) -> str:
    if not matches:
        limit = f" in {max_time} minutes or less" if max_time is not None else ""
        return f"I couldn't find any recipes that fit{limit}."

    lines = []
    for number, match in enumerate(matches, start=1):
        have = ", ".join(match["have"]) or "none"
        missing = ", ".join(match["missing"]) or "nothing"
        lines.extend([
            f"{number}. {match['title']} ({match['cooking_time_min']} min)",
            f"   You have: {have}",
            f"   You need: {missing}",
        ])
    if unknown := matches[0]["unknown_pantry_items"]:
        lines.append("I didn't recognize: " + ", ".join(unknown))
    return "\n".join(lines)
