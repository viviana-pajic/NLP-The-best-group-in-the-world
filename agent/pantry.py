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
    r"(?:(?:what|which)\s+|(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?P<verb>suggest|recommend|find|show|give|list)\s+(?:(?:me|us)\s+)?"
    r"(?:(?P<article>all(?:\s+the)?|the|a|an|some)\s+)?)"
    r"(?:(?P<filters>[\w-]+(?:[\s,]+[\w-]+)*)\s+)?"
    r"(?P<subject>recipes?|dishes?|meals?)\b(?P<tail>.*)",
    re.IGNORECASE,
)
DISCOVERY_AVAILABILITY = re.compile(
    r"^(?:(?:that\s+)?you have|do you have|are (?:available|saved)|in (?:the|your) catalog)\b",
    re.IGNORECASE,
)
DISCOVERY_COOK = re.compile(
    r"(?:(?:i|we)\s+(?:want|would like|need)\s+to\s+(?:cook|make|prepare)\s+(?:something|a (?:meal|dish))|"
    r"(?:what|which recipes?)\s+(?:can|could|should)\s+(?:i|we)\s+(?:cook|make|prepare))\s+(?P<tail>.+)",
    re.IGNORECASE,
)
DISCOVERY_TIME = re.compile(
    rf"(?:(?:(?:that\s+)?(?:i|we)\s+can\s+(?:cook|make|prepare)|(?:that\s+is\s+)?ready|"
    rf"with a cooking time|(?:that\s+)?takes?)\s+)?"
    rf"(?:(?P<operator>(?P<strict>{STRICT_TIME})|{INCLUSIVE_TIME})\s+)?{MINUTE_COUNT}"
    rf"(?P<or_less>\s+or less)?(?:\s+to\s+(?:cook|make|prepare))?",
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
    return _discovery_query(question) is not None


def _discovery_bound(text: str) -> tuple[int, bool] | None:
    if (match := DISCOVERY_TIME.fullmatch(text)) and (match["operator"] or match["or_less"]):
        return int(match["minutes"]), bool(match["strict"])
    return None


def _discovery_query(question: str) -> tuple[str, tuple[int, bool] | None] | None:
    if is_pantry_request(question):
        return None
    question = question.strip().rstrip(".?!").strip()
    if (cook := DISCOVERY_COOK.fullmatch(question)) and (bound := _discovery_bound(cook["tail"])):
        return "", bound
    match = DISCOVERY_REQUEST.fullmatch(question)
    if not match:
        return None

    tail = match["tail"].strip()
    availability = DISCOVERY_AVAILABILITY.match(tail)
    if availability:
        tail = tail[availability.end():].strip()
    bound = _discovery_bound(tail) if tail else None
    if tail and not bound:
        return None

    filters = match["filters"] or ""
    all_requested = (match["article"] or "").casefold().startswith("all")
    list_requested = (match["verb"] or "").casefold() == "list" and match["subject"].casefold().endswith("s")
    if filters or bound or availability or all_requested or list_requested:
        return filters, bound
    return None


def _filter_name(text: str) -> str:
    return re.sub(r"[-\s]+", " ", text.strip().casefold())


def find_discovery_matches(question: str, recipes: list[dict]) -> list[dict] | None:
    """Return catalog matches, or None if the question is outside filter discovery."""
    query = _discovery_query(question)
    if query is None:
        return None
    filter_text, bound = query
    max_time, strict = bound or (None, False)

    cuisines = {_filter_name(recipe["cuisine"]) for recipe in recipes}
    tags = {_filter_name(tag): tag for tag in DIETARY_TAGS}
    qualifiers = _filter_name(filter_text)
    names = sorted(cuisines | tags.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    filters = set(pattern.findall(qualifiers))
    if re.sub(r"\band\b|[\s,]", "", pattern.sub("", qualifiers)) or (qualifiers and not filters):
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
        if max_time is not None and (
            recipe.get("time_prerequisite") or minutes > max_time or (strict and minutes == max_time)
        ):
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
