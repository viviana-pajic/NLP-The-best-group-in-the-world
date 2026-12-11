"""Read pantry requests and find recipes by explicit catalog filters."""

import re
from typing import TypedDict

from flavor_data.ingredients import normalize, normalize_pantry_item
from flavor_data.pantry import listed_exclusion_conflicts
from flavor_data.recipes import DIETARY_TAGS, load_recipes, publisher_links


class CatalogFilters(TypedDict, total=False):
    cuisines: list[str]
    tags: list[str]
    minutes: int
    strict: bool
    excluded_ingredients: list[str]


PANTRY_QUESTION = re.compile(
    r"\b(?:what|which)\s+(?:(?:[\w-]+\s+){0,4}(?:recipes?|dishes|dish|meals?)\s+)?(?:can|could|should)\s+"
    r"(?:i|we)\s+(?:cook|make|prepare)\b"
    r".*?\b(?P<connector>with(?!\s+no\b)|using|from)\s+(?P<items>.+)",
    re.IGNORECASE | re.DOTALL,
)
PANTRY_INTRO = re.compile(r"^(?:(?:i|we) have(?: got)?\s+|(?:my|our) pantry:\s*)", re.IGNORECASE)
PANTRY_REFERENCE = re.compile(
    r"(?:what|(?:the )?ingredients?) (?:i|we) have(?: on hand)?|"
    r"(?:my|our|the) (?:pantry|fridge)|(?:these|my|our) ingredients",
    re.IGNORECASE,
)
PANTRY_LOCATION = re.compile(r"\s+(?:at home|on hand|in (?:my|our|the) (?:pantry|fridge))$", re.IGNORECASE)
PANTRY_DECLARATION_END = re.compile(
    r"[.!?;]|\s*(?:,\s*|\s+(?:so|and)\s+)(?=(?:can you|what can|which|could you)\b)", re.I
)
PANTRY_COOK = re.compile(
    r"^(?:what can (?:i|we) (?:make|cook|prepare)|(?:can|could|would) you (?:recommend|suggest)\b)", re.I
)
PANTRY_SUBSET = re.compile(r"^\s*(?:which of (?:those|these)|what about (?:those|these))\b", re.I)
PANTRY_FOLLOWUP = re.compile(r"^\s*(?:only|keep (?:only|it))\b", re.I)
PANTRY_RETRY = re.compile(r"^\s*(?:please\s+)?(?:retry|try again|search again)[.?!]?\s*$", re.I)
PANTRY_CHANGE = re.compile(
    r"^\s*(?:actually[,]?\s+)?(?:i (?:also have|found|bought|(?:no longer|don't) have|ran out of)"
    r"|(?:please )?(?:add|remove|take out))\s+(?P<items>[^.!?;]+)", re.I
)
STRICT_TIME = r"(?:in\s+)?(?:under|less than)"
INCLUSIVE_TIME = r"(?:in\s+)?(?:up to|at most|no more than)|in|within"
MINUTE_COUNT = r"(?P<minutes>[1-9]\d*)\s*(?:minutes?|mins?)\b"
TIME_LIMIT = re.compile(
    rf"\b(?:(?P<strict>{STRICT_TIME})\s+|(?:{INCLUSIVE_TIME})\s+|(?=[1-9]\d*\s*(?:minutes?|mins?)\s+or less\b))"
    rf"{MINUTE_COUNT}(?:\s+or less\b)?", re.IGNORECASE
)
DISCOVERY_REQUEST = re.compile(
    r"(?:(?:what|which)\s+|(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?P<verb>suggest|recommend|find|show|give|list)\s+(?:(?:me|us)\s+)?"
    r"(?:(?P<article>all(?:\s+the)?|the|a|an|some)\s+)?)"
    r"(?:(?P<filters>[\w-]+(?:[\s,]+[\w-]+)*)\s+)?"
    r"(?P<subject>recipes?|dish(?:es)?|meals?)\b(?P<tail>.*)",
    re.IGNORECASE,
)
DISCOVERY_AVAILABILITY = re.compile(
    r"^(?:(?:that\s+)?you have|do you have|are (?:available|saved)|in (?:the|your) catalog)\b",
    re.IGNORECASE,
)
DISCOVERY_COOK = re.compile(
    r"(?:(?:i|we)\s+(?:want|would like|need)\s+to\s+(?:cook|make|prepare)\s+(?:something|a (?:meal|dish))|"
    r"(?:what|which recipes?)\s+(?:can|could|should)\s+(?:i|we)\s+(?:cook|make|prepare))(?:\s+(?P<tail>.+))?",
    re.IGNORECASE,
)
DISCOVERY_TIME = re.compile(
    rf"(?:(?:(?:that\s+)?(?:i|we)\s+can\s+(?:cook|make|prepare)|(?:that\s+is\s+)?ready|"
    rf"with a cooking time|(?:that\s+)?takes?)\s+)?"
    rf"(?:(?P<operator>(?P<strict>{STRICT_TIME})|{INCLUSIVE_TIME})\s+)?{MINUTE_COUNT}"
    rf"(?P<or_less>\s+or less)?(?:\s+to\s+(?:cook|make|prepare))?",
    re.IGNORECASE,
)
DISCOVERY_TIME_END = re.compile(rf"(?<!\S){DISCOVERY_TIME.pattern}$", re.IGNORECASE)
EXCLUDE_WORDS = r"without|with\s+no|avoid(?:ing)?|exclud(?:e|ing)"
EXCLUDE_PREFIX = re.compile(rf"^(?:{EXCLUDE_WORDS}|no)\s+", re.IGNORECASE)
EXCLUDE_MARKER = re.compile(rf"\b(?:{EXCLUDE_WORDS}|but\s+no)\s+", re.IGNORECASE)
FILTER_SEPARATOR = re.compile(r"\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", re.IGNORECASE)
CLAUSE_START = re.compile(r"^\s*,?\s*(?:(?:and|but)\s+)?", re.IGNORECASE)
CLAUSE_END = re.compile(r"(?:,?\s+\b(?:and|but)\b)?\s*,?\s*$", re.IGNORECASE)
UPDATE_PREFIX = re.compile(r"^(?:(?:i said|i meant|actually|make it|also|please)\b[\s,]*)+", re.IGNORECASE)
REQUEST_SUFFIX = re.compile(r"[\s,]+(?:instead|please)$", re.IGNORECASE)

ALL_INGREDIENTS_STATEMENT = (
    r"(?:i|we)\s+(?:already\s+)?have(?:\s+got)?\s+"
    r"(?:all\s+(?:of\s+)?(?:the\s+)?ingredients|everything(?:\s+(?:i|we)\s+need)?)"
    r"(?:\s+(?:already|at home|on hand))?"
)
ALL_INGREDIENTS_PREFIX = re.compile(
    rf"^{ALL_INGREDIENTS_STATEMENT}(?=$|\s*[,.!?;]|\s+(?:and|so|but)\s+)"
    r"(?:\s*[,.!?;]\s*)?(?:(?:and|so|but)\s+)?",
    re.IGNORECASE,
)
ALL_INGREDIENTS_SUFFIX = re.compile(
    rf"(?:\s*[,.!?;]\s*|\s+(?:and|but)\s+){ALL_INGREDIENTS_STATEMENT}$",
    re.IGNORECASE,
)


def pantry_items(text: str) -> list[str]:
    """Read a list such as 'I have pasta, garlic and olive oil'."""
    text = PANTRY_INTRO.sub("", text.strip())
    items = re.split(r"[,;\n]|\s+\band\b\s+", text, flags=re.IGNORECASE)
    return list(dict.fromkeys(item for part in items if (item := part.strip(" .!?").removeprefix("and "))))


def ingredients_in_request(question: str) -> list[str]:
    if PANTRY_INTRO.match(question.strip()):
        declaration = PANTRY_DECLARATION_END.split(question.strip(), maxsplit=1)[0].strip()
        return pantry_items(PANTRY_LOCATION.sub("", declaration))
    match = PANTRY_QUESTION.search(question)
    if not match:
        return []
    text = TIME_LIMIT.sub("", match["items"]).strip(" ,.?!")
    if exclusion := EXCLUDE_MARKER.search(text):
        text = CLAUSE_END.sub("", text[:exclusion.start()])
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
    if PANTRY_QUESTION.search(question):
        return True
    if not PANTRY_INTRO.match(question.strip()) or assumes_all_ingredients(question):
        return False
    parts = PANTRY_DECLARATION_END.split(question.strip(), maxsplit=1)
    if len(parts) == 1 or not parts[1].strip():
        return any(normalize_pantry_item(item) for item in ingredients_in_request(question))
    return bool(PANTRY_COOK.match(parts[1].strip()))


def pantry_update(question: str, current: list[str]) -> list[str] | None:
    change = PANTRY_CHANGE.match(question)
    if not change:
        return None
    items = pantry_items(PANTRY_LOCATION.sub("", change["items"]))
    names = {normalize_pantry_item(item) or item.casefold() for item in items}
    if re.search(r"\b(?:remove|take out|no longer|don't|ran out of)\b", change[0][:change.start("items")], re.I):
        return [item for item in current if (normalize_pantry_item(item) or item.casefold()) not in names]
    existing = {normalize_pantry_item(item) or item.casefold() for item in current}
    return current + [item for item in items if (normalize_pantry_item(item) or item.casefold()) not in existing]


def _without_availability_statement(question: str) -> str:
    text = question.strip().rstrip(".?!").strip()
    return ALL_INGREDIENTS_SUFFIX.sub("", ALL_INGREDIENTS_PREFIX.sub("", text)).strip()


def assumes_all_ingredients(question: str, *, standalone: bool = False) -> bool:
    """Recognize a complete statement that pantry matching is unnecessary."""
    text = question.strip().rstrip(".?!").strip()
    remainder = _without_availability_statement(text)
    if remainder == text:
        return False
    if not remainder:
        return True
    return not standalone and bool(DISCOVERY_COOK.fullmatch(remainder) or DISCOVERY_REQUEST.fullmatch(remainder))


def _filter_name(text: str) -> str:
    return re.sub(r"[-\s]+", " ", text.strip().casefold())


def pantry_filters(question: str, recipes: list[dict]) -> dict[str, list[str]]:
    """Return the dietary and cuisine filters accepted by the pantry MCP tool."""
    cleaned = _filter_name(question)
    diet = sorted(tag for tag in DIETARY_TAGS if re.search(rf"\b{re.escape(_filter_name(tag))}\b", cleaned))
    cuisine = sorted({recipe["cuisine"] for recipe in recipes
                      if re.search(rf"\b{re.escape(_filter_name(recipe['cuisine']))}\b", cleaned)})
    return {key: values for key, values in (("diet", diet), ("cuisine", cuisine)) if values}


def _excluded_ingredients(text: str) -> list[str] | None:
    match = EXCLUDE_PREFIX.match(text)
    if not match:
        return None
    names = []
    for part in FILTER_SEPARATOR.split(text[match.end():]):
        part = EXCLUDE_PREFIX.sub("", part.strip().casefold())
        part = re.sub(r"^(?:any|the)\s+", "", " ".join(part.split()))
        if part in {"added sugar", "added sugars", "sugars"}:
            part = "sugar"
        if part:
            names.append(normalize(part) or part)
    return list(dict.fromkeys(names)) or None


def _catalog_criteria(text: str) -> CatalogFilters | None:
    """Parse a time limit and ingredient exclusions, in either order."""
    text = REQUEST_SUFFIX.sub("", text.strip())
    if not text:
        return {}
    if (bound := DISCOVERY_TIME.match(text)) and (bound["operator"] or bound["or_less"]):
        remainder = CLAUSE_START.sub("", text[bound.end():])
    elif (bound := DISCOVERY_TIME_END.search(text)) and (bound["operator"] or bound["or_less"]):
        remainder = CLAUSE_END.sub("", text[:bound.start()])
    else:
        bound = None
        remainder = text

    filters: CatalogFilters = {}
    if bound:
        filters["minutes"], filters["strict"] = int(bound["minutes"]), bool(bound["strict"])
    if remainder:
        excluded = _excluded_ingredients(remainder)
        if excluded is None:
            return None
        filters["excluded_ingredients"] = excluded
    return filters


def _catalog_qualifiers(text: str, recipes: list[dict] | None) -> CatalogFilters | None:
    if not text:
        return {}
    cuisines = {_filter_name(recipe["cuisine"]) for recipe in (load_recipes() if recipes is None else recipes)}
    tags = {_filter_name(tag): tag for tag in DIETARY_TAGS}
    qualifiers = _filter_name(text)
    names = sorted(cuisines | tags.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    found = set(pattern.findall(qualifiers))
    if not found or re.sub(r"\band\b|[\s,]", "", pattern.sub("", qualifiers)):
        return None
    filters: CatalogFilters = {}
    if selected := found & cuisines:
        filters["cuisines"] = sorted(selected)
    if selected := found & tags.keys():
        filters["tags"] = sorted(tags[name] for name in selected)
    return filters


def _parse_catalog_filters(question: str, recipes: list[dict] | None) -> CatalogFilters | None:
    text = _without_availability_statement(question)
    all_ingredients = text != question.strip().rstrip(".?!").strip()
    if pantry := PANTRY_QUESTION.search(text):
        reference = PANTRY_REFERENCE.match(pantry["items"])
        if not all_ingredients or not reference:
            return None
        text = f"{text[:pantry.start('connector')]}{pantry['items'][reference.end():]}".strip()
    if cook := DISCOVERY_COOK.fullmatch(text):
        filters = _catalog_criteria(cook["tail"] or "")
        return filters if filters or all_ingredients else None
    match = DISCOVERY_REQUEST.fullmatch(text)
    if not match:
        return None

    tail = match["tail"].strip()
    availability = DISCOVERY_AVAILABILITY.match(tail)
    if availability:
        tail = tail[availability.end():].strip()
    criteria = _catalog_criteria(tail)
    qualifiers = _catalog_qualifiers(match["filters"] or "", recipes)
    if criteria is None or qualifiers is None:
        return None
    all_requested = (match["article"] or "").casefold().startswith("all")
    list_requested = (match["verb"] or "").casefold() == "list" and match["subject"].casefold().endswith("s")
    if criteria or qualifiers or availability or all_requested or list_requested or all_ingredients:
        return {**qualifiers, **criteria}
    return None


def parse_catalog_filters(question: str) -> CatalogFilters | None:
    """Read an explicit catalog request without guessing unknown ingredients."""
    return _parse_catalog_filters(question, None)


def parse_catalog_update(question: str) -> CatalogFilters | None:
    """Read a terse correction, leaving filters it does not mention out."""
    text = question.strip().rstrip(".?!").strip()
    return _catalog_criteria(UPDATE_PREFIX.sub("", text)) or None


def catalog_ingredient_exclusions(question: str) -> list[str]:
    """Read explicit exclusions when a question also mentions pantry ingredients."""
    text = _without_availability_statement(question)
    marker = EXCLUDE_MARKER.search(text)
    if not marker:
        return []
    pantry = PANTRY_QUESTION.search(text)
    end = pantry.start("connector") if pantry and pantry.start("connector") > marker.start() else len(text)
    clause = CLAUSE_END.sub("", CLAUSE_START.sub("", text[marker.start():end]))
    filters = _catalog_criteria(clause)
    return filters.get("excluded_ingredients", []) if filters else (_excluded_ingredients(clause) or [])


def pantry_constraints(question: str) -> CatalogFilters:
    requested = pantry_filters(question, load_recipes())
    filters: CatalogFilters = {}
    if "diet" in requested:
        filters["tags"] = requested["diet"]
    if "cuisine" in requested:
        filters["cuisines"] = requested["cuisine"]
    if limit := TIME_LIMIT.search(question):
        filters.update(minutes=int(limit["minutes"]), strict=bool(limit["strict"]))
    if excluded := catalog_ingredient_exclusions(question):
        filters["excluded_ingredients"] = excluded
    return filters


def filter_catalog_recipes(filters: CatalogFilters, recipes: list[dict]) -> list[dict]:
    """Apply supported filters to complete recipe records before ranking."""
    selected_cuisines = {_filter_name(cuisine) for cuisine in filters.get("cuisines", ())}
    required_tags = set(filters.get("tags", ()))
    max_time = filters.get("minutes")
    strict = filters.get("strict", False)
    excluded = {normalize(name) for name in filters.get("excluded_ingredients", ())}
    if None in excluded:
        return []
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
        if excluded and listed_exclusion_conflicts(recipe["ingredients"], excluded):
            continue
        matches.append(recipe)
    return sorted(matches, key=lambda recipe: (recipe["cooking_time_min"], recipe["title"].casefold()))


def looks_like_discovery(question: str) -> bool:
    """Check for a supported catalog request."""
    return parse_catalog_filters(question) is not None


def find_discovery_matches(question: str, recipes: list[dict]) -> list[dict] | None:
    """Return matches, or None if the question is outside catalog discovery."""
    filters = _parse_catalog_filters(question, recipes)
    return None if filters is None else filter_catalog_recipes(filters, recipes)


def format_pantry_matches(matches: list[dict], max_time: int | None, *, strict=False) -> str:
    if not matches:
        limit = f" in less than {max_time} minutes" if strict else f" in {max_time} minutes or less"
        return ("I couldn't find a saved recipe that meets all your filters and uses a listed pantry ingredient"
                + (limit if max_time is not None else "") + ".")

    lines = []
    for number, match in enumerate(matches, start=1):
        have = ", ".join(match["have"]) or "none"
        missing = ", ".join(match["missing"]) or "nothing"
        tags = ", ".join(match.get("dietary_tags", []))
        meta = " · ".join(filter(None, (match.get("cuisine"), f"{match['cooking_time_min']} min", tags)))
        source = publisher_links().get(match.get("recipe_id"))
        lines.extend([
            f"{number}. **{match['title']}** · {meta}",
            f"   - You have: {have}",
            f"   - You need: {missing}",
        ])
        if staples := match.get("staples"):
            lines.append("   - Check pantry staples: " + ", ".join(staples))
        if source:
            lines.append(f"   - [{match['title']} recipe source]({source})")
        else:
            lines.append("   - Source: Flavor Chef saved recipe record.")
    if unknown := matches[0]["unknown_pantry_items"]:
        lines.append("I didn't recognize: " + ", ".join(unknown))
    return "\n".join(lines)
