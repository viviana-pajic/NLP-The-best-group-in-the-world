"""Read pantry requests and format Vivi's ranked matches."""

import re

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
TIME_LIMIT = re.compile(r"\b(?:in|within|under|up to|at most)\s+([1-9]\d*)\s*(?:minutes?|mins?)\b", re.IGNORECASE)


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
    return [] if PANTRY_REFERENCE.fullmatch(text) else pantry_items(text)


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
