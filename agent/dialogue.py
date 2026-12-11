"""Recognize clear conversational turns and answers to a serving-count question."""

import re
from math import isfinite
from typing import Literal

ConversationIntent = Literal[
    "thanks",
    "greeting",
    "farewell",
    "help",
    "current_recipe",
    "repeat",
    "source",
    "reset",
    "cancel",
    "feedback",
    "off_topic",
]

_INTENT_PHRASES: dict[ConversationIntent, tuple[str, ...]] = {
    "thanks": (
        "thanks", "thank you", "thanks so much", "thank you very much",
        "thanks for your help", "thank you for your help", "thanks that was helpful",
        "thanks that helped", "thank you that was helpful", "that was helpful thanks",
        "that was helpful", "that helped", "that makes sense",
    ),
    "greeting": (
        "hi", "hello", "hey", "hi there", "hello there", "good morning",
        "good afternoon", "good evening",
    ),
    "farewell": ("bye", "goodbye", "good bye", "see you", "see you later", "good night"),
    "help": (
        "help", "can you help", "what can you do", "how can you help",
        "what can you help me with", "show me what you can do",
    ),
    "current_recipe": (
        "current recipe", "what is the current recipe", "what's the current recipe",
        "what recipe are we working on", "what recipe are we discussing",
        "which recipe are we using", "what are we making", "which recipe did i pick",
        "which recipe did we pick", "how many servings now",
    ),
    "repeat": (
        "repeat", "repeat that", "repeat your last answer", "can you repeat that",
        "could you repeat that", "say that again", "can you say that again",
        "what did you just say", "show me that again",
    ),
    "source": (
        "source", "sources", "show me the source", "show me the sources",
        "what is your source", "what's your source", "what are your sources",
        "where did that come from", "where did you get that",
    ),
    "reset": (
        "reset", "reset the conversation", "start over", "let's start over",
        "clear the conversation", "clear the chat", "new conversation",
    ),
    "cancel": (
        "cancel", "cancel that", "never mind", "nevermind", "forget it", "stop that",
    ),
    "feedback": (
        "that was wrong", "that's wrong", "that's not right", "this is wrong",
        "that didn't help", "that's the wrong recipe",
    ),
    "off_topic": (
        "what is the weather", "what's the weather", "tell me a joke",
        "what is the capital of france", "what's the capital of france", "who won the match",
    ),
}
_INTENT_BY_PHRASE = {
    phrase: intent for intent, phrases in _INTENT_PHRASES.items() for phrase in phrases
}

_SMALL_NUMBERS = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_NUMBER_WORDS = {
    **{word: value for value, word in enumerate(_SMALL_NUMBERS, start=1)},
    **{word: value * 10 for value, word in enumerate(_TENS, start=2)},
    **{
        f"{tens_word} {ones_word}": tens_value * 10 + ones_value
        for tens_value, tens_word in enumerate(_TENS, start=2)
        for ones_value, ones_word in enumerate(_SMALL_NUMBERS[:9], start=1)
    },
    "a dozen": 12,
    "one dozen": 12,
    "a hundred": 100,
    "one hundred": 100,
}
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+")
_YIELD_UNIT = re.compile(r"\s+(?:servings?|portions?|people|persons?|buns?|pieces?)$")
_POLITE_SUFFIX = re.compile(r",?\s+please$")
PARTY_UNIT = r"(?:guests?|people|persons?|diners?|of\s+us|servings?|portions?|buns?)\b"
_PARTY_START = r"(?:^|(?<=[.!?;])\s*)(?:(?:actually|now|instead),?\s+)?"
_PARTY_COUNT = r"(?P<count>(?:[^.;!?,]|\.(?=\d)){0,48}?)"
_PARTY_ANNOUNCEMENT = re.compile(
    _PARTY_START + r"(?:(?:we|i)(?:'ll| will) have|we(?:'re| are) expecting|we expect|"
    r"there (?:will|should) be|there (?:are|is) going to be|(?:i|we) need enough for|make (?:it )?enough for)\s+"
    + _PARTY_COUNT + r"\s*" + PARTY_UNIT
)
_PARTY_ARRIVAL = re.compile(
    _PARTY_START + _PARTY_COUNT + r"\s+" + PARTY_UNIT
    + r"\s+(?:(?:are|will be)\s+(?:coming|joining)|(?:will\s+)?(?:come|join))\b"
)
_PARTY_DEPARTURE = re.compile(
    _PARTY_START + _PARTY_COUNT + r"\s+(?:of (?:our|the|my) )?(?:guests?|people|diners?)\s+"
    r"(?:(?:have |has )?cancelled\b|(?:have |has )?canceled\b|can't make it\b"
    r"|(?:won't|will not|aren't) (?:be )?(?:coming|joining|come|join)\b)"
)
_PARTY_CORRECTION = re.compile(
    _PARTY_START + r"we(?:'re| are) now\s+" + _PARTY_COUNT + r"\s+instead of\s+"
    r"(?:[^.;!?,]|\.(?=\d)){1,48}(?=[.;!?,]|$)"
)
_SCALE_COMMAND = re.compile(
    _PARTY_START + r"(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:scale|resize|make|adjust|increase|reduce)\b"
)
_COUNT_START = r"[+-]?(?:\d|\.\d)|(?:" + "|".join(
    (*_SMALL_NUMBERS, *_TENS, "a", "about", "around", "between", "several", "some", "either")
) + r")\b"
_SCALE_PARTY = re.compile(
    r"\b(?:for|to)\s+(?=" + _COUNT_START + r")" + _PARTY_COUNT + r"\s+" + PARTY_UNIT
)
_RELATIVE_BATCH = re.compile(
    _PARTY_START + r"(?:please\s+)?(?:(?P<verb>double|halve)\s+(?:the |this |my |our )?"
    r"(?:current\s+)?(?:batch|recipe|servings)|make\s+(?:it\s+)?(?P<amount>half|twice) as much)\b"
)
_BATCH_ADJUSTMENT = re.compile(
    _PARTY_START + r"(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?:(?:adjust|resize|change)\s+(?:(?:the |this |current |our )?"
    r"(?:batch|yield|servings|(?:ingredient )?quantities)|everything accordingly)|make (?:it )?enough for)\b"
)
_COUNT_ALTERNATIVE = re.compile(r"(?:,\s*|\s+)(?:or|to|and)\s+(?=\d|" + "|".join(_SMALL_NUMBERS) + r"\b)")


def _normalize(question: str) -> str:
    question = question.strip().strip('"“”').rstrip(" .!?")
    return " ".join(question.casefold().replace("’", "'").split())


def local_intent(question: str) -> ConversationIntent | None:
    """Return an intent for a clear, complete conversational message."""
    phrase = _normalize(question)
    return _INTENT_BY_PHRASE.get(" ".join(phrase.replace(",", " ").split()))


def serving_count_reply(question: str) -> float | None:
    """Read one positive serving count from a short standalone reply."""
    phrase = _POLITE_SUFFIX.sub("", _normalize(question)).removeprefix("for ")
    phrase = _YIELD_UNIT.sub("", phrase)
    if _DECIMAL.fullmatch(phrase):
        count = float(phrase)
    else:
        count = float(_NUMBER_WORDS.get(phrase.replace("-", " "), 0))
    return count if isfinite(count) and count > 0 else None


def serving_adjustment(question: str, current: float | None) -> tuple[bool, float | None]:
    """Resolve an explicit party-size or batch adjustment, or signal the need to clarify."""
    text = _normalize(question)
    counts = []
    for pattern in (_PARTY_ANNOUNCEMENT, _PARTY_ARRIVAL, _PARTY_DEPARTURE, _PARTY_CORRECTION):
        for match in pattern.finditer(text):
            phrase = re.sub(r"^(?:only|just)\s+", "", match["count"].strip())
            delta = re.fullmatch(r"(.+) (more|fewer|less)", phrase)
            if delta or pattern is _PARTY_DEPARTURE:
                difference = serving_count_reply(delta[1] if delta else phrase)
                value = None if current is None or difference is None else (
                    current + (difference if delta and delta[2] == "more" else -difference)
                )
            else:
                value = serving_count_reply(phrase)
            counts.append(None if _COUNT_ALTERNATIVE.match(text, match.end()) else value)
    for command in _SCALE_COMMAND.finditer(text):
        clause = re.split(r"[!?;]|\.(?!\d)", text[command.end():], maxsplit=1)[0]
        for match in _SCALE_PARTY.finditer(clause):
            value = serving_count_reply(match["count"])
            counts.append(None if _COUNT_ALTERNATIVE.match(clause, match.end()) else value)
    for match in _RELATIVE_BATCH.finditer(text):
        larger = match["verb"] == "double" or match["amount"] == "twice"
        counts.append(None if current is None else current * (2 if larger else .5))
    if not counts:
        return bool(_BATCH_ADJUSTMENT.search(text)), None
    value = counts[0]
    if value is None or not isfinite(value) or value <= 0 or any(count != value for count in counts[1:]):
        return True, None
    return True, value
