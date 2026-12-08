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
