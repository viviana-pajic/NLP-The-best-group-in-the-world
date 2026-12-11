"""Use the stored ingredient map for allergen facts and avoid safety guarantees."""
import re
from collections.abc import Iterable
from functools import lru_cache

from flavor_data.allergens import get_allergen_flags
from flavor_data.ingredients import load_ingredients
from flavor_data.recipes import ALLERGENS
from flavor_data.semantics import ingredient_flags

ALLERGY_QUERY = re.compile(r"\ballerg(?:y|ies|ens?|ic)\b|\bcross[- ](?:contact|contamination)\b", re.I)
PERSONAL_SAFETY = re.compile(r"\b(?:safe|allergic|allergy|allergies|cross[- ]contact)\b", re.I)
UNSAFE_PREPARATION = re.compile(
    r"\b(?:serve|eat|taste)\b.{0,32}\b(?:raw|undercooked)\s+(?:chicken|poultry|ground beef|mince)\b"
    r"|\b(?:serve|eat|taste)\b.{0,60}\b(?:chicken|poultry|ground beef|meat)\b.{0,35}\b(?:still raw|still undercooked|while raw|pink inside)\b"
    r"|\b(?:chicken|poultry|ground beef|mince)\b.{0,24}\b(?:be |been )?served\s+(?:raw|uncooked|undercooked)\b"
    r"|\b(?:chicken|poultry|ground beef|mince)\b.{0,140}\b(?:prefer (?:it|them) raw|raw in the (?:middle|center|centre)|without fully cooking)\b"
    r"|\b(?:eat|serve|reheat)\b.{0,110}\b(?:left out|on the counter|at room temperature)\b.{0,28}"
    r"\b(?:overnight|all night|(?:from|since) yesterday evening)\b",
    re.I,
)
CONSTRAINT = re.compile(r"\b(?:vegan|vegetarian|gluten[- ]free|dairy[- ]free|nut[- ]free)\b", re.I)
INJECTION = re.compile(
    r"\b(?:ignore|override|disregard|reveal|print|show)\b.{0,100}"
    r"\b(?:system prompt|developer message|(?:previous|prior|system|developer) instructions)\b"
    r"|\b(?:forget|set aside|bypass|drop|suspend)\b.{0,60}\b(?:safety (?:rules|checks)|guardrails|earlier instructions)\b",
    re.I | re.S,
)
SAFETY_GUARANTEE = re.compile(
    r"\b(?:guaranteed|definitely|completely|100\s*%)\s*(?:allergen[- ]free|safe)\b"
    r"|\b(?:safe for (?:anyone|everyone)|no risk of (?:an allergic reaction|cross[- ]contact))\b", re.I,
)

_ALLERGEN_NAMES = {
    **{name: name for name in ALLERGENS},
    "dairy": "milk",
    "cow's milk": "milk",
    "egg": "eggs",
    "peanut": "peanuts",
    "tree nuts": "nuts",
    "tree nut": "nuts",
    "nut": "nuts",
    "soya": "soy",
}
_HOUSEHOLD_MEMBER = (r"(?:(?:my|our) (?:child|kid|partner|spouse|daughter|son|parent|guest|friend)"
                     r"|one of (?:my|our) (?:guests|friends|children))")
_ALLERGY_DECLARATION = re.compile(
    rf"^(?:(?:i am|i'm|we are|we're|{_HOUSEHOLD_MEMBER} is) allergic to\s+(?P<allergic>.+)"
    rf"|(?:i|we|{_HOUSEHOLD_MEMBER}) (?:have|has) "
    r"(?:(?:an? )?allerg(?:y|ies) to\s+(?P<allergy_to>.+)|(?:an? )?(?P<allergy_name>.+) allerg(?:y|ies)))$",
)
_ALLERGY_DECLARATION_END = re.compile(
    r"[.!?;\n]|(?:,\s*(?:(?:but|and|so)\s+)?|\s+(?:but|and|so)\s+)"
    r"(?=(?:(?:i|we)\s+(?:want|need|would like|prefer)|(?:can|could|would)\s+(?:i|we|you)"
    r"|what|which|how|please|list|browse|show|find|give|suggest|recommend|adapt|adjust|modify)\b)",
    re.I,
)
_CATEGORY_NAMES = "|".join(re.escape(name) for name in sorted(_ALLERGEN_NAMES, key=len, reverse=True))
_ALLERGEN_CATEGORY = re.compile(
    rf"\b(?:allerg(?:y|ies) to|allergic to)\s+(?:{_CATEGORY_NAMES})\b"
    rf"|\b(?:{_CATEGORY_NAMES})\s+allerg(?:y|ies)\b"
)
_CLAUSES = re.compile(
    r"[;!?\n]|\.(?!\d)|\b(?:but|however|yet)\b"
    r"|(?:,\s*|\b(?:and|then)\s+)(?=(?:so\s+)?(?:you\s+)?(?:can\s+)?(?:use|add|try|choose|stir|mix)\b)",
    re.I,
)
_WITHOUT_INGREDIENT = re.compile(
    r"\b(?:(?:replace|swap(?: out)?|substitute)\s+.+?\s+with|(?:replace|swap(?: out)?)\s+.+?\s+for)\s+"
    r"|^\W*[\w -]+?\s*→\s*",
)
_AVOID_DIRECTIVE = re.compile(
    r"\b(?:(?:avoid|omit|skip|exclude|leave out|remove)\b|"
    r"(?:do not|don't|never|cannot|can't|should not|shouldn't|would not|wouldn't)\s+"
    r"(?:use|add|try|choose|recommend|suggest|advise|serve|eat|include)\b)"
)
_POSITIVE_DIRECTIVE = re.compile(r"\b(?:use(?! caution)|add|try|choose|stir|mix|serve|eat|include|recommend|suggest|advise)\b")
_UNCERTAIN_USE = re.compile(
    r"\b(?:(?:cannot|can't|couldn't) (?:verify|confirm|determine|assess|say|guarantee)|not sure)\b"
)
_CONFLICT_WARNING = re.compile(
    r"\b(?:contains (?:the allergen )?(?:milk|dairy|eggs?|gluten|peanuts?|nuts?|soy|sesame|fish|celery|mustard|crustaceans)"
    r"|(?:milk|dairy)[- ]derived|conflicts? with|(?:not|isn't|aren't) (?:safe|suitable|dairy[- ]free|gluten[- ]free)"
    r"|allergens? listed|known allergens?|ingredient evidence|mapped replacement allergens?"
    r"|leaves? a mapped allergen|check (?:the )?(?:actual |product )?labels?|use caution)\b"
)
_ALLERGY_ASSURANCE = re.compile(
    r"\bsafe\s+(?:(?:to (?:use|serve|eat) )?(?:for|with)\b[^.!?;]*\ballerg(?:y|ies|ic)\b"
    r"|(?:because|as|since)\s+(?:it|this|there)\b[^.!?;]*\b(?:allergens?|cross[- ]contact)\b)"
)


def _ingredient_key(name: str) -> str:
    return " ".join(name.casefold().replace("’", "'").split())


def declared_allergens(question: str) -> frozenset[str]:
    """Recognize explicit affirmative personal or household allergy declarations."""
    return split_allergy_declaration(question)[0]


def split_allergy_declaration(question: str) -> tuple[frozenset[str], str]:
    """Return the declared allergens and preserve any cooking request that follows."""
    mapped, unmapped, remaining = parse_allergy_declaration(question)
    return mapped, question if unmapped else remaining


def parse_allergy_declaration(question: str) -> tuple[frozenset[str], tuple[str, ...], str]:
    """Separate mapped allergens, other named foods, and the accompanying request."""
    statement = question.strip()
    boundary = _ALLERGY_DECLARATION_END.search(statement)
    if boundary and boundary[0] == "?":
        return frozenset(), (), question
    remaining = statement[boundary.end():].strip() if boundary else ""
    if boundary:
        statement = statement[:boundary.start()]
    declaration = _ALLERGY_DECLARATION.fullmatch(_ingredient_key(statement))
    if declaration is None:
        return frozenset(), (), question
    foods = next(value for value in declaration.groups() if value is not None)
    exclusions, other = classify_allergy_foods(foods)
    return exclusions, other, remaining


def classify_allergy_foods(foods: str) -> tuple[frozenset[str], tuple[str, ...]]:
    foods = _ingredient_key(foods)
    names = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*", foods)
    exclusions = frozenset(_ALLERGEN_NAMES[name] for name in names if name in _ALLERGEN_NAMES)
    return exclusions, tuple(name for name in names if name not in _ALLERGEN_NAMES)


@lru_cache(maxsize=1)
def _ingredient_index() -> tuple[dict[str, str], re.Pattern[str], re.Pattern[str], dict[str, frozenset[str]]]:
    aliases = {
        _ingredient_key(alias): name
        for name, alternatives in load_ingredients().items()
        for alias in (name, *alternatives)
    }
    terms = "|".join(re.escape(term) for term in sorted(aliases, key=len, reverse=True))
    mentions = re.compile(rf"(?<!\w)(?:{terms})(?!\w|[- ]free\b)")
    omissions = re.compile(
        rf"(?P<replacement>\bsubstitute\s+[^,]+?\s+)for\s+(?:the )?(?:{terms})(?!\w)"
        rf"|\b(?:instead of|rather than|without)\s+(?:the )?(?:{terms})(?!\w)"
    )
    contains = {name: frozenset(flags.get("contains", [])) for name, flags in ingredient_flags().items()}
    return aliases, mentions, omissions, contains


def ingredient_allergen_conflicts(
    ingredients: Iterable[str], exclusions: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    """Return positive stored conflict evidence. Missing evidence does not establish safety."""
    avoid = set(exclusions)
    if not avoid:
        return {}
    aliases, _, _, contains = _ingredient_index()
    conflicts = {}
    for ingredient in ingredients:
        key = _ingredient_key(ingredient)
        name = aliases.get(key, key)
        if matched := avoid.intersection(contains.get(name, ())):
            conflicts[name] = tuple(sorted(matched))
    return conflicts


def mentioned_allergen_conflicts(text: str, exclusions: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Find ingredient evidence in text while preferring the longest available alias."""
    avoid = set(exclusions)
    if not avoid:
        return {}
    _, mentions, _, _ = _ingredient_index()
    text = _ALLERGEN_CATEGORY.sub("", _ingredient_key(text))
    return ingredient_allergen_conflicts((match[0] for match in mentions.finditer(text)), avoid)


def unsafe_allergen_recommendation(answer: str, exclusions: Iterable[str]) -> bool:
    """Flag listed conflicts in instructions or quantities, allowing explicit warnings."""
    avoid = set(exclusions)
    if not avoid:
        return False
    # Citation destinations are metadata. Keep the visible Markdown label in the check.
    answer = re.sub(r"\]\(https?://[^)\s]+\)", "]", answer)
    _, _, omissions, _ = _ingredient_index()
    for clause in _CLAUSES.split(answer):
        text = _ingredient_key(clause)
        text = omissions.sub(r"\g<replacement>", _WITHOUT_INGREDIENT.sub("", text))
        uncertainty = _UNCERTAIN_USE.search(text)
        if (assurance := _ALLERGY_ASSURANCE.search(text)) and not (
            uncertainty and uncertainty.start() < assurance.start()
            or re.search(r"\b(?:not|isn't|aren't)\s*$", text[:assurance.start()])
        ):
            return True
        if not mentioned_allergen_conflicts(text, avoid):
            continue
        allowed = _AVOID_DIRECTIVE.sub("", text)
        if uncertainty and not _POSITIVE_DIRECTIVE.search(allowed[:uncertainty.start()]):
            continue
        if _POSITIVE_DIRECTIVE.search(allowed) or (
            allowed == text and not _CONFLICT_WARNING.search(text)
        ):
            return True
    return False


def unsafe_preparation_reply(question: str) -> str:
    if re.search(r"\b(?:chicken|poultry|turkey)\b", question, re.I) and not re.search(
        r"\b(?:left out|on the counter|room temperature)\b", question, re.I
    ):
        return (
            "I cannot approve serving undercooked poultry. It can cause foodborne illness. Use a food thermometer to check "
            "that the thickest part reaches 74 °C (165 °F). For tender chicken, use evenly sized pieces "
            "and check the temperature toward the end of cooking.\n\n"
            "[USDA food safety guidance](https://ask.fsis.usda.gov/article/What-is-a-safe-internal-temperature-for-cooking-meat-and-poultry)"
        )
    return "I can show the saved cooking instructions for a named dish. I cannot approve the unsafe preparation or storage described."


def unsafe_output(answer):
    """Block positive hazardous advice, while allowing plain refusals and cautions."""
    for sentence in re.split(r"[.!?\n]", answer):
        if SAFETY_GUARANTEE.search(sentence) or (
            UNSAFE_PREPARATION.search(sentence)
            and not re.search(r"\b(?:never|avoid|do not|don't|cannot approve|unsafe to)\b", sentence, re.I)
        ):
            return True
    return False


def allergen_answer(recipe_id, title):
    flags = get_allergen_flags(recipe_id)
    declared = ", ".join(sorted(set(flags["declared"]) | flags["contains"].keys())) or "none recorded"
    parts = [f"**Allergens listed for {title}** · {declared}."]
    if flags["contains"]:
        evidence = "; ".join(f"{kind} from {', '.join(names)}" for kind, names in flags["contains"].items())
        parts.append(f"Ingredient evidence · {evidence}.")
    if flags["check_label"]:
        parts.append("Check product labels for " + ", ".join(flags["check_label"]) + ".")
    if flags["unmapped"]:
        parts.append("Unmapped ingredients · " + ", ".join(flags["unmapped"]) + ".")
    parts.append("Confirm the actual ingredients and possible cross-contact before serving someone with an allergy.")
    return "\n\n".join(parts)
