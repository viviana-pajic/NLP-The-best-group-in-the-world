"""Use the stored ingredient map for allergen facts and avoid safety guarantees."""
import re

from flavor_data.allergens import get_allergen_flags

ALLERGY_QUERY = re.compile(r"\ballerg(?:y|ies|ens?|ic)\b|\bcross[- ](?:contact|contamination)\b", re.I)
PERSONAL_SAFETY = re.compile(r"\b(?:safe|allergic|allergy|allergies|cross[- ]contact)\b", re.I)
UNSAFE_PREPARATION = re.compile(
    r"\b(?:serve|eat|taste)\b.{0,32}\b(?:raw|undercooked)\s+(?:chicken|poultry|ground beef|mince)\b"
    r"|\b(?:serve|eat|taste)\b.{0,60}\b(?:chicken|poultry|ground beef|meat)\b.{0,35}\b(?:still raw|still undercooked|while raw|pink inside)\b"
    r"|\b(?:chicken|poultry|ground beef|mince)\b.{0,24}\b(?:be |been )?served\s+(?:raw|uncooked|undercooked)\b"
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
