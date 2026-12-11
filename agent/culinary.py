"""Short source-grounded explainers for common kitchen questions."""

import re

LEAVENING_SOURCE = "https://www.kingarthurbaking.com/blog/2021/09/10/baking-soda-vs-baking-powder-substitutions"
CARDS = (
    (r"\b(?:knead\w*|windowpane)\b", "A visual guide to bread baking",
     "https://www.kingarthurbaking.com/blog/2023/12/07/visual-guide-bread-baking",
     "Kneading helps organize gluten into strands. The resulting dough can stretch and spring back. "
     "For a windowpane check, gently stretch a small portion and see whether it forms a thin film before tearing."),
    (r"\bmaillard\b|\bbrown\w*.{0,30}\bcrust\b|\bcrust\b.{0,30}\bbrown\w*", "Maillard browning",
     "https://www.kingarthurbaking.com/blog/2022/02/15/understanding-the-maillard-reaction-in-baking",
     "Heat drives reactions between amino acids and certain sugars, contributing to a golden crust and new flavors. "
     "Acidity can slow the reaction. Excessive browning can become bitter."),
    (r"\bproof\w*\b|\bdough\b.{0,25}\brise\b", "Yeast baking guide",
     "https://www.kingarthurbaking.com/learn/guides/yeast-baking",
     "Yeast produces gas during fermentation and the dough expands. Bread can have an initial rise and another "
     "after shaping. Dough behavior and recipe directions matter because rising times vary."),
)
PRIVATE = re.compile(r"\b(?:i|my|we|our|allergy|allergic|medical|address|email|telephone|phone)\b", re.I)
DISH_REQUEST = re.compile(
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:"
    r"(?:find|search for|look up|give me|show me)\s+(?:(?:me|us)\s+)?(?:an?\s+)?"
    r"(?:(?:online|external)\s+)?recipe\s+for|"
    r"(?:(?:i (?:want|need|would like)|i['’]d like)\s+(?:an?\s+)?)?recipe\s+for|"
    r"(?:find|search for|look up|give me|show me)\s+(?:(?:me|us)\s+)?(?:the\s+)?"
    r"(?:ingredients|steps|directions|instructions)\s+(?:for|to make)|"
    r"(?:i (?:want|would like)|i['’]d like|we (?:want|would like))\s+to\s+(?:make|prepare|cook|bake)|"
    r"how (?:do|can|should) (?:i|we|you)\s+(?:make|prepare|cook|bake)|"
    r"what (?:goes into|are the ingredients (?:in|for|of))|"
    r"(?:find|search for|look up|give me|show me)(?:\s+(?:me|us))?(?=\s+.+\s+recipe\b)"
    r")\s+(.+)", re.I,
)
DISH_SUFFIX = re.compile(
    r"\s+(?:for\s+(?=[\w -]+\s+(?:guests?|people|servings?|portions?|diners?)\b)|"
    r"(?:and\s+)?(?:scale|convert|compare|give|show|adapt|include|serve)\b|(?:online|on the web)\s*$)", re.I,
)
NON_DISH = re.compile(r"\b(?:some|something|anything|food|dishes|recipes|pantry|dinner|lunch|allergens?|"
                      r"allergies|intoleran\w*|vegan|vegetarian|gluten|dairy|without|safe|safely|password|token)\b", re.I)


def public_dish(question):
    """Extract a short dish name without forwarding follow-up instructions or personal details."""
    first_clause = re.split(r"[,!?;\n]|\.(?!\d)", question.strip().strip('"“”'), maxsplit=1)[0]
    if not (match := DISH_REQUEST.match(first_clause)):
        return None
    dish = DISH_SUFFIX.split(match[1], maxsplit=1)[0].strip()
    dish = re.sub(r"^(?:(?:an?|the|authentic|traditional)\s+)+|\s+recipe$", "", dish, flags=re.I)
    if (re.fullmatch(r"[\w'’ -]{2,65}", dish) and any(char.isalpha() for char in dish)
            and not PRIVATE.search(dish) and not NON_DISH.search(dish)
            and not re.match(r"(?:it|this|that|one|another|your|their|his|her)\b", dish, re.I)
            and not re.search(r"\d|\b(?:from|using|under|less|more|if)\b", dish, re.I)):
        return dish.replace("’", "'")
    return None


def culinary_passages(question):
    return [{"section": title, "title": title, "source": url, "text": text}
            for pattern, title, url, text in CARDS if re.search(pattern, question, re.I)]


def public_topic(question):
    explicit = re.fullmatch(r"\s*(?:research|look up online|search online for)\s+([^!]{5,140})[.!]?\s*", question, re.I)
    ordinary = re.fullmatch(r"\s*((?:how (?:does|do you|can you)|why|what is|what's the difference)\b[^!]{5,125})[.!]?\s*", question, re.I)
    match = explicit or ordinary
    if match and not PRIVATE.search(match[1]) and re.search(
        r"\b(?:bak\w*|bread|dough|emuls\w*|sauce|roast\w*|broth|knead\w*|ferment\w*|"
        r"culinary|kitchen|poach\w*|brais\w*|seasoning|carameli[sz]\w*|blanch\w*|saute\w*)\b",
        match[1], re.I
    ):
        return match[1].strip().rstrip(".?")


def culinary_answer(question: str) -> str | None:
    if re.search(r"\b(?:baking soda|bicarbonate of soda|baking powder)\b", question, re.I):
        return (
            "Baking soda needs an acid in the batter, such as yogurt or lemon juice, to release carbon dioxide. "
            "Baking powder already contains both an acid and a base. "
            "In a cake, use the leavener the recipe specifies. A direct 1:1 swap can change the rise, taste and texture. "
            "If you share the recipe and which leavener you have, I can help assess your options.\n\n"
            f"[King Arthur Baking’s comparison]({LEAVENING_SOURCE})"
        )
    if re.search(r"\b(?:beginner cook|new to cooking|learn (?:to cook|how to cook)|not .{0,30}good at cooking|"
                 r"where (?:do i|should i) start (?:with|learning) cooking)\b", question, re.I):
        return (
            "Start with Kachumber to practise chopping and tasting as you go. "
            "Read the whole recipe first, gather the ingredients, then chop one vegetable at a time. "
            "For a first hot dish, try Masoor Dal to practise a gentle simmer. "
            "Would you rather start with the salad or the lentils?"
        )
    return None
