"""Presentation of existing, validated turn content in the Streamlit chat."""
import re
from html import escape

import streamlit as st

from agent.adaptations import diet_variants
from agent.graph import format_ingredients
from flavor_data.recipes import get_recipe


SOURCE_LINK = re.compile(r"(?<!!)\[([^\[\]\n]+)\]\((https?://[^\s<>()]+)\)")
LABEL_AND_CONTACT = (
    "Verify every product label and cross-contact.",
    "Check package labels and cross-contact before serving.",
    "Checked against recorded ingredient flags. Check actual labels and cross-contact.",
    "Check package ingredients and cross-contact against your dietary requirements.",
    "Confirm the actual ingredients and possible cross-contact before serving someone with an allergy.",
    "Check the actual product labels and cross-contact.",
    "Check every package label and cross-contact.",
    "Check product labels and cross-contact.",
)
OTHER_SAFETY = (
    "It contains soy.",
    "Check product labels for dietary and allergen requirements.",
    "Check labels and the rest of the recipe for dietary and allergen requirements.",
    "Check the replacement’s ingredients and label against your dietary requirements.",
    "Check the source and product labels.",
)
SAFETY_GUARDS = {"stored allergen evidence", "ingredient allergen conflict", "unsafe preparation or storage request"}
PROVIDERS = {"tavily": "Tavily", "brave": "Brave", "themealdb": "TheMealDB", "registered": "Registered publisher"}


def take_section(body, section):
    """Remove a verbatim, line-delimited section of a known recipe template."""
    match = re.search(r"(?m)^" + re.escape(section) + r"[ \t]*(?=\n|$)", body) if section else None
    return (body[:match.start()] + body[match.end():], True) if match else (body, False)


def recipe_content(result, body):
    """Use a batch only when its structured sections match this turn's reply."""
    recipe_id = result.get("selected_recipe_id")
    title = result.get("selected_recipe_title")
    servings = result.get("selected_recipe_servings")
    if not recipe_id or not title or not servings or result.get("unresolved_recipe") or (
        result.get("generation_outcome") not in {None, "external recipe validated"}
        or result.get("guardrail") in SAFETY_GUARDS
        or result["action"] not in {"retrieval", "recipe_steps", "mcp_tool", "external_discovery"}
    ):
        return body, None
    external = result.get("external_recipe") or {}
    if external.get("recipe_id") != recipe_id:
        external = {}
    try:
        local = None if external else get_recipe(recipe_id)
    except KeyError:
        local = None
    adaptation = result.get("selected_recipe_adaptation")
    ingredients = result.get("selected_recipe_ingredients") or []

    def remove_ingredients(items):
        return take_section(body, format_ingredients({"ingredients": items}))

    body, has_ingredients = remove_ingredients(ingredients)
    if not has_ingredients and local:
        body, has_ingredients = remove_ingredients(local["ingredients"])
        if has_ingredients:
            ingredients, title, servings, adaptation = local["ingredients"], local["title"], local["servings"], None
    steps = result.get("selected_recipe_steps") or external.get("steps") or (local or {}).get("steps", [])
    step_list = "\n".join(f"{n}. {step}" for n, step in enumerate(steps, 1))
    body, has_steps = take_section(body, step_list)
    if not has_ingredients and not has_steps:
        return body, None
    headings = [f"{title} ({servings:g} servings)", f"{title} scaled to {servings:g} servings",
                f"**{title}** · {servings:g} servings"]
    if adaptation:
        headings.append(f"**{adaptation.capitalize()}**")
    if has_steps:
        headings.extend((f"Steps for {title}:", "**Preparation**"))
    for heading in headings:
        body, _ = take_section(body, heading)
    details = [f"{servings:g} servings"]
    if local and not adaptation:
        if minutes := local.get("cooking_time_min"):
            details.append(f"{minutes:g} min recorded cooking time")
        details.extend(local.get("dietary_tags", []))
    if adaptation:
        details.append(adaptation.capitalize())
    if external:
        details.append("External recipe")
    return body.strip(), {"title": title, "details": details, "ingredients": ingredients if has_ingredients else [],
                          "steps": steps if has_steps else [], "adaptation": adaptation}


def sources_and_body(body):
    """Move source links in Markdown form. Leave other Markdown constructs intact."""
    sources = {}
    remaining = []
    for line in body.splitlines():
        match = SOURCE_LINK.fullmatch(line.strip().removeprefix("- "))
        if match:
            label, url = match.groups()
            sources.setdefault(url, label)
            continue

        def move_link(match):
            label, url = match.groups()
            sources.setdefault(url, label)
            return "" if label in {"Adaptation source", "Ingredient Weight Chart"} else label

        remaining.append(SOURCE_LINK.sub(move_link, line).strip() if SOURCE_LINK.search(line) else line)
    return "\n".join(remaining).strip(), sources


def safety_and_body(result, body):
    # These are literal notices emitted by the graph and its saved adaptation profiles.
    # Leave all other prose intact, including distinct safety instructions.
    notice = []
    contact = [text for text in LABEL_AND_CONTACT if text in body]
    duplicate_checks = all(text in contact for text in LABEL_AND_CONTACT[:2])
    warnings = sorted((text for text in (*contact, *OTHER_SAFETY) if text in body), key=body.index)
    for text in warnings:
        body = body.replace(text, "")
        if not (duplicate_checks and text == LABEL_AND_CONTACT[1]):
            notice.append(text)
    body = body.strip()
    if result.get("guardrail") in SAFETY_GUARDS or result.get("generation_outcome") == "guardrail blocked":
        if body:
            return "", "\n\n".join(filter(None, (body, " ".join(notice))))
        body = ""
    return body, " ".join(notice)


def render_recipe(card):
    parts = [f'<h3 class="recipe-title">{escape(card["title"])}</h3>',
             f'<p class="recipe-meta">{escape(" · ".join(card["details"]))}</p>']
    if card["ingredients"]:
        formatted = format_ingredients({"ingredients": card["ingredients"]}).splitlines()
        rows = []
        for ingredient, line in zip(card["ingredients"], formatted):
            amount = line.removeprefix("- ").removesuffix(" " + ingredient["name"])
            rows.append(f"<li><span>{escape(ingredient['name'])}</span><b>{escape(amount)}</b></li>")
        parts.append('<h4 class="recipe-section">Ingredients</h4><ul class="recipe-ingredients" role="list">'
                     + "".join(rows) + "</ul>")
    if card["steps"]:
        parts.append('<h4 class="recipe-section">Preparation</h4><ol class="recipe-steps">'
                     + "".join(f"<li>{escape(step)}</li>" for step in card["steps"]) + "</ol>")
    if card.get("adaptation_detail"):
        parts.append('<h4 class="recipe-section">Adaptation</h4>'
                     f'<p class="recipe-adaptation">{escape(card["adaptation_detail"])}</p>')
    with st.container(border=True):
        st.html("".join(parts))


def render_turn(result, publisher_url):
    body, card = recipe_content(result, result["answer"])
    body, links = sources_and_body(body)
    body, notice = safety_and_body(result, body)
    adaptation = (card or {}).get("adaptation")
    adaptation_url = result.get("selected_recipe_source")
    if adaptation and adaptation_url:
        links.setdefault(adaptation_url, "Adaptation source")
        variant = diet_variants().get(result["selected_recipe_id"], {}).get(result.get("selected_diet_variant"), {})
        basis, _ = safety_and_body({}, variant.get("basis", ""))
        if basis:
            body, shown = take_section(body, basis)
            if shown:
                card["adaptation_detail"] = basis
    if publisher_url:
        links.setdefault(publisher_url, "Original recipe source" if adaptation else "Recipe source")
    if card:
        render_recipe(card)
    if body:
        st.markdown(body)
    if notice:
        st.warning("**Safety and dietary notes**\n\n" + notice, icon=":material/info:")
    external = result.get("external_retrieval") or {}
    provider = PROVIDERS.get(external.get("provider"))
    evidence = result.get("last_source") if result.get("generation_outcome") == "validated and cited" else None
    if result.get("generation_outcome") == "saved substitution fallback":
        evidence = "Saved substitution evidence"
    if links or provider or evidence or card:
        st.html('<div class="turn-sources">Sources</div>')
        if provider:
            st.caption(" · ".join((provider, external["status"])))
        elif card and not external and not result.get("external_recipe"):
            st.caption("Flavor Chef recipe collection")
        if evidence:
            st.markdown(evidence)
        if links:
            st.markdown("\n".join(f"- [{label}]({url})" for url, label in links.items()))
