"""Neo4j retrieval of recipe-scoped substitution paths and allergen evidence."""
import os
from pathlib import Path

from dotenv import dotenv_values
from .connectivity import is_loopback, offline_enabled

from .recipes import load_recipes
from .semantics import ingredient_flags, ingredient_form, load_rules, normalized_target

CORPUS_VERSION = "flavor-chef-v3"
ENV = Path(__file__).resolve().parents[1] / ".env"
DIET_EXCLUSIONS = {"dairy-free": {"milk"}, "gluten-free": {"gluten"}, "vegan": {"milk", "eggs", "fish", "crustaceans"}}
ANIMAL_INGREDIENTS = {"chicken", "minced beef", "minced lamb", "minced pork", "smoked beef",
                      "smoked sausage", "smoked beef ribs", "lean beef rump", "pancetta", "guanciale",
                      "lamb", "stewing beef", "beef tallow", "cooked breaded beef cutlet", "cooked ham", "pork lard"}

INGEST = """
UNWIND $recipes AS r
MERGE (recipe:FCRecipe {key: r.key})
SET recipe.id = r.id, recipe.title = r.title, recipe.version = $version,
    recipe.owner = 'flavor-chef', recipe.tags = r.tags
FOREACH (name IN r.ingredients |
  MERGE (i:FCScopedIngredient {key: $version + ':' + name})
  SET i.name = name, i.version = $version, i.owner = 'flavor-chef'
  MERGE (recipe)-[:USES]->(i))
FOREACH (name IN r.tags |
  MERGE (t:FCDiet {name: name})
  MERGE (recipe)-[:DECLARED_DIET]->(t))
FOREACH (rule IN r.rules |
  MERGE (s:FCSubstitution {key: rule.key})
  SET s.note = rule.note, s.source = rule.source, s.unit = rule.unit, s.target = rule.target,
      s.version = $version, s.owner = 'flavor-chef'
  MERGE (recipe)-[:DOCUMENTS]->(s)
  MERGE (original:FCScopedIngredient {key: $version + ':' + rule.original})
  SET original.name = rule.original, original.version = $version, original.owner = 'flavor-chef'
  MERGE (s)-[:REPLACES]->(original)
  FOREACH (part IN rule.parts |
    MERGE (replacement:FCScopedIngredient {key: $version + ':' + part.name})
    SET replacement.name = part.name, replacement.version = $version, replacement.owner = 'flavor-chef'
    MERGE (s)-[e:REPLACEMENT]->(replacement)
    SET e.ratio = part.ratio))
"""

INGEST_FLAGS = """
UNWIND $flags AS f
MERGE (i:FCScopedIngredient {key: $version + ':' + f.name})
SET i.name = f.name, i.version = $version, i.owner = 'flavor-chef',
    i.check_label = f.check_label, i.label_flags = f.label_flags
FOREACH (name IN f.contains |
  MERGE (a:FCAllergen {name: name})
  MERGE (i)-[:CONTAINS]->(a))
"""

LOOKUP = """
MATCH (recipe:FCRecipe {key: $key})-[:DOCUMENTS]->(s)-[:REPLACES]->(original)
WHERE $ingredient IS NULL OR original.name = $ingredient
OPTIONAL MATCH (s)-[r:REPLACEMENT]->(part)
OPTIONAL MATCH (part)-[:CONTAINS]->(allergen)
WITH recipe, s, original, part, r, collect(allergen.name) AS allergens
WITH recipe, s, original,
     collect(CASE WHEN part IS NULL THEN null ELSE
       {name: part.name, ratio: r.ratio, allergens: allergens, check_label: coalesce(part.check_label, true),
        label_flags: coalesce(part.label_flags, [])}
     END) AS parts
OPTIONAL MATCH (recipe)-[:USES]->(remaining)
WHERE remaining.name <> original.name
OPTIONAL MATCH (remaining)-[:CONTAINS]->(remaining_allergen)
WITH recipe, s, original, parts, remaining, collect(remaining_allergen.name) AS remaining_allergens
WITH recipe, s, original, parts, collect(CASE WHEN remaining IS NULL THEN null ELSE
     {name: remaining.name, allergens: remaining_allergens, check_label: coalesce(remaining.check_label, true),
      label_flags: coalesce(remaining.label_flags, [])} END) AS untouched
RETURN recipe.title AS recipe, original.name AS original, s.target AS target, s.note AS note,
       s.unit AS unit, s.source AS source, parts, untouched, recipe.tags AS declared_diet,
       any(p IN parts WHERE any(a IN p.allergens WHERE toLower(a) IN $avoid)) AS conflicts,
       any(p IN parts WHERE p.check_label) AS label_check,
       [p IN untouched WHERE any(a IN p.allergens WHERE toLower(a) IN $avoid)] AS remaining_conflicts,
       [p IN parts + untouched WHERE p.check_label AND
          (size(p.label_flags) = 0 OR any(a IN p.label_flags WHERE toLower(a) IN $avoid))] AS uncertain_ingredients
ORDER BY original, target
"""

# Delete only edges produced by this namespace. Unexpected external edges make the
# subsequent plain DELETE fail, rolling back the transaction instead of detaching them.
CLEAR_EDGES = """
MATCH (n {owner: 'flavor-chef', version: $version})-[edge]->(target)
WHERE (n:FCRecipe OR n:FCSubstitution OR n:FCScopedIngredient)
  AND ((type(edge) IN ['USES','DOCUMENTS','REPLACES','REPLACEMENT']
        AND target.owner = n.owner AND target.version = n.version)
       OR (type(edge) = 'DECLARED_DIET' AND n:FCRecipe AND target:FCDiet)
       OR (type(edge) = 'CONTAINS' AND n:FCScopedIngredient AND target:FCAllergen))
DELETE edge
"""
CLEAR_NODES = """
MATCH (n {owner: 'flavor-chef', version: $version})
WHERE n:FCRecipe OR n:FCSubstitution OR n:FCScopedIngredient
DELETE n
"""


def synchronize(tx, recipes, flags, version):
    # One lock serializes writers before any deletion. Readers see the committed snapshot.
    tx.run("MERGE (lock:FCIngestion {version: $version}) "
           "SET lock.lock_counter = coalesce(lock.lock_counter, 0) + 1", version=version).consume()
    tx.run(CLEAR_EDGES, version=version).consume()
    tx.run(CLEAR_NODES, version=version).consume()
    tx.run(INGEST, recipes=recipes, version=version).consume()
    tx.run(INGEST_FLAGS, flags=flags, version=version).consume()


def graph_records():
    ratios = load_rules()
    sources = {}
    import json
    for filename in ("pakistani_recipe_sources.json", "argentinian_recipe_sources.json"):
        ledger = Path(__file__).resolve().parents[1] / "docs" / filename
        for item in json.loads(ledger.read_text(encoding="utf-8"))["recipes"]:
            sources[item.get("id") or item["recipe_id"]] = item.get("url") or item["source_url"]
    for recipe in load_recipes():
        rid = recipe["id"]
        rows = []
        for i, sub in enumerate(recipe["substitutions"]):
            targets = normalized_target(sub["substitute"])
            rule = ratios.get(rid, {}).get(sub["ingredient"], {})
            weights = rule.get("parts", {})
            if set(weights) != set(targets):
                weights = {}
            unit = next(item["unit"] for item in recipe["ingredients"] if item["name"] == sub["ingredient"])
            rows.append({"key": f"{CORPUS_VERSION}:{rid}:{i}", "original": ingredient_form(sub["ingredient"], unit),
                         "target": sub["substitute"], "note": sub.get("note", ""),
                         "source": rule.get("source") or sources.get(rid),
                         "unit": rule.get("unit") if weights else None,
                         "parts": [{"name": t, "ratio": weights.get(t)} for t in targets]})
        yield {"key": f"{CORPUS_VERSION}:{rid}", "id": rid, "title": recipe["title"],
               "tags": recipe["dietary_tags"], "rules": rows,
               "ingredients": [ingredient_form(i["name"], i["unit"]) for i in recipe["ingredients"]]}


def graph_configured():
    return bool(os.getenv("FLAVOR_NEO4J_URI") or dotenv_values(ENV).get("FLAVOR_NEO4J_URI"))


def connect():
    from neo4j import GraphDatabase

    file_env = dotenv_values(ENV)
    uri = os.getenv("FLAVOR_NEO4J_URI") or file_env.get("FLAVOR_NEO4J_URI")
    if not uri:
        raise ValueError("Set FLAVOR_NEO4J_URI to enable GraphRAG.")
    if offline_enabled() and not is_loopback(uri):
        raise ValueError("Offline mode requires a loopback Neo4j endpoint.")
    user = os.getenv("FLAVOR_NEO4J_USER") or file_env.get("FLAVOR_NEO4J_USER") or "neo4j"
    password = os.getenv("FLAVOR_NEO4J_PASSWORD") or file_env.get("FLAVOR_NEO4J_PASSWORD")
    return GraphDatabase.driver(uri, auth=(user, password) if password else None,
                                connection_timeout=4, max_transaction_retry_time=0)


def ingest():
    recipes = list(graph_records())
    flags = [{"name": name, "contains": flag.get("contains", []), "check_label": "check_label" in flag,
              "label_flags": flag.get("check_label", [])}
             for name, flag in ingredient_flags().items()]
    with connect() as driver:
        for label, prop in (("FCRecipe", "key"), ("FCScopedIngredient", "key"), ("FCSubstitution", "key"),
                            ("FCAllergen", "name"), ("FCDiet", "name"), ("FCIngestion", "version")):
            driver.execute_query(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE")
        with driver.session() as session:
            session.execute_write(synchronize, recipes, flags, CORPUS_VERSION)
    return {"recipes": len(recipes), "ingredient_flags": len(flags), "substitutions": sum(len(r["rules"]) for r in recipes)}


def substitution_paths(recipe_id: str, ingredient: str | None = None, avoid: list[str] | None = None,
                       diet: list[str] | None = None) -> dict:
    """Return documented paths, including conflicts. No transitive replacement is inferred."""
    diet = set(diet or [])
    if diet - (DIET_EXCLUSIONS.keys() | {"vegetarian"}):
        raise ValueError("Supported dietary checks are dairy-free, gluten-free, vegan and vegetarian.")
    exclusions = {a.casefold() for a in avoid or []}
    exclusions.update(a for mode in diet for a in DIET_EXCLUSIONS.get(mode, ()))
    with connect() as driver:
        rows, _, _ = driver.execute_query(LOOKUP, key=f"{CORPUS_VERSION}:{recipe_id}", ingredient=ingredient,
                                          avoid=sorted(exclusions), routing_="r")
    paths = [row.data() for row in rows]
    for path in paths:
        ingredients = path["parts"] + path["untouched"]
        path["known_animal_conflicts"] = sorted({item["name"] for item in ingredients
                                                 if item["name"] in ANIMAL_INGREDIENTS}) if diet & {"vegan", "vegetarian"} else []
    return {"recipe_id": recipe_id, "version": CORPUS_VERSION, "requested_diet": sorted(diet),
            "dietary_scope": "Known ingredient conflicts and mapped allergens only. Unknown products can change suitability.",
            "paths": paths}


if __name__ == "__main__":
    print(ingest())
