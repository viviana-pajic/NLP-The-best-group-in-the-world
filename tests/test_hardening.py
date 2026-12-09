import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from agent.graph import build_graph
from agent.telemetry import run_turn
from flavor_data.recipes import check_recipe, get_recipe


class FinalGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_optional_output_rail_covers_a_saved_rule_response(self):
        rails = AsyncMock()
        rails.allow_input.return_value = True
        rails.allow_output.return_value = False
        graph = build_graph(rails=rails)
        result = await run_turn(graph, "What goes into Sweet Lassi?",
                                {"configurable": {"thread_id": "all-routes-rail"}})
        rails.allow_output.assert_awaited_once()
        self.assertIn("plain yogurt", rails.allow_output.await_args.args[1])
        self.assertEqual(result["generation_outcome"], "guardrail blocked")
        self.assertIn("output guardrail", result["component_ms"])
        self.assertNotIn("yogurt", result["answer"])

    async def test_neutral_raw_ingredient_question_reaches_router(self):
        from agent.routing import RouteDecision
        router = AsyncMock(return_value=RouteDecision(route="retrieval", recipe_name=None, target_servings=None,
                                                      conversion=None))
        graph = build_graph(router=router)
        with patch("agent.graph.retrieve", return_value=[]):
            await run_turn(graph, "How do I cook raw chicken safely?",
                           {"configurable": {"thread_id": "raw-is-ingredient"}})
        router.assert_awaited_once()

    def test_numeric_schema_rejects_bool_and_nonfinite_amount(self):
        recipe = get_recipe("chapati")
        recipe["servings"] = True
        recipe["ingredients"][0]["quantity"] = float("inf")
        self.assertEqual(len(check_recipe(recipe, "chapati.json")), 2)


@unittest.skipUnless(os.getenv("FLAVOR_NEO4J_URI"), "requires live Neo4j")
class GraphSyncTests(unittest.TestCase):
    def test_reingestion_replaces_owned_edges_and_preserves_other_scope(self):
        from flavor_data.neo4j_graph import connect, synchronize
        version = "regression-" + uuid4().hex
        neighbor = version + "-other"
        def recipes(scope, *parts):
            return [{"id": "test", "key": scope + ":test", "title": "Synthetic fixture",
                     "ingredients": ["lemon"], "tags": [], "rules": [
                         {"key": scope + ":test:0", "original": "lemon", "target": "test choice",
                          "note": "", "source": None, "unit": None,
                          "parts": [{"name": p, "ratio": None} for p in parts]}
                     ] if parts else []}]
        def flags(*items):
            return [{"name": "lemon", "contains": list(items), "check_label": False, "label_flags": []}]
        def count(query, scope):
            return driver.execute_query(query, scope=scope).records[0]["total"]
        replacements = ("MATCH (s:FCSubstitution {version: $scope})-[:REPLACEMENT]->() "
                        "RETURN count(*) AS total")
        allergens = ("MATCH (:FCScopedIngredient {version: $scope})-[:CONTAINS]->() "
                     "RETURN count(*) AS total")
        with connect() as driver, driver.session() as session:
            try:
                session.execute_write(synchronize, recipes(version, "lime juice", "water"), flags("milk"), version)
                session.execute_write(synchronize, recipes(neighbor, "lime juice"), flags(), neighbor)
                self.assertEqual(count(replacements, version), 2)
                self.assertEqual(count(allergens, version), 1)
                session.execute_write(synchronize, recipes(version, "water"), flags(), version)
                self.assertEqual(count(replacements, version), 1)
                self.assertEqual(count(allergens, version), 0)
                session.execute_write(synchronize, recipes(version), flags(), version)
                self.assertEqual(count(replacements, version), 0)
                self.assertEqual(count(replacements, neighbor), 1)
            finally:
                session.execute_write(synchronize, [], [], version)
                session.execute_write(synchronize, [], [], neighbor)
