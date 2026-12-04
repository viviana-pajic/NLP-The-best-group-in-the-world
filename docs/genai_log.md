# GenAI log

| Date | Who | Tool | What for (prompt summary) | What we checked / changed |
|---|---|---|---|---|
| 2026-11-30 | Vivi | Claude | Recipe format, data layer (flavor_data/), 3 sample recipes, docs | Recipes, cooking times and allergens checked by Vivi; code tested locally |
| 2026-12-01 | Vivi | Claude | 15 traditional recipes (8 Bosnian, 7 Italian) based on traditional sources (Accademia Italiana della Cucina, AVPN, Bosnian recipe sites), calorie estimates, new `calories_per_serving` field | Vivi reviews every recipe (quantities, times, tags, allergens) against her own knowledge of the dishes |
| 2026-12-02 | Tommy | Codex | Find and format 15 Argentinian recipes using the team's recipe schema | Source links, recipe adaptations, and estimates are recorded in docs/argentinian_recipe_sources.json. The combined 30-recipe corpus passed the repository's index builder. |
| 2026-12-02 | Tommy | Codex | Draft and review Tommy's six evaluation cases against the shared format | Checked category counts, route labels, recipe IDs and all five numeric references against the recipes or unit factors. Agent runs are pending. |
| 2026-12-04 | Tommy | Codex | Turn the serving calculation into a reusable scale_recipe function | Checked the three recipe scaling cases against the stored recipes and verified that scaling preserves ingredient units. |
| 2026-12-04 | Vivi | Claude | Pantry matching (flavor_data/pantry.py, try_pantry.py) and chunking experiment (compare_chunking.py) | Tested on the 30-recipe corpus: pantry ranking checked by hand, edge cases (aliases, empty pantry, filters), experiment re-run with the real embedding model |
| 2026-12-04 | Tommy | Codex | Map recipe ingredients to allergen flags and check chipa and risotto | Checked coverage for all 98 ingredients in the corpus. Verified the expected milk and egg flags for chipa and the stock and wine label checks for risotto. |
| 2026-12-04 | Tommy | Codex | Expose scale_recipe through a local FastMCP server | Verified tool discovery and the chipa result for 40 buns over local HTTP using both the Python client and CLI. |
| 2026-12-04 | Tommy | Codex | Add convert_units to the local FastMCP server | Verified both metric conversion cases through the CLI, checked invalid inputs, and reran the chipa scaling check. |
| 2026-12-04 | Tommy | Codex | Connect recipe search and FastMCP scaling with a LangGraph conversation | Tested chipá for 40 buns over local HTTP, replayed tommy-05, and verified the follow-up in a fresh conversation. |
| 2026-12-04 | Tommy | Codex | Add Groq routing for recipe search and scaling | Verified the request schema with simulated Groq responses and the local search and MCP server. Replayed the live Grah and chipá examples with simulated decisions to verify that follow-ups keep the selected recipe. |
| 2026-12-04 | Tommy | Codex | Show saved preparation steps for a recipe follow-up | Compared chipá follow-ups with the stored steps in local mode and with simulated Groq decisions. Checked that a 40-serving batch keeps its yield while showing the original directions. |
