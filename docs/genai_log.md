# GenAI log

| Date | Who | Tool | What for (prompt summary) | What we checked / changed |
|---|---|---|---|---|
| 2026-11-30 | Vivi | Claude | Recipe format, data layer (flavor_data/), 3 sample recipes, docs | Recipes, cooking times and allergens checked by Vivi; code tested locally |
| 2026-12-01 | Vivi | Claude | 15 traditional recipes (8 Bosnian, 7 Italian) based on traditional sources (Accademia Italiana della Cucina, AVPN, Bosnian recipe sites), calorie estimates, new `calories_per_serving` field | Vivi reviews every recipe (quantities, times, tags, allergens) against her own knowledge of the dishes |
