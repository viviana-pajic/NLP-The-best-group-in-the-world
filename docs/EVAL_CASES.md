# Evaluation cases

All cases go into **one file**, `data/eval_cases.json`. Everyone adds 6, so we get 18. Muneeb runs Ragas on them. Tommy checks the routes and tool results.

```json
{
  "id": "vivi-06",
  "author": "Vivi",
  "category": "retrieval_then_tool",
  "history": ["What do I need for Bosnian grah?"],
  "user_input": "Scale it to 8 servings.",
  "expected_route": "mcp_tool",
  "expected_recipe_ids": ["bosnian_grah"],
  "reference": "For 8 servings: 1000 g white beans, 600 g smoked beef, ..."
}
```

| Field | Meaning |
|---|---|
| `id` | `yourname-01` … `yourname-06` |
| `category` | `lookup` (ingredient or dietary), `substitution`, `conversion` (unit conversion or scaling), `retrieval_then_tool` (follow-up), `conversational` |
| `history` | earlier user messages in the same chat (`[]` if none) |
| `user_input` | the question (= Ragas `user_input`) |
| `expected_route` | what the agent should do: `retrieval`, `mcp_tool` or `conversation` |
| `expected_recipe_ids` | recipe(s) that hold the answer (`[]` for conversational / pure conversion) |
| `reference` | the correct answer, written from the recipe file (= Ragas `reference`) |

## Split (Tomislav's plan: 6 / 4 / 4 / 2 / 2)

| | lookup | substitution | conversion | retrieval_then_tool | conversational |
|---|---|---|---|---|---|
| Vivi | 3 | 2 | – | 1 | – |
| Tommy | – | – | 4 | 1 | 1 |
| Muneeb | 3 | 2 | – | – | 1 |
| **Total** | **6** | **4** | **4** | **2** | **2** |

Write the `reference` only from what is in our recipe files, otherwise Faithfulness and Context Recall are meaningless. Use your own recipes for your questions.
