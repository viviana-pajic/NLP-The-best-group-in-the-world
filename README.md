# Flavor Chef: Agentic Culinary Assistant

NLP & LLM Challenge, 3APPAI Deep Learning, Thomas More 2026–2027.

A pantry-to-dinner assistant: *"What can I cook in 25 minutes with pasta, garlic, olive oil and chili flakes?"*
It is built with LlamaIndex + Chroma (RAG), LangGraph (agent), FastMCP (tools), Groq (LLM), Ragas (evaluation) and Streamlit (UI).

**Deadline: Friday 11 December, 17:00.** One ZIP per team with the PDF report, runnable Python files and a slide deck.

## Who owns what

| Part | Owner | Folder |
|---|---|---|
| Recipe data, ingredient matching, retrieval (LlamaIndex + Chroma, chunking experiment) | Vivi | `data/`, `flavor_data/` |
| LangGraph agent, FastMCP server (pantry, scaling, unit conversion), token/latency telemetry | Tommy | `agent/`, `mcp_server/` |
| Ragas evaluation, Streamlit UI | Muneeb | `evaluation/`, `app/` |

Everyone writes **15 recipes** and **6 evaluation cases**, and reviews another teammate's cases.

## Repository structure

```
data/
  recipes/            one JSON file per recipe          -> docs/RECIPE_FORMAT.md
  ingredients.json    ingredient names + aliases
  eval_cases.json     evaluation questions (all of us)  -> docs/EVAL_CASES.md
flavor_data/          data layer: load recipes, chunking, Chroma, retrieve()   [Vivi]
agent/                LangGraph agent                                         [Tommy]
mcp_server/           FastMCP server                                          [Tommy]
evaluation/           Ragas scripts                                           [Muneeb]
app/                  Streamlit UI                                            [Muneeb]
docs/                 formats, example outputs, report material
build_index.py        check recipes + build the vector store
try_retrieval.py      ask a question, see the retrieved chunks
try_pantry.py         pantry-to-dinner example
compare_chunking.py   experiment: fixed-size vs section chunks          -> results/
compare_rerank.py     experiment: with vs without the reranker          -> results/
results/              experiment results (CSV) for the report
requirements.txt      all Python packages (add yours here)
```

`agent/`, `mcp_server/`, `evaluation/` and `app/` are created by their owners.

Tommy's 15 Argentinian recipes are in `data/recipes/`, with sources and estimates in `docs/argentinian_recipe_sources.json`. His six evaluation cases are in `data/eval_cases.json`.

## Setup (once)

The December integration run used 64-bit Python 3.13 on Windows. The team originally targeted Python 3.11 or 3.12.

```bash
git clone https://github.com/viviana-pajic/NLP-The-best-group-in-the-world.git
cd NLP-The-best-group-in-the-world
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
python build_index.py            # first run downloads the embedding model (~130 MB)
python try_retrieval.py
```

`chroma_db/` (the vector store) is **not** in Git. Everyone builds it locally with `python build_index.py`. Run it again after `git pull` if recipes changed.

## Using the data layer from your code

Run your scripts from the repository root, so `import flavor_data` works.

```python
from flavor_data import retrieve, get_recipe, normalize, match_pantry, find_recipes_for_pantry

# 1) Retrieval: for the agent's "retrieve" route, the UI chunk panel and Ragas
hits = retrieve("Can I make grah with canned beans?", strategy="section", top_k=4)
# optional filters: diet=["vegetarian"], max_time=30
# optional: rerank=True -> a cross-encoder re-orders the top 10 vector hits (more precise, slower)
# each hit: {"text", "score", "recipe_id", "title", "section", "strategy", "reranked"}

contexts = [h["text"] for h in hits]          # -> Ragas retrieved_contexts / LLM prompt

# 2) Full recipe with quantities: for the MCP scale_recipe tool
recipe = get_recipe("bosnian_grah")
recipe["servings"]                             # 4
recipe["ingredients"]                          # [{"name": "white beans", "quantity": 500, "unit": "g"}, ...]

# 3) Ingredient names: for the pantry
normalize("pasta")       # -> "spaghetti"
normalize("suho meso")   # -> "smoked beef"
normalize("dragon fruit")  # -> None (unknown, tell Vivi to add it)

# 4) Pantry-to-dinner: "What can I cook in 25 minutes with what I have?"
pantry = ["pasta", "garlic", "olive oil", "chili flakes"]
find_recipes_for_pantry(pantry, question="quick dinner", max_time=25, top_n=3)
# -> best first (fewest missing ingredients, most on hand, then quickest):
# [{"recipe_id", "title", "cooking_time_min", "have": [...], "missing": [...], "unknown_pantry_items": [...]}, ...]
match_pantry("spaghetti_aglio_olio", pantry)   # one recipe vs the pantry, same dict
```

A real output example is in `docs/example_retrieve_output.json`.

- **Pantry (Tommy):** the agent sends the ingredient list and filters to FastMCP’s `suggest_pantry_recipes()`, which calls `find_recipes_for_pantry()`. It checks the saved catalog for at least one match beyond staples. Ingredient aliases work, eggs cover egg yolks, and assumed staples are listed separately. Plain Python ranks the results and reports what you have and what you still need.
- **Reranker:** `retrieve(..., rerank=True)` uses the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (downloaded once, ~90 MB; we first tried `BAAI/bge-reranker-base`, but its 1.1 GB download failed on my laptop). The default stays `rerank=False`, so existing calls are unchanged.
- **Chunking strategies:** `"section"` (one chunk per overview / ingredients / steps / substitutions) and `"fixed"` (128 tokens, 20 overlap). Both are built by `build_index.py`, so the same questions can be compared.

## Retrieval experiments (Vivi)

Both use the `retrieval` questions in `data/eval_cases.json`, need no LLM, and save CSV files in `results/`. Run them again when new eval cases are added.

```bash
python compare_chunking.py --show-misses   # fixed-64 / 128 / 256 vs section chunks
python compare_rerank.py --show-top        # vector search alone vs + reranker (also time per question)
```

They report hit@1 (top chunk from the right recipe), MRR, the average context tokens sent to the LLM, and for the reranker the search time per question. The Ragas comparison is done with the same questions by running the Ragas script with `strategy="fixed"` / `"section"` and `rerank=False` / `True`.

## Conversation routes (Tommy)

Run the demo with `python -m agent.demo --groq`. Groq’s `openai/gpt-oss-20b` is the submission baseline.

| When you say… | What Flavor Chef does |
|---|---|
| “Hi”, “Thanks, that was helpful!”, “Bye”, or “What can you do?” | Replies locally without sending the message to Groq, recipe search or FastMCP. |
| “What can I cook in 25 minutes with what I have?” | Uses the ingredients you gave or asks for them, then uses FastMCP to show recipes that fit the time limit and what you still need. |
| “List all the recipes you have” or “List all recipes under 30 minutes” | Lists the saved recipes with their cooking times and applies any time limit. |
| “Suggest a vegetarian Pakistani recipe under 15 minutes.” | Filters the saved recipes by cuisine, dietary tag and cooking time. |
| “I have a milk allergy, but I want to cook something in under 25 minutes.” | Remembers the allergy in this chat, filters the saved catalog, and separates recipes that need a product-label check. Check product labels and cross-contact. |
| “Make Masoor Dal dairy-free for 10 people.” | Scales the recipe through FastMCP, applies the saved butter substitution, and keeps the adaptation when you change the serving count. |
| “Which recipe did we pick?” | Shows the selected recipe and the current batch size. |
| “Show me that again” or “Where did that come from?” | Repeats the last recipe answer or names the recipe or tool it came from. |
| “Scale it”, “Convert the flour”, or “The first one” | Asks for any missing recipe, serving count, ingredient, unit or choice. A short reply can continue the pending request. |
| “Actually, make 30” or “That’s the wrong recipe” | Scales the selected recipe to the new count or asks what to correct. |
| “Never mind” or “Start over” | Cancels the pending request or clears the selected recipe, pending request and saved reply. |
| “Convert the milk to kilograms” | Explains which units work for that amount and asks for a compatible unit. |
| An unrelated request such as “Who won the match?” | Points back to recipes and cooking tasks. |
| Recipe search or a tool cannot supply an answer | Explains the problem and keeps the selected batch available. |

A greeting or thank-you followed by a recipe request still runs the requested action. Try “Thanks, scale that to 40 buns.”

A recipe search that can’t confirm a dish prompts you to name a saved recipe before scaling.

## Git rules (keep it simple)

1. `git pull` before you start working.
2. Only change files in **your own folders**. For shared files (`requirements.txt`, `README.md`, `data/eval_cases.json`), tell the group first.
3. Commit small, push often: `git add .` → `git commit -m "what you did"` → `git pull` → `git push`.
4. Never commit `.venv/`, `chroma_db/`, `.env` or API keys (already in `.gitignore`). Put the Groq key in a `.env` file.

## Streamlit and evaluation

See [the Windows runbook and technical defense notes](docs/INTEGRATION.md) for the tested commands, graph lifecycle, metric definitions, failure analysis and outstanding review. The corpus contains 45 recipes and the frozen evaluation set contains 18 scenarios.

From the repository root, start the MCP server in one PowerShell terminal and Streamlit in another. Build the index first if `chroma_db/chroma.sqlite3` is missing.

```powershell
# Once per fresh checkout, after installing dependencies
.\.venv\Scripts\python -m build_index

# Terminal 1
.\.venv\Scripts\python -m mcp_server.server

# Terminal 2
$env:FLAVOR_OFFLINE = '0'
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open [Flavor Chef](http://127.0.0.1:8501). Pick a starter or enter a question. Use **New conversation** and the sidebar history to switch between independent chats in the current Streamlit session. Open the sidebar control to see history on mobile. **Developer mode** reveals per-turn evidence, tool calls, safety checks and model settings. The default language model is GPT-OSS 20B on Groq. Saved recipe operations remain available when the model cannot be configured.

To compare models, put `GROQ_API_KEY` in the ignored `.env` and select **Developer mode → Model provider → Custom**. Keep **Local rule mode** off. Set the **Router** and **Answerer** separately, using a name such as `groq:openai/gpt-oss-20b` or `ollama:qwen2.5:3b` if that Ollama tag is installed. Strict offline mode (`FLAVOR_OFFLINE=1`) limits the UI to Ollama and local rules.

On supported browsers, select the microphone next to the composer, speak, then select **Stop** to put the transcript into the editable draft. **Cancel** discards the capture. Review the draft and send it yourself. Your browser may send audio to its own recognition service. Flavor Chef receives the draft text and stores no audio. Dictation is disabled in strict offline mode. If your browser, microphone permission, or speech service is unavailable, use the same text composer. [Browser speech recognition](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition)

Run `python -m evaluation.resume_judge --verify-only` to verify the completed four-condition benchmark without paid model calls. Use `python -m evaluation.agent_cases` for a separate full-graph replay. The controlled benchmark must use a fresh output directory for new experiments.

Read [the measured Ragas results and paired deltas](results/controlled/FINDINGS.md) alongside [the corpus and evaluation file inventory](docs/DELIVERY.md).

The [release validation and setup](docs/RELEASE_VALIDATION.md) covers the 10 December changes, live Ollama and Groq comparisons, opt-in external recipe retrieval, and the [QA traceability register](docs/RELEASE_QA_REGISTER.csv). Run `python -m evaluation.preflight` to check the local index, MCP tools, provider configuration and optional extensions.

The [production QA closure](docs/QA_CLOSURE.md) links the original-prompt replay and final traceability register.

The [expanded engineering evidence](docs/EXPANDED_ENGINEERING.md) covers dynamic discovery, dietary variants, local-model profiles and the independent source review.

See [Tavily setup and live validation](docs/TAVILY_INTEGRATION.md) for trusted external recipe discovery, source validation and confirmed-recipe scaling.

## GenAI disclosure

Log every use of AI tools in `docs/genai_log.md`: which tool, the prompt, what it produced, and what we checked or changed.
