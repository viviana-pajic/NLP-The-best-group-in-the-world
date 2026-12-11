# Flavor Chef

Flavor Chef helps you decide what to cook, find a recipe, and adjust it to the people and ingredients you have. It includes 45 Argentinian, Bosnian, Italian, and Pakistani recipes with measured ingredients, cooking steps, and dietary tags.

Built for the NLP & LLM Challenge in Thomas More’s Deep Learning course, 2026–2027.

## Streamlit and evaluation

Use Python 3.13. Open PowerShell in the repository folder and build the local recipe index.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_index.py
```

The first build downloads the embedding model. Run `build_index.py` again after pulling recipe changes.

Start the tool server in one PowerShell window.

```powershell
.\.venv\Scripts\python.exe -m mcp_server.server
```

Open a second window in the same folder and start the chat.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open [Flavor Chef](http://127.0.0.1:8501). Turn on **Developer mode** to see which sources, tools, and models a reply used, along with token counts and timing.

The team wrote 18 evaluation cases. The controlled Ragas study compared fixed-size chunks with recipe sections, each with and without reranking. To verify the saved results without paid model calls, run `python -m evaluation.resume_judge --verify-only`. [Results](results/controlled/FINDINGS.md) · [Evaluation cases](docs/EVAL_CASES.md) · [Runbook](docs/INTEGRATION.md)

## Choose how it runs

- **Groq.** Add `GROQ_API_KEY` to a `.env` file in the repository root to use the default GPT-OSS 20B model.
- **Ollama.** With Ollama running, go to **Developer mode → Model provider → Custom**. The router is prefilled with `ollama:qwen2.5:3b` and the answerer with `ollama:qwen3.5:9b-q4_K_M`. Install those tags locally or change either field.
- **Online recipes.** Add `TAVILY_API_KEY` to `.env` and set `$env:FLAVOR_EXTERNAL_RECIPES = '1'` in the Streamlit terminal before launching. When a named dish is missing locally, Tavily searches for it. A verified recipe can be scaled and have its units converted in the same reply. [Tavily setup](docs/TAVILY_INTEGRATION.md)
- **Local rules.** Turn on **Local rule mode** to use saved recipes and tools without a language model. For strict offline setup, optional Neo4j or NeMo, and service checks, see the [release runbook](docs/RELEASE_VALIDATION.md).

Keep `.env` and API keys out of Git.

## Try it

- “What can I cook in 25 minutes with pasta, garlic, olive oil and chili flakes?”
- “What goes into chipá?” Follow with “Scale that to 40 buns” and “How much cassava starch is that in kg?”
- With online lookup enabled, try “Find an online recipe for classic scones with jam and clotted cream for nine guests. Convert milk to liters.”

Flavor Chef flags known allergens and unverified substitutions. Check ingredient labels and cross-contact before serving someone with an allergy.

## How it works

Streamlit is the chat interface. LangGraph decides what each request needs and remembers the selected recipe across turns. LlamaIndex and Chroma find relevant passages in the saved recipes. FastMCP gives the assistant tools for pantry matching, scaling, and conversions.

## Team

- **Viviana** built the recipe and ingredient data layer, retrieval and pantry matching, and led the recipe review.
- **Tomislav** built the LangGraph conversation flow, FastMCP tool integration, and per-turn telemetry.
- **Muneeb** built the Streamlit interface and Ragas evaluation and integrated optional online and local services.

Each teammate contributed 15 recipes and six evaluation cases. [Recipe format](docs/RECIPE_FORMAT.md) · [Submission handoff](docs/DELIVERY.md) · [GenAI disclosure](docs/genai_log.md)
