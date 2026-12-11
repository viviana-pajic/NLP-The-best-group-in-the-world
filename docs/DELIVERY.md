# Integration file inventory

Starting point: clean local and remote main at 8eb89c20ed74f28a842674aa9d81b6d93e19f570 on 9 December 2026. All paths are relative to the repository root. The environment, credentials, downloaded checkpoints and Chroma collections are local runtime state.

## Team submission handoff

The repository lists one team ZIP with the PDF report, runnable Python and slide deck, due Friday 11 December 2026 at 17:00 Brussels time. The material below is ready to fold into that team submission.

| ZIP material | Include |
|---|---|
| Runnable project | README, requirements, build and retrieval scripts, `agent/`, `app/`, `evaluation/`, `flavor_data/`, `mcp_server/` and `data/`. |
| Reproducibility and evidence | `docs/`, `tests/` and `results/`, including the controlled per-case JSON checkpoints, paired deltas, graph replays and provenance. |
| Team report PDF | Use the rubric matrix and failure analysis in [INTEGRATION.md](INTEGRATION.md). Copy the measured table, matched-pair denominators and figure from [FINDINGS.md](../results/controlled/FINDINGS.md). Include the desk review and release checks below. |
| Team slide deck | Show the corpus and chunk boundaries, one real graph-to-MCP exchange, then the four retrieval conditions and the latency/quality trade-off. Keep the spaghetti packet-time case available for the defense. |

Use the team’s final report and slide files when assembling the ZIP. Leave `.env`, `.venv`, `.git`, `chroma_db/`, caches, model weights and temporary files outside it. In the defense, use the stored evidence to explain the observed failures and demonstrate the chat against the actual MCP server. Kitchen trials and product-label checks remain open.

Include the optional `extensions/` package and `requirements-extensions.txt` if demonstrating NeMo or Neo4j. Include the v1 input ZIP within `results/controlled/`, the separate v2 replay and the v3 validation evidence. Report all 120 Ragas scores, including 12 identical-input reuses, and show one actual graph and one actual MCP scaling exchange. Keep the official report, runnable project and slide deck together in the final submission ZIP. [Internal handover PDF](Flavor_Chef_Contribution_and_Project_Status_2026-12-09.pdf) · [Final validation](FINAL_VALIDATION.md)

### Report update for 11 December 2026

Viviana compared the 15 Pakistani recipes against their published sources, recalculated their stored calorie estimates, reviewed the allergen and diet tags across all 45 recipes, and checked all 18 evaluation references. The calorie calculations matched the saved quantities. She confirmed 15 references and flagged three for a future revision. This was a desk review. Product labels and kitchen yields need separate checks. [Review ledger](recipe_review_ledger.csv) · [Reference follow-up](REFERENCE_REVIEW.md)

The team corrected Karahi’s milk warning for the ghee substitution, Grah’s soy warning for smoked tofu, and Aloo Palak’s frozen-spinach instructions. The pantry now understands plain “okra” as fresh okra and “bamija” as dried okra. Both vegan Lassi ingredients that were missing from the ingredient dictionary now have mappings, including the soy declaration for its cultured base. The 45 saved recipes retain their base quantities and calorie estimates.

The merged Streamlit interface has conversation history and a developer view for evidence and tool traces. Tavily supports optional external recipe discovery when configured. The release evidence records software-offline generation with Ollama and a local FastMCP call. A physically disconnected run remains unverified. Keep these release checks separate from the frozen Ragas study, which has 40 answers and 120 score values, including 12 identical-input reuses. [Release validation](RELEASE_VALIDATION.md) · [Tavily integration](TAVILY_INTEGRATION.md) · [Frozen Ragas findings](../results/controlled/FINDINGS.md)

After the data corrections, both Chroma indexes rebuilt successfully. The suite passed 96 tests with live retrieval, FastMCP and the registered external recipe source. Five optional Neo4j, NeMo and Tavily tests were skipped. A Streamlit walkthrough verified the okra match for Bhindi, the milk warning in a Karahi follow-up, and the 0.6 kg of cassava starch in a 40-bun chipá batch.

## Final assignment verification

| Requirement | Implementation | Execution evidence and status | Defense limitation |
|---|---|---|---|
| 30–50 recipes with ingredients, steps, times and dietary tags | `data/recipes/`, `flavor_data/semantics.py`, source ledger | 45 records validated, both indexes rebuilt and desk review logged | Product labels and kitchen yields remain unverified |
| Compare chunking and store vectors locally | `flavor_data/index.py`, LlamaIndex and Chroma | Fixed and section indexes and boundary analysis. Separate BGE/MiniLM results. | Named dishes saturate recipe rank and can hide missing passages |
| Groq open-weight model with token and latency telemetry | `agent/model_config.py`, `agent/streaming.py`, `agent/telemetry.py` | GPT-OSS 20B baseline, tested ALLaM and Qwen candidates, measured streaming content timing | Strict router responses have no stream timing. The browser's first paint was not measured. |
| Stateful routing and MCP | `agent/graph.py`, `mcp_server/server.py` | v2 full replay 18/18 route/recipe/tool/conversation checks. MCP tool discovery, scaling, conversion, pantry and compound substitution exercised. | Two v2 answers used saved evidence after provider rate limits |
| 15–20 queries and three Ragas metrics | `data/eval_cases.json`, `evaluation/benchmark.py`, `evaluation/resume_judge.py` | 18 ground-truth scenarios, 40 controlled answers and 120/120 scores | Ten paired retrieval questions per comparison |
| Local UI | `app/` | Streamlit AppTest coverage for chat, reset and custom providers. Developer mode shows evidence, tools and timing. | An Ollama daemon is needed for live local LLM mode |
| Reranking Extra Mile | Chroma candidate pool and MS MARCO MiniLM | Live candidate and ordering checks, measured paired Ragas deltas | Precision gains came with latency and faithfulness costs |
| GraphRAG Extra Mile | `flavor_data/neo4j_graph.py`, `evaluation/graph_evidence.py` | 45 recipe nodes and 72 documented substitution nodes, two live comparisons and gluten exclusion | Bounded ingredient-to-allergen traversal. Arbitrary transitive replacements are unsupported. |
| NeMo Extra Mile | `extensions/nemo/`, LangGraph input/output hooks | Actual NeMo runtime passed isolated and integrated checks. The integrated output check stops a synthetic unsafe answer before display. | Deterministic patterns cover selected safety behaviors |
| Zero-cloud Extra Mile | `agent/ollama_backend.py`, offline guard and model experiment | Recorded software-offline Ollama generation, local HTTP MCP and measured model runs | Results reflect the tested machine, models and prompts. Physical disconnection remains unverified. |
| Process and transparent GenAI use | `docs/genai_log.md`, original and final evidence | Baselines retained and changed files inventoried | Human peer feedback, report, slides and oral defense still belong to the team |

Preserve the v1 figure, model comparison figure, detailed v2 traces, independent embedding comparison and graph evidence. Reproduce the final score counts immediately before export. See [integration and defense notes](INTEGRATION.md).

## Modified files

- `.gitignore`
- `README.md`
- `agent/graph.py`
- `agent/telemetry.py`
- `compare_chunking.py`
- `data/eval_cases.json`
- `data/ingredient_allergens.json`
- `data/ingredients.json`
- `docs/genai_log.md`
- `flavor_data/index.py`
- `flavor_data/pantry.py`
- `mcp_server/server.py`
- `requirements.txt`
- `results/chunking_per_question.csv`
- `results/chunking_summary.csv`
- `results/rerank_per_question.csv`
- `results/rerank_summary.csv`

## New files

- `agent/guardrails.py`
- `agent/model_config.py`
- `agent/ollama_backend.py`
- `agent/streaming.py`
- `app/session.py`
- `app/streamlit_app.py`
- `data/recipe_knowledge.json`
- `data/recipes/aloo_anday.json`
- `data/recipes/aloo_gobi.json`
- `data/recipes/aloo_palak.json`
- `data/recipes/bhindi_masala.json`
- `data/recipes/chapati.json`
- `data/recipes/chicken_karahi.json`
- `data/recipes/doodh_chai.json`
- `data/recipes/kachumber.json`
- `data/recipes/masoor_dal.json`
- `data/recipes/matar_pulao.json`
- `data/recipes/mint_raita.json`
- `data/recipes/seekh_kebab.json`
- `data/recipes/sooji_halwa.json`
- `data/recipes/sweet_lassi.json`
- `data/recipes/tandoori_chicken.json`
- `data/substitution_rules.json`
- `docs/DELIVERY.md`
- `docs/INTEGRATION.md`
- `docs/pakistani_recipe_sources.json`
- `evaluation/agent_cases.py`
- `evaluation/benchmark.py`
- `evaluation/boundaries.py`
- `evaluation/corpus.py`
- `evaluation/embedding_experiment.py`
- `evaluation/figure.py`
- `evaluation/findings.py`
- `evaluation/graph_evidence.py`
- `evaluation/model_experiment.py`
- `evaluation/model_figure.py`
- `evaluation/reporting.py`
- `evaluation/resume_judge.py`
- `extensions/nemo/config.yml`
- `extensions/nemo/rails.co`
- `extensions/nemo_adapter.py`
- `flavor_data/connectivity.py`
- `flavor_data/neo4j_graph.py`
- `flavor_data/semantics.py`
- `requirements-extensions.txt`
- `results/agent/groq/cases.csv`
- `results/agent/groq/turns.json`
- `results/agent/local/cases.csv`
- `results/agent/local/turns.json`
- `results/boundary_fragments.json`
- `results/boundary_summary.csv`
- `results/controlled/FINDINGS.md`
- `results/controlled/cases/fixed-0-muneeb-01.json`
- `results/controlled/cases/fixed-0-muneeb-02.json`
- `results/controlled/cases/fixed-0-muneeb-03.json`
- `results/controlled/cases/fixed-0-muneeb-04.json`
- `results/controlled/cases/fixed-0-muneeb-05.json`
- `results/controlled/cases/fixed-0-vivi-01.json`
- `results/controlled/cases/fixed-0-vivi-02.json`
- `results/controlled/cases/fixed-0-vivi-03.json`
- `results/controlled/cases/fixed-0-vivi-04.json`
- `results/controlled/cases/fixed-0-vivi-05.json`
- `results/controlled/cases/fixed-1-muneeb-01.json`
- `results/controlled/cases/fixed-1-muneeb-02.json`
- `results/controlled/cases/fixed-1-muneeb-03.json`
- `results/controlled/cases/fixed-1-muneeb-04.json`
- `results/controlled/cases/fixed-1-muneeb-05.json`
- `results/controlled/cases/fixed-1-vivi-01.json`
- `results/controlled/cases/fixed-1-vivi-02.json`
- `results/controlled/cases/fixed-1-vivi-03.json`
- `results/controlled/cases/fixed-1-vivi-04.json`
- `results/controlled/cases/fixed-1-vivi-05.json`
- `results/controlled/cases/section-0-muneeb-01.json`
- `results/controlled/cases/section-0-muneeb-02.json`
- `results/controlled/cases/section-0-muneeb-03.json`
- `results/controlled/cases/section-0-muneeb-04.json`
- `results/controlled/cases/section-0-muneeb-05.json`
- `results/controlled/cases/section-0-vivi-01.json`
- `results/controlled/cases/section-0-vivi-02.json`
- `results/controlled/cases/section-0-vivi-03.json`
- `results/controlled/cases/section-0-vivi-04.json`
- `results/controlled/cases/section-0-vivi-05.json`
- `results/controlled/cases/section-1-muneeb-01.json`
- `results/controlled/cases/section-1-muneeb-02.json`
- `results/controlled/cases/section-1-muneeb-03.json`
- `results/controlled/cases/section-1-muneeb-04.json`
- `results/controlled/cases/section-1-muneeb-05.json`
- `results/controlled/cases/section-1-vivi-01.json`
- `results/controlled/cases/section-1-vivi-02.json`
- `results/controlled/cases/section-1-vivi-03.json`
- `results/controlled/cases/section-1-vivi-04.json`
- `results/controlled/cases/section-1-vivi-05.json`
- `results/controlled/comparison.png`
- `results/controlled/config.json`
- `results/controlled/inputs-v1.zip`
- `results/controlled/paired_deltas.csv`
- `results/controlled/per_question.csv`
- `results/controlled/summary.csv`
- `results/corpus.json`
- `results/diagnostic_replay/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/cases.csv`
- `results/diagnostic_replay/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/turns.json`
- `results/embedding_bge/evidence.json`
- `results/embedding_bge/summary.csv`
- `results/embedding_minilm/evidence.json`
- `results/embedding_minilm/summary.csv`
- `results/final_v2/graph_evidence.json`
- `results/final_v2/graph_integrity.json`
- `results/final_v2/groq/cases.csv`
- `results/final_v2/groq/turns.json`
- `results/model_generation_probe/cases.csv`
- `results/model_generation_probe/config.json`
- `results/model_generation_probe/summary.csv`
- `results/model_generation_probe/turns.json`
- `results/model_local_preflight/config.json`
- `results/model_local_preflight/local_unavailable.json`
- `results/model_specialization/cases.csv`
- `results/model_specialization/comparison.png`
- `results/model_specialization/config.json`
- `results/model_specialization/summary.csv`
- `results/model_specialization/turns.json`
- `results/post_fix/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/cases.csv`
- `results/post_fix/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/turns.json`
- `tests/test_extensions.py`
- `tests/test_judge_resume.py`
- `tests/test_model_roles.py`
- `tests/test_workflow.py`
