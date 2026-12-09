# Flavor Chef final contribution audit
9 December 2026 · Team review copy

## 1. Executive project summary

Flavor Chef meets the implementable core of the assignment in the demonstrated environment. It has a 45-recipe corpus in two local Chroma collections, a stateful LangGraph assistant combining vector retrieval, conversational replies and genuine HTTP MCP tools, a working Streamlit interface, and a complete Ragas comparison. **Advanced retrieval is the strongest distinction case.** It has a complete paired ablation with credible regressions and latency costs to defend. Neo4j demonstrates recipe-scoped multi-hop allergen evidence. NeMo runs actual input and output rails backed by narrow deterministic rules. Ollama has an adapter and experiment harness, with no measured local inference run.

The **18/18** latest full replay concerns defined routing, recipe, tool and conversational checks. Two generated-answer attempts hit HTTP 429 and the agent returned saved substitution evidence. The immediate team work is human recipe/reference review, a clean teammate checkout smoke test and rehearsal of the failure cases. There is no basis to assign a grade or guarantee distinction.

The first audit was read-only. The subsequent engineering pass rebuilt the production indexes, ran targeted live experiments and tested the revised graph. The original Ragas inputs and outputs remain frozen.

The subsequent engineering pass corrected the Grah prerequisite and risotto diet flag, strengthened graph ownership and the final reply gate, and completed an independent retrieval, model and safety replay. [Final validation](FINAL_VALIDATION.md)

## 2. Chronology of the 9 December contribution

| Pass | What the working tree and runs show |
|---|---|
| Baseline and constraints | Started at `8eb89c20ed74f28a842674aa9d81b6d93e19f570` with 30 recipes, 12 evaluation cases and the teammates' CLI/RAG/MCP work. Read the official PDF. Created an ignored Windows Python 3.13 environment since it was available, installed project dependencies and cached the small embedding and reranking weights. The measured laptop had Ryzen 9 5900HX, about 27.86 GiB usable RAM and RTX 3050 Laptop GPU with 4 GiB VRAM. Measured tensor inference used a CPU PyTorch build. |
| Pakistani corpus | Extracted Recipe JSON-LD from 15 Tea for Turmeric publisher cards by Izzah Cheema, used documented adaptations and independently worded directions, and retained source URLs and publisher yield/time metadata. Added quantities, schema units, dietary tags, ingredient aliases and allergen flags. Estimated energy from named USDA FoodData Central SR Legacy records, edible grams and kcal per 100 g, divided by servings and rounded to the nearest 10 kcal. The ledger records oil, dairy, chicken edible fraction and discarded solids assumptions. |
| Frozen questions and initial application | Added `muneeb-01`–`muneeb-06` with three lookups, two substitutions and a conversation recalling a ten-serving Chapati batch. Verified all twelve baseline cases were preserved. Built the Streamlit chat around the existing graph, with UUID thread IDs, one graph and event loop per chat, reset, starter prompts, inspector and service errors. Exposed actual selected passages and MCP names, arguments, results and errors. |
| Initial experiments | Rebuilt both Chroma collections and expanded chunking/reranking comparisons to ten retrieval questions. Added the controlled 2×2 Ragas CLI, exact evidence, paired aggregation, per-case checkpoints, failure accounting and figures. The v1 answerer produced all 40 answers. A first live submission-model replay passed 15/18 defined checks. Local rule replay passed 18/18 under its own criteria. |
| Targeted debugging | The Grah opening question was treated as pantry discovery, so the scale follow-up had no selected recipe. Aloo Palak was routed to scaling despite asking for the stored yield. Halwa took the correct route but answer generation failed. Mint Raita initially failed at routing. Isolated retries identified repeatable routing errors and separate transient failures. The fixes prioritize clear saved recipe lookups and numeric commands, use stored allergen evidence, and fall back to saved substitutions when the writer fails. Actual HTTP scaling and the four targeted cases passed afterward. Added unseen different-yield, aliases, session, evidence and explicit safety regressions. |
| Corpus v2 and semantics | Archived the exact 53 fingerprinted v1 files before revising production. Bhindi provenance now records two okra-frying batches, 180 g onion and 240 g tomato versus the publisher's 300 g and 200–225 g, with 75 g oil documented. Sweet Lassi starts with ready-made ice and uses liquid whipping cream. Whole lemon, lemon juice and lime juice are distinct, with compatibility for legacy liquid measurements and a one-way pantry rule for whole lemon. Normalized substitution targets and ghee, flour and dairy flags. Added documented 70:30 Chapati flour and 1:1 Lassi cream rules, compound targets, selected aliases and elapsed-time stages. Rebuilt v2 at 174 fixed and 180 section chunks. |
| Streaming, safety and graph integration | Added streaming Groq JSON with final Pydantic and citation validation, first-content timing, per-model usage and stages, plus an optional same-model strict fallback. Added lightweight safety checks and optional NeMo rails. Integrated a Neo4j evidence tool over HTTP MCP and verified recipe→replacement→allergen paths, re-ingestion and gluten exclusion. Integrated Ollama on a loopback endpoint and a provider comparison harness. Ollama preflight failed with `ConnectError`. |
| Model and embedding comparison | Added independent role specs, provider selection, offline configuration and an isolated embedding experiment. Compared GPT-OSS 20B with ALLaM 7B routing and tested an isolated Qwen 3.8 27B generation. Compared BGE-small with MiniLM using separate Chroma data. Kept GPT-OSS 20B and BGE section-vector as defaults based on available evidence. |
| Final evaluation and handoff | Preserved benchmark settings and old responses through quota stops at 101, 103, 105 and 107 saved scores. The previous explicit 429 was 8,000 TPM, 7,824 used, 889 requested and `Retry-After: 6`. The updated sequential transport uses a conservative rolling token budget, returned usage, a safety buffer, bounded retries and a daily-quota stop. It checkpointed the final 13 scores and verified the prior 107 and 40 answers. Regenerated the findings, case/aggregate/paired CSVs and PNG. The last full suite had 33 passing tests and the subsequent retry-only run passed 3 tests, two of which overlapped. There are now 34 test methods. No single 34-test full run was observed at that checkpoint. |
| Final hardening and validation | Revised Grah timing and risotto metadata, tightened graph ownership and reply validation, added live v3 probes and executed the expanded suite. Added the tested environment record, reviewer ledger and linked internal PDF. |

**Pakistani records** · Matar Pulao, Kachumber, Aloo Palak, Sooji ka Halwa, Masoor Dal, Sweet Lassi, Aloo Gobi, Beef Seekh Kebab, Mint Raita, Chicken Karahi, Bhindi Masala, Doodh Chai, Aloo Anday ki Bhujia, Baked Tandoori Chicken Curry and Chapati. Field validation, energy arithmetic and source comparison were automated/AI-assisted. Human recipe verification and actual cooking trials remain open. [Publisher and nutrition ledger](pakistani_recipe_sources.json) · [Recipe knowledge](../data/recipe_knowledge.json) · [Substitution rules](../data/substitution_rules.json)

## 3. Attribution and ownership

| Contributor | Facts attributable at the baseline | Contribution added or extended on 9 December |
|---|---|---|
| Viviana Pajic | Bosnian/Italian corpus (`6c9f93d`), data layer and format, pantry/chunking experiment (`459fe45`), cross-encoder and reranking experiment (`6e60a13`). Six Vivi evaluation cases were present. | Kept her retriever and reranker. The integration adds v2 ingredient-form handling, component timing, separate MiniLM comparison, boundary diagnostics and a complete Ragas ablation of her retrieval designs. |
| Tomislav Novosel | 15 Argentinian recipes (`8bdfd1a`), six cases (`8c2a2f7`), allergen map/flags (`5939e05`), scaling, conversions and HTTP FastMCP, LangGraph orchestration and Groq routing, grounding and usage telemetry (`90f7860`, `5447013`), pantry-to-agent integration at the baseline (`8eb89c2`). | Kept his graph, tools, structured contracts and deployment baseline. The integration changes routing and fallback behavior, adds model roles, streamed evidence validation, telemetry and substitution/GraphRAG tools. |
| Muneeb Shakoor, AI-assisted working session | README assigns Ragas and Streamlit to Muneeb. Those directories were absent from the baseline. | Added the 15 Pakistani records and six cases, Streamlit, evaluation/experiments, diagnostics, additional tests, and handoff documentation. Also integrated the new controls and optional extensions across teammate-owned components. The working tree is uncommitted. The conversation and disclosure log document the work with Codex, with no claim of unassisted authorship or Git commit provenance for individual lines. |
| Joint responsibility | Existing code and sources came from the teammates' commits and the repository's ownership notes. | Submission package, independent review, team feedback, demonstration and individual defense. Any line-level ownership beyond the commits and recorded changes is uncertain. |

[Ownership and rubric context](../README.md) · [GenAI disclosure](genai_log.md)

## 4. Current architecture and stack

```mermaid
flowchart LR
    UI[Streamlit] --> P[LangGraph planning and session state]
    P --> D[Deterministic routes and safety checks]
    P --> R[Configured model router]
    D --> V[LlamaIndex and Chroma]
    R --> V
    D --> M[FastMCP HTTP]
    R --> M
    V --> E[Optional cross-encoder]
    E --> G[Grounded writer]
    M --> N[Optional Neo4j]
    G --> C[Schema and citation checks]
    C --> O[Optional NeMo output rail]
    O --> UI
    M --> UI
```

- **State and UX.** `app/session.py` owns the async runner, compiled graph and unique thread. `agent/graph.py` tracks recipe, batch, pending clarification and conversation memory. The planner uses deterministic paths for explicit operations and local conversational intents, with model classification on remaining turns. Switching retrieval/model controls or resetting the chat starts a fresh session. The inspector exposes observable graph stages, route/action, retrieval and generation contexts, tool arguments and results, timing, tokens, errors and safety decisions.
- **RAG.** `flavor_data/index.py` embeds query and chunks with BGE-small-en-v1.5. Fixed chunking uses a sentence splitter around 128 tokens with 20 tokens overlap. Section chunking keeps overview, ingredients, steps and substitutions separate. Chroma stores locally searchable embedding vectors and metadata. Optional MS MARCO MiniLM cross-encoder scores the query and each of ten candidates jointly and returns the best four. The production graph chooses a recipe and normally filters generation passages to that recipe. Saved answers may bypass generation. The v1 controlled benchmark always uses the exact per-condition passages, independent of production filtering.
- **Inference.** `agent/model_config.py` controls router and writer independently. The default uses strict structured GPT-OSS 20B routing and streamed GPT-OSS 20B JSON for the answer. `agent/streaming.py` accumulates content, validates the completed model object and allows a same-model strict fallback. LangGraph validates cited IDs against the supplied passages. Ollama can provide either role without an implicit Groq fallback. Ragas uses a separately fixed provider/model and configuration.
- **Tools and safety.** `mcp_server/server.py` registers metric conversion, scaling, pantry suggestions, proportional substitution and graph evidence. HTTP tool results are recorded as returned structured content. The UI offers source links where publisher ledgers exist. Core allergen and safety logic uses deterministic flags, while NeMo adds optional input and output checks to accepted turns across all reply paths.
- **Reproduction.** Known working stack includes Python 3.13.7, FastMCP 4.2.7, Chroma 1.5.9, LlamaIndex core 0.14.26, Ragas 0.4.4, LangChain Groq 1.2.1, Sentence Transformers 6.3.0 and CPU PyTorch. The repository has core and optional requirements, PowerShell and Git Bash commands, and an exact versioned benchmark fingerprint. Dependency resolver results on another machine need verification. [Runbook](INTEGRATION.md) · [Benchmark configuration](../results/controlled/config.json)

## 5. Verified quantitative results

### Corpus, test and application results

| Observation | Result | Evidence |
|---|---|---|
| Recipes | 45 total. Pakistani 15, Argentinian 15, Bosnian 8 and Italian 7. 124 distinct recipe ingredients, 60 repeated. 5–860 recorded minutes, median 50, seven under 20 minutes. | [Corpus summary](../results/corpus.json) |
| Diet and allergens | Current tags include 24 vegetarian, 23 gluten-free, 19 dairy-free, 11 vegan and 7 high-protein. Tags overlap. Recipe declarations include milk 25, gluten 18, eggs 13, celery 4 and nuts 1. Counts are declared classifications. | [Recipe records](../data/recipes/) · [Ingredient flags](../data/ingredient_allergens.json) |
| Cases | 18 total. Six lookups, four substitutions, four conversion/scaling cases, two retrieval-to-tool follow-ups and two conversational. Ten expected retrieval questions enter the controlled Ragas benchmark. | [Frozen cases](../data/eval_cases.json) |
| Regression | 38/38 passed in the final suite with live Chroma, MCP, Neo4j and actual NeMo SDK tests. Ollama ran against simulated HTTP in the suite. | [Workflow tests](../tests/test_workflow.py) · [Extension tests](../tests/test_extensions.py) · [Retry tests](../tests/test_judge_resume.py) · [Run record](FINAL_VALIDATION.md) |
| Agent | Original Groq 15/18 defined final-route checks and five of six numerical tool cases. Local rule replay 18/18 on its own checks. Four-case diagnostic 2/4, targeted post-fix 4/4. Full v2 replay 18/18 defined checks, with six successful scale/conversion tool cases. `muneeb-04` and `muneeb-05` had writer 429s and used saved substitutions. | [Original Groq](../results/agent/groq/cases.csv) · [Rule replay](../results/agent/local/cases.csv) · [Targeted results](../results/post_fix/) · [Full v2 trace](../results/final_v2/groq/turns.json) |
| Streaming | Three successful v2 answer streams recorded first nonempty generated content at 797.8, 710.1 and 760.0 ms. Two failed streams have no content timing. The Qwen generation probe measured 561.7 ms. The timestamps measure application-side arrival of model content, including transport, and do not measure browser display. | [V2 traces](../results/final_v2/groq/turns.json) · [Qwen probe](../results/model_generation_probe/turns.json) |

### Controlled Ragas and retrieval analysis

The v1 experiment crosses fixed and section chunks with vector-only and reranked retrieval. Each configuration runs the ten frozen retrieval questions, giving 40 generated answers and three metrics per answer/evidence set. MCP operations and conversational replies are evaluated separately because passage relevance is a poor criterion for an exact metric conversion, a serving calculation or conversation memory.

Context Precision with reference rewards useful passages ranked early. Context Recall measures support for reference claims. Faithfulness checks generated claims against their supplied evidence. Judge `openai/gpt-oss-120b` uses Groq's OpenAI-compatible endpoint, Instructor JSON mode, Ragas 0.4.4 collections, temperature 0, top-p 1 and a 4,096-token ceiling. Generator v1 is `openai/gpt-oss-20b` at temperature 0 with low reasoning effort and strict structured output. Top-k is four. The 120 available cells include 12 identical-input score reuses. The archived input-content fingerprint is `0f245cb0e650fcbe1e22bb1c59afd67c02620703413c2ab38f4de5bbc507244e`. [Benchmark configuration](../results/controlled/config.json)

| Condition | Precision | Recall | Faithfulness | Mean retrieval | Context tokens |
|---|---:|---:|---:|---:|---:|
| Fixed | 0.858 | 0.867 | 1.000 | 20.5 ms | 392.6 |
| Fixed + rerank | 0.958 | 0.933 | 0.975 | 223.8 ms | 401.6 |
| Section | 0.906 | 1.000 | 1.000 | 21.6 ms | 326.9 |
| Section + rerank | 0.956 | 0.950 | 0.950 | 349.3 ms | 332.8 |

All summary cells use ten questions. Fixed reranking changed the metrics by **+0.100 / +0.067 / −0.025**, added **203.4 ms** and nine context tokens. Section reranking changed them by **+0.050 / −0.050 / −0.050**, added **327.7 ms** and 5.9 context tokens. Section-vector against fixed-vector improved precision by 0.047 and recall by 0.133 with equal faithfulness. Use section-vector as production default because it balances measured coverage, grounding, context size and latency. These are descriptive estimates from a small named-dish dataset with frozen v1 answers. [Final findings and figure](../results/controlled/FINDINGS.md) · [Per-question CSV](../results/controlled/per_question.csv) · [Paired deltas](../results/controlled/paired_deltas.csv) · [Raw checkpoints](../results/controlled/cases/)

| Diagnostic | What it shows |
|---|---|
| Sentence boundary | Fixed-128 preserved 450/457 ingredient lines, 221/241 steps and 67/72 substitutions. It split the decimal in Aloo Palak's 0.5 g cayenne line. Section and the newline-first feasibility run preserved all 770 tested lines. Newline-first retained 16,020 stored token occurrences vs 15,874 for fixed, with 160 vs 174 chunks. This measures exact line preservation, not generation quality. [Boundary evidence](../results/boundary_summary.csv) |
| Spaghetti `vivi-05` | Fixed-vector recall 0 and fixed-reranked recall 1 despite the absence of the packet-time qualifier in both contexts. The first fixed-reranked chunk supports the pasta replacement and contains the ordinary cooking directions. That might have prompted the judge to conflate partial replacement evidence with the full reference. Its internal reason is unavailable. The section substitution chunk contains the qualifier. [Fixed reranked checkpoint](../results/controlled/cases/fixed-1-vivi-05.json) · [Section checkpoint](../results/controlled/cases/section-0-vivi-05.json) |
| Grah `vivi-03` and `vivi-04` | The vegetarian reference includes the tofu adaptation. Fixed reranking retained the right recipe but did not supply the complete adaptation, with recall 0.333. The section-reranked canned-bean case scored recall 0.5 even though its first hit contains 720 g drained, skipped steps and 30 minutes. This adds a second evidence-versus-judge discrepancy for calibration. [Vegetarian checkpoint](../results/controlled/cases/fixed-1-vivi-03.json) · [Canned beans checkpoint](../results/controlled/cases/section-1-vivi-04.json) |
| Dal `muneeb-05` | Section-reranked faithfulness 0.5 even though the substitution passage explicitly provides the 14 g vegetable-oil option. The output's “omit ... and instead” phrasing can be inspected. There is no saved claim-by-claim judge rationale. [Dal checkpoint](../results/controlled/cases/section-1-muneeb-05.json) |
| Embeddings | Separate v2 Chroma runs on the same ten retrieval questions returned hit@1, Recall@4 and MRR of 1.000 for both BGE and MiniLM. Warm vector search averaged 26.66 vs 15.42 ms. Build times 13.15 vs 10.29 s. Unreranked context tokens 327.2 vs 334.2. Reranking added 315.5 vs 349.7 ms. RSS unavailable. BGE remains deployed because recipe rank is saturated and the full Ragas evidence uses BGE. [BGE](../results/embedding_bge/evidence.json) · [MiniLM](../results/embedding_minilm/evidence.json) |

### Model specialization

| Setup | Observed outcome | Interpretation |
|---|---|---|
| GPT-OSS 20B router and writer | 8/8 checks, two validated cited outputs, median final turn 387.2 ms, two router calls with median 537.4 ms, median first content 802.7 ms over two streams | Reproducible default with successful routing on these two model-routed cases |
| ALLaM 7B router and GPT-OSS 20B writer | 6/8 matches, one validated output, median final turn 191.6 ms. Two router calls had median 287.2 ms and both failed application-level output parsing. | Lower latency partly reflects failed or skipped downstream work. Faster classification did not improve end-to-end reliability. |
| ALLaM 7B router and Qwen 3.8 27B writer | 0/2 attempted of eight planned. One parse failure and one Groq 429. No writer result from this run. | This arm is incomplete. |
| Qwen 3.8 27B writer probe | 1/1 cited Mint Raita answer with the requested 1 g alternative. First content 561.7 ms, cold whole turn 3,796.2 ms. | Evidence of one working generation. No basis to rank aggregate quality or latency. |

Six of the eight matched baseline cases bypassed the router. A worthwhile further comparison needs unseen model-routed cases, comparable structured decoding and repeated warm/cold timing. Keep the current single-model default until that evidence exists. [Model data and figure](../results/model_specialization/) · [Qwen probe](../results/model_generation_probe/)

## 6. Official assignment compliance matrix

The complete local PDF was readable and reopened. Quoted phrases are from the assignment. Its example stack and tools permit alternatives. The README supplies the Friday 11 December 17:00 Brussels handoff and ZIP details, which are separate from the PDF's assessment criteria.

| Official requirement or subrequirement | Implementation and source | Observed evidence | Status | Weakness or preparation |
|---|---|---|---|---|
| Curate or scrape “30–50 diverse recipes” | `data/recipes/`, publisher ledgers | 45 records over four cuisines | Fully implemented and verified | Complete independent review |
| Include “ingredients, instructions, cooking time, and dietary tags” | `flavor_data/recipes.py`, `evaluation/corpus.py` | Validated schema and corpus summary | Fully implemented and verified | Verify time conventions, product-dependent tags and adaptations |
| Ingest and experiment with chunking strategies in LlamaIndex | `flavor_data/index.py`, `compare_chunking.py`, `evaluation/boundaries.py` | Fixed/section comparisons, line-level boundary test, Ragas ablation | Fully implemented and verified | Bring one concrete split ingredient and its consequence to the defense |
| Store embeddings in a local vector store | `flavor_data/index.py`, `build_index.py` | Two production Chroma collections rebuilt and real retrieval tested | Fully implemented and verified | Rebuild on clean teammate checkout |
| Use Groq's free API tier with an open-weights model | `agent/routing.py`, `agent/model_config.py`, `agent/streaming.py` | Live GPT-OSS 20B and additional model trials | Fully implemented and verified | Preserve quota evidence and fallback demo |
| Instrument `prompt_tokens`, `completion_tokens` | `agent/telemetry.py`, Streamlit inspector | Live token traces with per-role totals and missing usage handling | Fully implemented and verified | Explain invocation count versus billable SDK retry count |
| Instrument latency/TTFT | `agent/streaming.py`, `flavor_data/index.py`, `agent/telemetry.py` | Measured wall-clock turn, components and real first content on streams | Implemented with partial verification | Strict router TTFT and browser-visible first content are unavailable |
| Build a stateful LangGraph harness | `agent/graph.py`, `app/session.py` | Fresh threads, multi-turn scaling, active servings, clarification/reset tests | Fully implemented and verified | Defend checkpoints and state transitions unaided |
| Integrate at least one MCP connection | `agent/graph.py`, `mcp_server/server.py` | FastMCP HTTP tool discovery, schema rejects, tool arguments and responses | Fully implemented and verified | Show observed server request and structured response |
| MCP example of deterministic conversions and serving scaling | `mcp_server/conversions.py`, `mcp_server/scaling.py` | Two metric conversion and four scaling cases in v2 replay | Fully implemented and verified | Explain metric pairs and why ambiguous density conversions are outside the contract |
| MCP pantry-resource example | `suggest_pantry_recipes`, `flavor_data/pantry.py` | Genuine pantry tool and result validation | Fully implemented and verified | This optional example is implemented as a tool and inventory arguments |
| Route between retrieval, MCP and conversation | `agent/graph.py`, `agent/routing.py` | All three paths exercised, initial 15/18 and final v2 18/18 defined checks | Fully implemented and verified | Test unfamiliar paraphrases before claiming high routing accuracy |
| Create 15–20 ground-truth queries with lookups, substitutions and conversions | `data/eval_cases.json` | 18 total with required categories | Fully implemented and verified | Read and independently approve each reference |
| Benchmark Context Precision, Context Recall and Faithfulness with Ragas | `evaluation/benchmark.py`, `evaluation/resume_judge.py` | 120/120 available cells, archived inputs and paired tables | Fully implemented and verified | Inspect judge anomalies and document sample size |
| Local interface showing user conversation and retrieved chunks | `app/streamlit_app.py`, `app/session.py` | Health endpoint and AppTest conversation/reset evidence | Fully implemented and verified | Rehearse on submission hardware and show source evidence |
| Display active MCP calls and live token/latency telemetry | Streamlit progress/status and per-turn inspector | MCP stages and completed argument/result traces, measured tokens and times | Fully implemented and verified | Show a real tool invocation and any slow retrieval. Arguments/results are shown when returned. |
| Zero-Cloud replaces Groq with a local model and profiles VRAM, local tokens/sec and quantization | `agent/ollama_backend.py`, `evaluation/model_experiment.py` | Adapter tests with simulated HTTP and a live local preflight failure | Partially implemented | A real offline run and hardware profile are missing |
| Advanced retrieval adds cross-encoder after vector retrieval and measures Ragas delta | `flavor_data/index.py`, v1 comparison | Real candidate membership and ordering verified, complete paired Ragas evidence | Fully implemented and verified | Describe trade-off, including regressions |
| GraphRAG ingests ingredient relationships for complex multi-hop dietary substitutions | `flavor_data/neo4j_graph.py`, `evaluation/graph_evidence.py` | Live Neo4j and MCP, split replacement and allergen evidence | Implemented with partial verification | Current bounded path computes mapped replacement hazards. Full dietary compliance and chaining are outside the query. |
| Safety Rails uses NeMo for strict culinary safeguards | `extensions/nemo_adapter.py`, `extensions/nemo/`, `agent/guardrails.py` | Actual rails runtime and in-graph rejection tests with deterministic actions | Implemented with partial verification | Narrow detection rules and limited end-to-end adversarial coverage |
| “GenAI Disclosure → check GenAI policy on how to use GenAI tools” | `docs/genai_log.md` | Team disclosure entries and audit evidence exist | Requires human verification | Compare against the institution's separate GenAI policy and confirm author review |

## 7. Formative checkpoints and oral-defense readiness

| Criterion | What the teacher expects and current evidence | Examiner concern and what distinguishes this work | Individual defense responsibility |
|---|---|---|---|
| Data Curation & Chunking Strategy · 25% | Formative quality, chunking trade-offs and vector store. Oral explanation of granularity, boundaries and fragmentation. Evidence includes diverse sourced records, provenance, both chunkers and the Aloo Palak decimal break. | The label and recipe-sourcing assumptions need human verification. Use the same query across chunkers and show where the exact qualifier lands. Boundary measures and the held-out improvement proposal go beyond a recipe list. | Viviana should explain embedding similarity, metadata and original retrieval experiments. Muneeb should defend his adaptations, normalization and frozen v1 versus v2. Tomislav should explain how selection and filtering change downstream evidence. |
| Agent Orchestration & MCP Integration · 35% | Formative sound state machine, reliable routing and at least one real MCP connection. Oral explanation of state, graph flow, protocol and tool schema. Use the Grah regression and actual HTTP turn. | An examiner can ask how the result differs from a function call, what happens when the wrong recipe is selected, and whether an 18/18 replay proves writer success. Transparent states and numeric tool evidence distinguish the integration. | Tomislav should trace planning, checkpoints, clarification, MCP discovery and errors. Muneeb should trace the new routing, deterministic fallbacks and role selection. Viviana should explain how vector and pantry outputs become tool evidence. |
| Evaluation & Diagnostic Iteration · 20% | Formative rigorous Ragas on all three metrics, active errors and targeted hypotheses. Oral live diagnosis of under-retrieval, embeddings or model reasoning. Evidence is the paired ablation and per-case traces. | Ten named dishes, single same-family judge and reuse limit generalization. Defend the spaghetti and canned beans anomalies, diagnose boundaries separately from judge behavior, and avoid abstract “accuracy” claims. | Muneeb should explain metric inputs, pairing, replay, preservation and pacing. Viviana should relate metrics to ranking/boundaries. Tomislav should explain why a valid tool replay and a grounded generation check differ. |
| Telemetry, Local Pipeline & UI · 10% | Formative local Streamlit with tokens, latency, MCP calls and source chunks. Oral data lifecycle and latency/token economics. | The display arrives after validation. Tool timing includes the HTTP exchange. Optional services and first-run downloads can disrupt a demo. Show where model calls are bypassed and why context and provider token counts differ. | Muneeb should demonstrate inspector, per-call usage and first-content timing. Tomislav should show service startup and stack lifecycle. Viviana should explain token footprint for alternative chunking. |
| Process & GenAI Transparency · 10% | Formative checkpoint feedback and documented critical AI use. Oral individual code accountability without AI assistance. | History shows iterative debugging and a disclosure log. Teacher checkpoint feedback and individual mastery require human evidence. Show actual peer comments and an independently described failure/repair cycle. | Each teammate should read and explain their own files, one shared interface and one limitation. Muneeb should review the AI-assisted recipe and evaluation changes before claiming ownership. |

The PDF states a fully functional MVP with clean analysis reaches up to 85%, and an Extra Mile must be successfully defended for grades above that. This is a grading rule, not a grade estimate.

## 8. Extra Mile critical assessment

**Advanced retrieval · strongest completed extension.** Viviana's cross-encoder runs after Chroma vector retrieval. The candidate prefix and membership were tested with actual indexes. Ten bi-encoder candidates are searched when rerank is enabled. Query-passage joint scoring changes which four reach the writer. Reranking cannot recover absent candidate evidence. The full ablation shows an increase in precision for both chunking schemes, with measurable recall/faithfulness regressions for sections and substantial latency overhead. Keep vector-only sections by default and demo reranking as an experimental control.

**Neo4j · real relational evidence with a bounded scope.** Five graph node types represent recipes, ingredients, declared diet tags, substitution rules and allergen categories. Re-ingestion preserved 45 recipe, 161 ingredient, 72 substitution, five diet and six allergen nodes. Unique constraints and parameterized reads provide stable scoped access. A single substitution record may reference both blend parts, with measured ratio attributes where documented. The query goes through recipe → rule → replacement part → allergen and checks requested exclusion against mapped ingredients. It does not recursively chain substitutions. Declared recipe diets are ingested, while the lookup does not recompute the diet or inspect all remaining ingredients. The **Chapati without gluten** command can reject both flour components with explicit path evidence and complementary weights. A text retriever can return the recipe's substitution note, but the constraint check requires combining both named parts with mapped gluten labels. That is the convincing current demonstration. The numerical 196 g / 84 g plan comes from the proportional MCP tool and the graph separately supplies ratio and allergen evidence. The two vector comparisons recovered replacement text too. Timings were 2,027.26/1,044.9 ms for the first vector/graph-over-MCP comparison and 24.75/25.7 ms for the second. Setup and cold loads differ. These samples do not establish superiority. [Neo4j implementation](../flavor_data/neo4j_graph.py) · [Graph comparison](../results/final_v2/graph_evidence.json) · [Re-ingestion](../results/final_v2/graph_integrity.json)

**NeMo · actual framework integration with narrow rules.** The Streamlit opt-in creates `NeMoCheck`; the graph calls its input rail and the output rail before returning a validated model answer. Tests use actual NeMo with a fake chat model and a synthetic unsafe answer, and observe an in-graph block before display. The actions are deterministic regex checks, including explicit instruction-override, unsafe-poultry and phrase-based safety guarantees, with a narrow out-of-domain detector. Core ingredient/allergen flags, label uncertainty and constrained graph output remain independent. Deterministic outputs and saved fallbacks do not pass through the NeMo output rail. There is no general toxicity reasoner, strong jailbreak guarantee, ingredient-level verifier for free-form LLM answers, measured adversarial pass rate or local NeMo app mode. Exceptions are handled with a refusal/unavailable reply. [Adapter](../extensions/nemo_adapter.py) · [Colang flows](../extensions/nemo/rails.co) · [In-graph guardrail tests](../tests/test_extensions.py)

**Ollama · adapter and harness complete, Zero-Cloud outcome unverified.** Two local roles can point at the same or separate schema-capable models. Streamed chunks are validated and loopback safeguards restrict inference, MCP and Neo4j; cache/offline flags are required too. SDK/protocol tests simulated HTTP. Real preflight failed to connect. Evidence still needed is actual model and quantization, an end-to-end local run after downloads with network isolation, completion quality, cold and warm timings, VRAM and RAM sampling, GPU offload and comparable baseline results. [Local adapter](../agent/ollama_backend.py) · [Benchmark](../evaluation/model_experiment.py) · [Real preflight](../results/model_local_preflight/local_unavailable.json)

## 9. Engineering and academic red-team review

| Type | Finding and actual consequence | Source |
|---|---|---|
| Confirmed defect | The stored Bosnian Grah time is 110 minutes while the method starts with an overnight soak. A user reading “total time” or using a pantry time filter can be misled. The recorded field should say active/cook time or include the soak, with versioned changes. | [Grah recipe](../data/recipes/bosnian_grah.json) |
| Confirmed inconsistency | Risotto is tagged vegetarian while its own substitution note says traditional Parmigiano Reggiano uses animal rennet. Stock celery is declared in the recipe and case but product-dependent in the ingredient flag. The recipe should distinguish the actual product assumption and label status. | [Risotto](../data/recipes/risotto_ai_funghi.json) · [Flags](../data/ingredient_allergens.json) |
| Confirmed limitation | Neo4j repeat ingestion is idempotent on unchanged inputs. It uses `MERGE` with recipe version and positional substitution keys. Removed rules, changed replacement parts or removed allergen edges can survive same-version ingestion because the ingestion does not reconcile deleted edges. A future graph refresh can therefore retain obsolete evidence. | [Cypher ingestion](../flavor_data/neo4j_graph.py#L15) |
| Confirmed documentation discrepancy | The audit found stale provisional labeling and a current-looking 103/120 checkpoint. The delivery text now cites the complete 120/120 result, and integration explicitly dates the partial result as historical. | [Delivery](DELIVERY.md#L18) · [Integration checkpoints](INTEGRATION.md#L177) · [Current findings](../results/controlled/FINDINGS.md) |
| Confirmed trace limitation | The graph checks that citation IDs refer to supplied chunks. It does not check whether a cited passage entails every answer claim. Some fallback paths return saved substitution text with a label warning, outside NeMo's model-output rail. User-facing reliability therefore depends on conservative wording, labels and correct source data. | [Generation and fallbacks](../agent/graph.py#L560) · [NeMo adapter](../extensions/nemo_adapter.py) |
| Confirmed scope limit | The graph query tests allergens on replacement ingredients only, with narrow explicit exclusions in the planner. It does not reclassify the complete modified recipe, check all remaining ingredients under a constraint, handle arbitrary exclusion phrasing or infer cross-contact. Treat returned options as evidence for review. | [Graph query](../flavor_data/neo4j_graph.py#L42) · [Graph routing/output](../agent/graph.py#L641) |
| Methodology | Most retrieval questions name the target dish. Recipe-level hit@1 saturates and does not establish claim coverage. Reusing the same ten questions across conditions is appropriate for matching but cannot establish performance on another distribution. Design/tuning changes looked at these cases, which weakens their status as a held-out test. No evidence shows that reference answers were injected into the generation prompt. | [Questions](../data/eval_cases.json) · [Controlled benchmark](../evaluation/benchmark.py#L60) |
| Methodology | A single same-family judge makes support judgments, sometimes inconsistent with literal evidence. The final CSV preserves 12 identical-input reuses and supplies a paired descriptive result. The sample is too small to claim population-level improvements or infer statistical significance from raw deltas. | [Final results](../results/controlled/FINDINGS.md) |
| Methodology | The v2 full replay verifies behavior under specified assertions. Retrieval checks verify route and selected recipe, with separate model experiment fragment checks for some cases. They do not prove complete, correct answers across all 18 cases. The benchmark has no pantry case in its original 18. An unseen pantry question exists in the later model experiment. | [Agent checks](../evaluation/agent_cases.py#L19) · [Unseen cases](../evaluation/model_experiment.py) |
| Methodology | Timing mixes local work, transport, model service and host load. The graph comparison used two different entry points and cold/warm conditions. The model specialization trial changed decoder constraints for ALLaM and ran only two model-classified questions in each completed arm. A shorter failed turn can lower the median. | [Graph comparison code](../evaluation/graph_evidence.py) · [Model results](../results/model_specialization/summary.csv) |
| Unverified assumption | Recipe sources and calorie arithmetic are traceable, while weights, equipment, spice heat, yield, soaked/rest times, oil and marinade left behind, chicken edible fraction, commercial blends and strict rennet suitability need review. Ghee is mapped to milk, and flags are not a product-specific allergy assessment. | [Provenance](pakistani_recipe_sources.json) · [Corpus validator scope](../evaluation/corpus.py#L39) |
| Unverified assumption | State/reset coverage is strong for tested threads. Fresh-browser startup on teammates' hardware, real local models, supported browsers and current provider dependencies have not been independently demonstrated. Requirements use ranges and transitive dependencies. The judge fingerprint constrains important library versions, while it is not a full app environment lock. | [Session tests](../tests/test_workflow.py) · [Requirements](../requirements.txt) |
| Optional improvement | The ignore list covers the root `.env` and runtime dirs seen in this audit. Other names such as `.env.local` need explicit review before broad staging. Artifacts record prompts, outputs, IDs and tool data by design. Only use the provided public culinary fixtures for shareable benchmark traces and review future exports for real conversations. | [Ignore rules](../.gitignore) · [Trace export](../evaluation/agent_cases.py) |

Severity in practice is highest for incorrect dietary labels and an unreliable demo. Model prompt attacks against the assistant and false negatives for colloquial safety requests were not exhaustively assessed. This audit avoids any claim of safety certification.

## 10. Pre-hardening priorities and remaining team work

The table records the previous audit’s priorities. The repairs and completed experiments are tracked in [final validation](FINAL_VALIDATION.md).

| Priority and weakness | Proposed work, rubric benefit and expected outcome | Effort, dependencies and risk | Timing and owner |
|---|---|---|---|
| P0 · Human review and inconsistent times/tags | Review 15 Pakistani adaptations plus Grah, risotto, spice blends, ghee and product assumptions. Record an explicit verification ledger. Fix factual issues in a versioned production corpus. Supports the 25% data and 10% process criteria and prevents an obvious demo contradiction. | 2–3 hours for review, more if cooking. Needs publishers and independent reviewer, with label checks where possible. Any substantive edit changes index inputs. | Recommended before final submission and before marking records verified. Viviana + recipe owners. A reviewed work-in-progress branch can be pushed earlier. |
| P0 · Teammate setup and submission | Reproduce app, both stores and MCP from clean checkout, then verify GenAI requirements and assemble/report/slide/ZIP. Supports 10% UI, 10% process and oral reliability. | 45–90 minutes with warm caches plus report work. Needs interpreter, model weights, authorized Groq key and teammate machine. | Before final submission. All, with Tomislav running MCP and Muneeb owning evidence. |
| P0 · Conflicting result language and defense | Make the final 120/120 artifact canonical across handoff and slides, date interim checkpoints, walk through two successful flows and two judge/pipeline failures. Demonstrates the 20% evaluation and technical ownership. | 30–60 minutes plus rehearsal. Avoid any edit to v1 evidence when fixing docs. | Fix or explicitly resolve on the team branch before shared final review. Muneeb with teammate checks. |
| P1 · Retrieval robustness and judgment calibration | Freeze 6–10 unseen paraphrases, ambiguous requests and typo cases. Independently tag answer-bearing spans. Show recall of each fact, exact recipe rank, and agreement for two known judge discrepancies. Supports 25% retrieval and 20% evaluation and distinguishes recipe hit from evidence coverage. | 1–3 hours for annotation and offline retrieval. Additional judge calls optional. Small sample still limits inference. | After a baseline push and before defense if reviewers are available. Viviana/Muneeb. |
| P1 · Stronger graph demonstration | Build a two-ingredient replacement review that joins each documented part to allergen labels and inspects untouched ingredients and product uncertainty for the whole candidate recipe. Compare vector retrieval plus a fixed answer prompt and graph evidence using equal claims and a few independent cases. Reject undocumented transitivity. Refresh graph by corpus version. Supports orchestration and extra credit. | 2–4 hours, needs verified labels and real Neo4j. Slippery interpretation of “safe” is the key risk. | Optional before submission, avoid delaying the core push. Tomislav with Viviana's labels and Muneeb's rubric. |
| P1 · Real local profile and safer demonstration | Run the existing local benchmark with one model, repeated cold and warm runs, and a matched Groq baseline. In a separate short exercise, annotate benign and paraphrased unsafe requests and log rail decisions without extending unsupported claims. Supports Zero-Cloud, safety and 10% telemetry. | 1–3 hours after Ollama setup, with suitable disk/VRAM and an approved model download. Adversarial tests take additional review. | Tomislav can run after initial push on his own hardware. Real inference evidence is required before claiming that extension. |
| P2 · Broader model and dashboard experiments | Expand role tests to model-routed questions using comparable structured-output modes and balanced ordering. Add per-stage charts or a newline-first Ragas arm only after user review. Could clarify where specialization or preserving boundaries adds value. | Half a day or more, quota and additional annotation. High risk of taking time from defense for limited incremental grade value. | Defer until P0/P1. Muneeb and Viviana. |

## 11. Viviana's manual verification handover

1. Use [the publisher ledger](pakistani_recipe_sources.json) to open the source for every Pakistani recipe. Work through the fifteen IDs in [the recipe folder](../data/recipes/). Check the base-versus-adapted ingredient name, quantity, unit, yield, serving assumption, time including rest/marinade where relevant, and preparation steps. Pay particular attention to two Bhindi batches, ready-made ice in Lassi, Chapati resting and the tandoori marinade.
2. Check [canonical ingredients and aliases](../data/ingredients.json), [ingredient flags](../data/ingredient_allergens.json) and [allergen interpretation](../flavor_data/allergens.py). Review fresh versus dried okra, juice versus whole fruit, whipping cream and half-and-half, ghee as milk-derived, wheat in semolina and both Chapati flours, spice blends and cross-contact language. Inspect product labels if available and record uncertainty otherwise.
3. Reconcile [substitution rules](../data/substitution_rules.json) with the recipe and publisher note. Check same-unit ratios, preparation changes and remaining allergens. For Chapati, 280 g × 0.70 = 196 g and × 0.30 = 84 g. The replacement still contains gluten. Check the Grah prerequisite and risotto?s actual stock and rennet. Record product-label evidence.
4. Review the energy estimates in the same ledger. Confirm the basis for ground beef fat, 70% edible chicken, counted oil, uncertain marinade retention and rounding at the serving level. Record assumption changes with units and source IDs. Taste or lab claims require their own evidence.
5. Check every assigned reference in [the evaluation cases](../data/eval_cases.json) against the frozen evidence and current recipe. Independently review spaghetti packet guidance, the Grah tofu side claim and the Halwa allergen wording. Also review the v3 robustness annotations and the relational graph expectations. Record each result in the [review ledger](recipe_review_ledger.csv). Mark whether a potential issue belongs to v1 reference quality, current production data or both.
6. Start the app using [the runbook](INTEGRATION.md). Walk through “What do I need for Bosnian grah?”, then “Scale it to 8 servings.” Try the Aloo Palak ingredient quantities, Halwa allergens, Raita substitution, Kachumber pantry and “Substitution plan for atta flour in Chapati.” Inspect whether route, source, answer and selected passages agree. Reset and verify a fresh thread. Record any misleading display or recipe answer.

Copy this table into your review notes. Use “verified against source,” “discrepancy,” “needs product label,” or “unverified” as appropriate. Actual cooking should be separately marked.

| Recipe or test ID | Source URL or file | Check performed | Outcome | Discrepancy and evidence | Proposed correction | Reviewer and date |
|---|---|---|---|---|---|---|
| e.g. `bhindi_masala` | Publisher card and recipe file | Quantities, two frying batches and adapted oil | Pending | — | — | — |

Post findings in the team review and agree on corrections first. Edit the production corpus and source ledger as a new version, then run the production validator and rebuild both indexes. For graph changes use a clean, explicitly identified test database or versioned reload. Keep the archived v1 inputs, existing checkpoints, references and metrics intact. New v2+ experiments go in a separate results directory with a distinct fingerprint. Never silently substitute corrected references into the old run.

## 12. Tomislav's local inference handover

**Record before choosing a model.** OS, Python, CPU and logical cores, system RAM, exact GPU, VRAM and driver, current free VRAM, available disk, Ollama version, selected model tag and digest/quantization, context and token caps. Use one locally installed model for both roles first. On a 4 GB RTX 3050 try `qwen3.5:2b` with a 2K–4K context and expect possible offload. `qwen2.5:0.5b` is a connection smoke test. Try Qwen 3.5 4B, 9B or local GPT-OSS 20B after his actual VRAM and RAM are known. Compare comparable quality/configurations, with model size, quantization and execution hardware recorded.

**PowerShell from a separate checkout with cached BGE weights.** Start Ollama with cloud access disabled after retrieving one suitable model. If the Windows tray app already owns port 11434, quit it before starting a separate daemon with these settings. Keep the MCP server and app in distinct terminals.

```powershell
winget install -e --id Ollama.Ollama
ollama pull qwen3.5:2b
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

```powershell
# MCP terminal, after building indexes and caching the models
$env:FLAVOR_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python -m mcp_server.server
```

```powershell
# App/benchmark terminal
$env:FLAVOR_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:FLAVOR_OLLAMA_ROUTER = 'qwen3.5:2b'
$env:FLAVOR_OLLAMA_ANSWERER = 'qwen3.5:2b'
$env:FLAVOR_OLLAMA_CONTEXT = '4096'
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
# Run the experiment in a separate terminal with the same settings.
.\.venv\Scripts\python -m evaluation.model_experiment --preset local --router ollama:qwen3.5:2b --answerer ollama:qwen3.5:2b --full --repeats 2 --output results/local_laptop
```

1. Verify end-to-end execution with no Groq credential available in the test checkout and external networking disconnected after dependencies/model weights are installed. Retain loopback app, Ollama and MCP endpoints. Use a generation prompt such as the Mint Raita question and inspect at least one actual Ollama model call with a completed response. A greeting or deterministic scale result alone proves no local generation. Save the verification procedure, actual final response, model call and connection observations. Keep the separate cloud control outside offline mode.
2. Capture `ollama list`, `ollama show qwen3.5:2b` and `ollama ps`. For NVIDIA, sample `nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -lms 200` during the run, retaining the series and recording peak sampled rather than theoretical VRAM. Track system and process RAM too. Install optional `psutil` in the benchmark interpreter if RAM is otherwise missing. The benchmark captures Ollama `/api/ps` snapshots and the server's load, token and generation-rate observations.
3. For cold runs stop the model with `ollama stop qwen3.5:2b` between deliberately cold samples. Report which model(s) were resident. For warm runs keep the model loaded, use fresh conversation threads and repeat. Distinguish model load duration, model first content/latency, total turn latency, validation failures, model answer quality and saved fallbacks.
4. In a separate authorized cloud terminal with `FLAVOR_OFFLINE` unset, run `.\.venv\Scripts\python -m evaluation.model_experiment --preset baseline --full --repeats 2 --output results/cloud_laptop`. Use the same corpus and case settings. Compare valid denominators, exact facts, tool checks and latencies. Record timeout and provider limits. Keep local/cloud outputs separate from original Ragas.
5. If connection is refused, check `ollama list` and `http://127.0.0.1:11434/api/tags` locally. If context is truncated or VRAM is tight, lower context/max output, unload extra models and record whether Ollama offloaded. If MCP is unavailable, start it first or set a loopback `FLAVOR_MCP_URL`. If indexes are absent while offline, rebuild once with required weights present. Put all results, settings and hardware readings in the teammate run folder. The existing CLI, UI and installer invocation cover the work without shared core changes.

[Detailed local setup and role variables](INTEGRATION.md) · [Benchmark CLI](../evaluation/model_experiment.py)

## 13. Report, presentation and defense tasks

- **Report PDF.** Explain dataset provenance and adaptations, document frozen v1 versus production v2 and use final paired metrics with denominators. Show the spaghetti qualifier, negative section reranking delta, line fragmentation and the reason for the production default. Distinguish the provenance of an LLM score from a human-reviewed reference, and distinguish route success from writer success. Include the disclosure and verified extension scope.
- **Presentation.** Show architecture and one slide each for embedding/reranking, artifact-backed failure diagnosis, and a real MCP/GraphRAG trace. Make a short contingency demo with saved outputs for network/credential failure and a deterministic tool call. Use final diagrams/plots or their exports. Save slides alongside the report and runnable project.
- **Defense.** Each person should navigate from a user prompt to source code, the measured output and a limitation. Prepare a live cold-start checklist for MCP, Chroma, Groq and optional services. Rehearse distinguishing strict model output, valid citations, model first content and final UI display.
- **Submission.** The README calls for a team ZIP containing report PDF, slide deck and runnable code, due Friday 11 December 2026 at 17:00 Brussels time. The internal handover PDF and benchmark-input ZIP support team review. The official report, slide deck and final submission ZIP remain team work. Confirm official delivery instructions and GenAI policy with the team before exporting. [Submission handoff](DELIVERY.md)

## 14. Repository readiness and file inventory

Local HEAD, the local `origin/main` reference and live remote `refs/heads/main` resolved to `8eb89c20ed74f28a842674aa9d81b6d93e19f570` on 9 December. The branch is `main` and staging is empty. The candidate snapshot has 20 modified tracked paths and 154 untracked paths, including the internal PDF. The appendix lists these paths. Git whitespace checking against baseline passed. The internal PDF is the largest new artifact at under 1 MB. Keep the 55,234-byte v1 input ZIP. The candidate scan found no common credential markers or environment/cache/database paths. Git ignores the live `.env` file. The scan covers candidate files and archived entries.

Stage reviewed source, 15 recipe records, schema/rules, scripts, tests, dependencies, docs and relevant moderate-sized evidence. Preserve raw checkpoint JSON, v1 inputs ZIP, model/embedding results, results figures and historical comparison summaries because they explain claims. Keep local credentials, runtime databases, Python environments, model weights, tool caches, local preference files and transient outputs excluded. Keep the real PDF/slides/submission ZIP only at the team-approved delivery location.

**Safe Git Bash workflow after review and approval.** Verify path selection with the exact inventory in the appendix. Stop if remote moved, if staged names include runtime data, or if staged checks fail. Coordinate integration with the team if the remote moved. No automatic rebase or reset.

```bash
git status --short --branch
git diff --check
git ls-remote origin refs/heads/main
git rev-parse HEAD
git diff --stat
git ls-files --others --exclude-standard

# Use only after confirming the modified tracked files all belong to this contribution.
git add -u
git add -- agent/guardrails.py agent/model_config.py agent/ollama_backend.py agent/streaming.py \
  app data/recipe_knowledge.json data/recipes data/substitution_rules.json \
  docs/DELIVERY.md docs/INTEGRATION.md docs/pakistani_recipe_sources.json docs/FINAL_PROJECT_AUDIT.md \
  docs/FINAL_VALIDATION.md docs/TESTED_ENVIRONMENT.md docs/recipe_review_ledger.csv \
  docs/Flavor_Chef_Contribution_and_Project_Status_2026-12-09.pdf \
  docs/FINAL_VALIDATION.md docs/TESTED_ENVIRONMENT.md docs/recipe_review_ledger.csv \
  docs/Flavor_Chef_Contribution_and_Project_Status_2026-12-09.pdf \
  evaluation extensions flavor_data/connectivity.py flavor_data/neo4j_graph.py flavor_data/semantics.py \
  requirements-extensions.txt results tests
git diff --cached --name-status
git diff --cached --check
git diff --cached --stat
git status --short --branch

# After inspecting the staged content and completing team review.
git commit -m "Complete Flavor Chef corpus, application and evaluation"
git ls-remote origin refs/heads/main
# Only if the returned remote ref still matches your pre-commit base.
git push origin main
```

The exact changed paths follow in the appendix. If the directory contains additional work by the time you stage, narrow the path list. A reviewed feature branch is suitable if teammates want a PR before main integration.

## 15. Message A · Comprehensive team update

> Hi Viviana and Tomislav, I’ve finished the main integration work and put the results and remaining checks in `docs/FINAL_PROJECT_AUDIT.md`. Viviana’s corpus, pantry matcher, chunking and reranker are still the retrieval foundation. Tomislav’s LangGraph, Groq integration, allergen mapping and HTTP MCP tools are still the core of the assistant.
>
> I added the 15 sourced Pakistani recipes and six evaluation cases, the Streamlit chat and execution inspector, and the complete 40-answer, 120-score Ragas benchmark. I also extended the existing graph with deterministic named-recipe and quantity lookups, safer allergen replies, saved substitution fallback, genuine first-content streaming telemetry, and compound substitution planning. The Grah follow-up now recalls the right recipe and scales through MCP, and the Aloo Palak, Halwa and Mint Raita cases passed their targeted replay.
>
> The final Ragas run supports section-vector as our default. It scored 0.906 precision, 1.000 recall and 1.000 faithfulness at 21.6 ms mean retrieval. Section reranking reached 0.956 precision, with 0.950 recall and faithfulness at 349.3 ms. The ALLaM router was faster in its two successful HTTP interactions but failed structured parsing on both, so GPT-OSS 20B stays the default. We have live Neo4j substitution/allergen evidence and actual NeMo rail tests. Ollama is integrated but still needs a real local run. The full v2 replay passed 18/18 route/recipe/tool/conversation checks, with saved substitution fallback on two Groq writer rate limits. The audit has the exact results and limitations.
>
> Viviana, could you take the recipe/reference and evidence review from section 11? Tomislav, could you take the local Ollama run and hardware measurements from section 12 once you confirm your setup? I’ll consolidate the benchmark tables and failure cases for the report and slides and coordinate a clean end-to-end demo before we submit. Thanks for getting the core retrieval and agent work to a point where I could build on it.

## 16. Message B · Short coordination message

> Hi both, the final Ragas benchmark is complete at 120/120 and the latest full replay passed 18/18 defined checks. Section-vector and GPT-OSS 20B stay our defaults. Viviana, could you review the Pakistani recipes, labels and evaluation references using the checklist in `docs/FINAL_PROJECT_AUDIT.md`? Tomislav, could you verify Ollama offline on your machine and save the local run and hardware results using the same audit? I’ll pull the results into the report and demo. Thanks for the solid foundation on retrieval and MCP.

## 17. Recommended next steps

1. Review the candidate paths, Grah timing and risotto product assumptions. Record source, label, reference and graph fixture outcomes in the review ledger.
2. Run a clean teammate checkout smoke test and dry-run the demo. Collect Ollama evidence only if the hardware and time permit. Select reranking as the principal optional defense and use Neo4j or NeMo as secondary demonstrations with stated limits.
3. Prepare the PDF, slides, disclosure and ZIP with the final 120/120 tables and the diagnostic examples. Then stage explicit files, recheck live main, and perform the Git steps yourself.

## Appendix · Exact audited paths

Snapshot against `8eb89c2`.

### Modified tracked files

- `.gitignore`
- `README.md`
- `agent/graph.py`
- `agent/telemetry.py`
- `compare_chunking.py`
- `data/eval_cases.json`
- `data/ingredient_allergens.json`
- `data/ingredients.json`
- `data/recipes/bosnian_grah.json`
- `data/recipes/risotto_ai_funghi.json`
- `docs/genai_log.md`
- `flavor_data/index.py`
- `flavor_data/pantry.py`
- `flavor_data/recipes.py`
- `mcp_server/server.py`
- `requirements.txt`
- `results/chunking_per_question.csv`
- `results/chunking_summary.csv`
- `results/rerank_per_question.csv`
- `results/rerank_summary.csv`

### New files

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
- `docs/FINAL_PROJECT_AUDIT.md`
- `docs/FINAL_VALIDATION.md`
- `docs/Flavor_Chef_Contribution_and_Project_Status_2026-12-09.pdf`
- `docs/INTEGRATION.md`
- `docs/TESTED_ENVIRONMENT.md`
- `docs/pakistani_recipe_sources.json`
- `docs/recipe_review_ledger.csv`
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
- `evaluation/production_v3.py`
- `evaluation/relational_v3.py`
- `evaluation/reporting.py`
- `evaluation/resume_judge.py`
- `evaluation/robustness.py`
- `evaluation/robustness_cases.json`
- `evaluation/router_v3.py`
- `evaluation/safety_v3.json`
- `evaluation/safety_v3.py`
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
- `results/production_v3_gpt.json`
- `results/production_v3_local.json`
- `results/production_v3_qwen.json`
- `results/relational_v3.json`
- `results/robustness_v1/bge-fixed.json`
- `results/robustness_v1/bge-newline.json`
- `results/robustness_v1/bge-section-rerank.json`
- `results/robustness_v1/bge-section.json`
- `results/robustness_v1/config.json`
- `results/robustness_v1/minilm-section-rerank.json`
- `results/robustness_v1/minilm-section.json`
- `results/robustness_v1/summary.csv`
- `results/router_v3.json`
- `results/safety_v3.json`
- `results/safety_v3_post_fix.json`
- `tests/test_extensions.py`
- `tests/test_hardening.py`
- `tests/test_judge_resume.py`
- `tests/test_model_roles.py`
- `tests/test_workflow.py`
