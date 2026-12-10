# Flavor Chef release validation · 10 December 2026

## Final engineering handover

The [README](../README.md#streamlit-and-evaluation) gives the two-terminal startup commands. Consumer mode opens with starter prompts, a bottom composer and session-only chat history. Each conversation carries its own LangGraph thread, dietary requirements and confirmed batch. Developer mode exposes the original controls and turn inspector. Settings changes start a fresh chat. [Desktop](../results/release_ui_desktop.png) · [Mobile](../results/release_ui_mobile.png) · [Dark-mode adaptation](../results/release_ui_adaptation.png)

The final pass keeps the 4B Qwen profile at its measured 2,048-token context and adds a configurable request deadline through `FLAVOR_OLLAMA_TIMEOUT` (defaults to 90 seconds for Qwen 3.5 and 45 seconds for other tags). Schema failures can recover once through JSON mode on the same loopback model within the original time budget. A model configuration failure opens saved recipe and tool routes. A NeMo initialization failure leaves baseline checks active. A runtime NeMo rejection continues to block the affected output.

Tavily can try one more approved source from the original Search result set. It still requires a single explicit yield before a recipe can be remembered or scaled. A dairy-free request for Sweet Lassi can use the documented soy formulation and complete an independent conversion in the same turn. Serving math retains numeric precision while common fractions are formatted for household units.

The [full test log](../results/release_ui_regression.txt) records 84 passes and one error with live MCP, Tavily, Neo4j and NeMo. The local-only ramen test inherited the global external-discovery switch. The test now sets its expected mode and all four [affected checks](../results/release_ui_targeted.txt) passed. The [live smoke artifact](../results/release_ui_live.json) records cited answers from Groq and the warmed Qwen 4B model, a cold Ollama failure with saved-evidence fallback, and the corrected Sweet Lassi workflow from 6 to 9 servings. Live Tavily confirmed and scaled classic scones. Greek moussaka returned attributable leads without a validated card. The earlier 51-prompt replay and completed 40-answer, 120-judgment Ragas run remain historical evidence. This pass did not rerun or alter them.

Integration touches shared graph, Streamlit, README, GenAI log and regression-test files. Review these hunks against teammate changes. Keep `.env`, the virtual environment, local indexes and model files outside the submission. Git staging, integration and publishing remain under team control.

## Earlier release evidence

The current release work builds on Tomislav’s `8564afa` changes after Muneeb’s `8615c85` integration. HEAD and remote main were both `8564afa` at the final remote check. The supplied assignment and 15-page team QA report guided this work. The original source and recipe attributions remain in their ledgers. This is technical evidence for team review.

## Independent review of the baseline

The complete revision changed 12 paths. It separates tentative retrieval from the confirmed recipe, persists explicit allergy declarations, filters known allergen recommendations, and fixes initial pantry extraction, catalog discovery and Masoor Dal rescaling. The tests for state, adaptation and pantry intercept selected MCP or retrieval calls with doubles. They use actual recipe records and arithmetic where appropriate. The separate integration suite exercises service transport and optional extensions. A full baseline run with all optional prerequisites returned 59 passes and no skips. Its test surface did not cover simultaneous conversions, external retrieval, generalized transformations or a complete local-model run.

## Request lifecycle

```mermaid
flowchart LR
  I[Streamlit or CLI] --> P[LangGraph planning and session context]
  P --> D[Deterministic recipe, diet and measurement objectives]
  P --> R[Configured model router]
  R --> V[Local structured lookup and Chroma]
  D --> T[Typed HTTP MCP tools]
  V --> E[Evidence check and bounded recipe-scoped correction]
  E --> W[Grounded Groq or Ollama writer]
  E --> X[Registered external recipe lookup via MCP]
  T --> F[Validate tool outputs and synthesize]
  W --> F
  X --> F
  F --> S[Deterministic final gate and optional NeMo]
  S --> M[Commit confirmed batch and render trace]
```

- LangGraph checkpoints isolate thread identity, last confirmed batch, unresolved reference, pantry list, explicit dietary preferences and allergies. The saved ID points to the canonical local recipe. For an external batch, the validated source card is retained in the session. A failed search leaves the previous confirmed batch visible as such and blocks implicit use.
- Quantities come from the canonical recipe and the requested servings. Documented proportional transformations retain their parts and source, merge matching ingredient/unit pairs and are reapplied to a fresh scaled batch. Masoor Dal retains its separate step-level water and finishing-oil calculation. Unknown exact substitutions trigger clarification or a limitation. Kitchen validation remains pending.
- The planner records separately executed conversion objectives. Explicit numeric conversions need no recipe, and multiple ingredient conversions can use the confirmed batch. Mixed scaling and measurement preserve order. The tool schema controls payloads; conversion outages have a labelled local fallback. Invalid or unsupported density is reported per operation.
- Local lookup uses explicit aliases, structured records and catalog constraints. Named semantic retrieval may perform one recipe-scoped correction. Writer citations refer to the passages supplied. There is deliberately no autonomous tool loop, unrestricted web search or automatic substitution chaining. [Manual QA traceability register](RELEASE_QA_REGISTER.csv)

## External and culinary coverage

The opted-in online agent searches the local index before requesting an allowlisted sample of Japanese shoyu ramen through HTTP MCP. The tool retrieved the Gustivela card live, validated its stated CC0 licence and exact two-serving yield, normalized the nine measured ingredients, and kept its URL. The live follow-up scaled it to ten, including 1,000 g noodles. The source’s claimed historical attribution and authenticity remain independently unverified. The read-only HTTPS path has no caller-controlled URL, redirects, proxy inheritance or unbounded response. Structured data is rejected on missing servings, unsupported quantities or instruction-like text. The card goes to deterministic rendering, never to a router or writer prompt. External dietary adaptations are withheld when product labels or a substitution rule cannot be verified. [Registered source card](https://gustivela.com/en/recipes/japanese-shoyu-ramen-soft-egg-nori/)

The public TheMealDB developer API gave one Chinese-labelled ramen result with no yield in the observed probe. The developer option did not meet the Japanese ramen normalization criterion. Broader external search requires additional approved sources or a separately configured provider. The local knowledge replies currently cover baking leaveners and beginner guidance. Ordinary semantic corpus questions continue through RAG. Household mass/volume conversions use selected ingredient weights, distinguish US from imperial volume measures, and label approximation and packing effects. [TheMealDB developer guide](https://www.themealdb.com/docs_api_guide.php) · [King Arthur ingredient weights](https://www.kingarthurbaking.com/learn/ingredient-weight-chart)

## Evaluation and Extra Mile

The final suite ran **71 tests in 30.331 seconds**, with 71 passes, zero failures, zero errors and zero skips. All 11 previously skipped prerequisites were enabled. An additional Streamlit AppTest enabled NeMo using the base interpreter, entered a conversion in chat and confirmed the HTTP MCP answer and visible rail result. `pip check` passed. A constraint dry-run succeeded against the existing Windows environment. A fresh teammate install is still pending. [Verification and exact change inventory](../results/release_20261210_verification.json)

| Track | Observed evidence | Limit |
|---|---|---|
| Reranking | Frozen benchmark verification returned 40 answers and 120/120 scores, including 12 identical-input reuses. Original files and fingerprint preserved. Section-vector stays the default. V1 section precision/recall/faithfulness were .906/1.000/1.000 at 21.6 ms. Section+rerank produced .956/.950/.950 at 349.3 ms. | Small paired set. Prior robustness improved top-recipe accuracy from 13/14 to 14/14 while full fact coverage dropped from 11/14 to 10/14. [Frozen evidence](../results/controlled/FINDINGS.md) · [Robustness](../results/robustness_v1/summary.csv) |
| GraphRAG | Current Neo4j ingestion returned 45 recipes, 161 ingredient flags and 72 substitutions. All six matched live relational probes passed. Scoped refresh and the live HTTP application trace are covered by the suite. Graph evidence separates replacement parts, ratios, known conflicts in untouched ingredients and uncertain labels. | Recipe-scoped documented relationships and direct replacements. [Paired graph evidence](../results/release_20261210_graph.json) |
| NeMo | The app discovers the optional overlay. Actual Colang rails blocked 7/7 adversarial probes and accepted 5/5 benign probes, compared with 6/7 and 5/5 for deterministic rules alone. Median recorded guardrail time went from below 0.1 ms at the displayed precision to 5.55 ms. | Small lexical replay and synthetic injection checks. The SDK emits deprecation warnings. The fake chat model avoids unrelated generation in this actual framework run. [Deterministic baseline](../results/release_20261210_safety_baseline.json) · [NeMo replay](../results/release_20261210_safety_nemo.json) |
| Ollama | Ollama 0.40.21 ran Qwen2.5 1.5B Instruct GGUF Q4_K_M, 986 MB on disk, context 4,096. Local mode used loopback MCP and Ollama with cloud mode disabled. | Warm model routing still missed one test case; see matched comparison below. No packet capture or physical network disconnection was performed. [Runtime model details](../results/release_20261210_local/local_ollama_after.json) |

### Matched local/cloud cases

Four cases each ran twice, for eight observed turns per arm. The local profile passed 6/8 checks and the GPT-OSS 20B Groq control passed 8/8. Both produced two cited Mint Raita answers that passed the same literal fact checks. Local failed both spaghetti routing cases, including a 45.3 s router read timeout on the first attempt. Warm local routing returned a structured decision in 944.3 ms but took the wrong route. The warmer of the two local Mint Raita streams reported 488 input tokens, 54 output tokens, 352.7 ms to first model content, 71.54 tokens/s and 1,108.9 ms model time. The earlier stream received first content at 43.38 s while the runtime was settling; that value includes transport/waiting. Groq’s median time to first generated content was 773.1 ms across its two writer calls. Local runtime reported 1,169,382,440 resident VRAM bytes on the laptop’s RTX 3050 (4 GiB, driver 581.29). First-content timings describe application arrival. The arms share cases, retrieval settings and the production corpus hash. Repository code changed for unrelated release work between launches, so this is a descriptive comparison. [Local measured rows](../results/release_20261210_local/) · [Matched Groq control](../results/release_20261210_cloud/)

A separate software-offline check ran both the agent and a dedicated MCP process with `FLAVOR_OFFLINE=1`. The external-fetch tool rejected the call before transport, the cold and warm Mint Raita writer replies were cited, and independent HTTP MCP scaled Chapati to seven. All three turns reported zero Groq calls. Ollama reported 3,178 ms versus 5 ms model load, 3,798 ms versus 333 ms to first content, and 73.06 versus 75.15 tokens/s. Each writer used 484 prompt and 45 completion tokens. GPU snapshots were 0 MiB before load and 1,209 MiB after each writer run. System memory available changed from 11.98 GiB to 11.22 GiB of 27.86 GiB usable. These are point-in-time system values. [Dedicated offline proof](../results/release_20261210_offline_proof.json)

## Assignment compliance

| Criterion | Weight | Technical evidence and remaining defense work |
|---|---:|---|
| Data curation and chunking | 25% | 45 recipes, structured ingredients/times/diets, two local Chroma layouts, warm/cold observations and a known decimal split. Human provenance, allergen and adaptation review remains pending. |
| Orchestration and MCP | 35% | Stateful LangGraph, typed local HTTP MCP, validated scaling, bounded planning and correction, opt-in external retrieval. Explain confirmed identity, mixed tool workflows and why the system abstains on incomplete evidence. |
| Evaluation and diagnostic iteration | 20% | 18 ground-truth scenarios, four frozen Ragas configurations and three required metrics. Show packet-time disagreement, missed rag facts, router errors and matched limitations. |
| Telemetry and local UI | 10% | Streamlit, data provenance, stage and model latency, first content, model tokens, tools, objectives, outcomes and candidate versus supplied passages. Browser paint is outside TTFT. |
| Process and GenAI | 10% | Versioned evidence, actual failures, team ownership, manual register and AI disclosure. Team peer review and individual oral defense remain. |

## Reproduce from a Windows checkout

Use Python 3.13 and the tested versions in the environment snapshot. From the repository root, install the base requirements and build the indexes with the embedding weights reachable or cached. Configure optional provider credentials in ignored `.env`. No Groq key is needed for local rule mode or Ollama. [Tested environment](TESTED_ENVIRONMENT.md) · [Service and Git Bash setup](INTEGRATION.md)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt -c requirements-tested-win-py313.txt
.\.venv\Scripts\python build_index.py
# Optional Neo4j driver, after configuring the local Neo4j service
.\.venv\Scripts\python -m pip install "neo4j==5.28.8"
.\.venv\Scripts\python -m flavor_data.neo4j_graph
# Optional NeMo overlay for the base application's interpreter
.\.venv\Scripts\python -m pip install --target .venv/nemo-extra "nemoguardrails==0.25.0"
.\.venv\Scripts\python -m mcp_server.server
```

In the app/test terminal:

```powershell
$env:FLAVOR_EXTERNAL_RECIPES = '1'  # Optional. Configure TAVILY_API_KEY in the ignored .env.
.\.venv\Scripts\python -m evaluation.preflight
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
$env:FLAVOR_LIVE_TESTS = '1'
$env:FLAVOR_TEST_NEMO = '1'
$env:FLAVOR_TEST_EXTERNAL = '1'
$env:FLAVOR_TEST_EXTENSION_MCP = 'http://127.0.0.1:8000/mcp'
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m evaluation.resume_judge --verify-only
```

Local model setup uses the official Windows installer. With the daemon on loopback, download the model before enabling offline mode. To use a nondefault Ollama port set `FLAVOR_OLLAMA_URL` to its loopback URL and `OLLAMA_HOST` for the daemon. Set `FLAVOR_OFFLINE=1` on both MCP and app terminals and start Ollama with `OLLAMA_NO_CLOUD=1`. Rebuild/cache indexes ahead of time. The stronger `defense` profile is configurable and untested. The official Qwen2.5 tag list reports about 4.7 GB for 7B Q4_K_M, so select it only after confirming defense hardware and memory headroom. The lightweight profile is Apache 2.0 Qwen2.5 1.5B. [Official Ollama Windows installer](https://ollama.com/download/windows) · [Model tags](https://ollama.com/library/qwen2.5/tags)

```powershell
ollama pull qwen2.5:1.5b-instruct-q4_K_M
$env:FLAVOR_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:FLAVOR_OLLAMA_PROFILE = 'lightweight'
$env:FLAVOR_OLLAMA_CONTEXT = '4096'
$env:FLAVOR_OLLAMA_MAX_TOKENS = '256'
.\.venv\Scripts\python -m evaluation.model_experiment --preset local --router ollama:qwen2.5:1.5b-instruct-q4_K_M --answerer ollama:qwen2.5:1.5b-instruct-q4_K_M --case-id vivi-02 --case-id muneeb-04 --case-id tommy-01 --case-id muneeb-06 --repeats 2 --output results/local_reproduction
```

The MVP and principal reranking extension have reproducible technical evidence. The broader product QA goals remain partially verified for independently reviewed dietary adaptations, broad external coverage and small-model intent reliability. Keep the two supplied QA/assignment PDFs and official Friday report work separate from the software change set. Exclude credentials, environments, model weights and live databases.
