# Flavor Chef integration and technical defense

## Run the application on Windows

From the repository root in PowerShell, select `.venv\Scripts\python.exe` as the VS Code interpreter. These commands use the interpreter directly, so execution policy need not permit activation scripts.

The measured stack used Python 3.13.7, Streamlit 1.68.0, LangGraph 1.3.0, FastMCP 4.2.7 and PyTorch 2.15.0 CPU. The Hugging Face snapshots were `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` for BGE and `233902d25c440f23af6f7d6e94d2946bac0bee0a` for the cross-encoder. Additional model and package versions appear in [the run configuration](../results/controlled/config.json).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip check
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:LLAMA_INDEX_CACHE_DIR = "$env:USERPROFILE/.cache/huggingface/hub"
.\.venv\Scripts\python -m evaluation.corpus
.\.venv\Scripts\python build_index.py
.\.venv\Scripts\python -m mcp_server.server
```

The first build and first reranking query need Hugging Face model downloads. The cache variable shares one location between the embedding library and Hugging Face. Set it in each terminal. With both checkpoints cached, `$env:HF_HUB_OFFLINE = '1'` makes retrieval independent of the model hub. This setting does not affect Groq. Put the Groq credential in the ignored root `.env` under `GROQ_API_KEY` or set the process variable. The judge and generator both use the Groq endpoint.

In a second terminal, repeat the environment settings and run the interface.

```powershell
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open [the local chat](http://127.0.0.1:8501). The MCP endpoint listens at `http://127.0.0.1:8000/mcp`. Restart each process after backend code or index changes. The UI offers an explicit rule-router mode for tool and conversation demos. Free-form grounded generation uses Groq. Search needs both the corpus and a built collection. Scaling a named dish and unit conversions can work while Chroma is unavailable.

## Reproduce the evidence

Run these in order after the index build. The chunk-size experiment rebuilds collections, then restores fixed-128. Keep the application and other experiments idle during that operation. Start MCP before the agent replay and integration tests.

```powershell
$env:RAGAS_DO_NOT_TRACK = 'true'
.\.venv\Scripts\python compare_chunking.py --top-k 4 --show-misses
.\.venv\Scripts\python compare_rerank.py --top-k 4 --show-top
.\.venv\Scripts\python -m evaluation.boundaries
.\.venv\Scripts\python -m evaluation.benchmark --top-k 4 --judge openai/gpt-oss-120b
.\.venv\Scripts\python -m evaluation.agent_cases
.\.venv\Scripts\python -m evaluation.agent_cases --local
$env:FLAVOR_LIVE_TESTS = '1'
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The controlled CLI checkpoints retrieval, generation and each judgment. Reuse its output directory to resume, with one writer per directory. Choose a new directory with `--output results/replicate_02` for independent replication or changes to inputs, backed model settings or code. Per-case JSON holds the actual hits, verbatim input passages, answer, cited passage IDs, reference, scores and error types. The CSV summaries report the denominator for every metric. Generation and judge failures can be retried on the next invocation. A genuine model abstention is retained. The agent replay writes a separate set of full turn records for each mode.

To replot a finished run, use `python -m evaluation.figure` in a Python environment with Matplotlib. The experiment itself does not need Matplotlib. To replicate the targeted agent diagnosis, run this from a terminal with the same cache and Groq settings.

```powershell
.\.venv\Scripts\python -m evaluation.agent_cases --case-id vivi-06 --case-id muneeb-01 --case-id muneeb-02 --case-id muneeb-04 --output results/diagnostic_replay
```

## Corpus and ground truth

The corpus has 15 Argentinian, eight Bosnian, seven Italian and 15 Pakistani recipes. Seven of the 45 take under 20 minutes. Median recorded duration is 50 minutes. Of 121 ingredients used, 60 occur in multiple recipes. The most shared include onion (25 recipes), oil (17 recipes for the vegetable-oil entry) and garlic (16). Tags overlap. The corpus contains 11 vegan, 25 vegetarian, 23 gluten-free and 19 dairy-free records. These are counts of recorded classifications.

The Pakistani contribution uses 15 identified Tea for Turmeric recipe cards. Structured fields supplied the yield, quantities and procedure. Codex selected one preparation when a card listed alternatives, specified metric weights for ambiguous sizes and wrote shorter directions. These are adapted records. All use one publisher, so regional coverage and independence are limited. The source ledger gives the actual URL and adaptation for each ID. It also stores USDA SR Legacy record IDs, energy densities and assumed consumed grams. The validator recalculates the total from those values. Estimates include frying oil, assume a 70% edible fraction for bone-in chicken and exclude strained tea leaves and discarded whole spices. For seekh kebab the stated serving is two skewers. For tandoori chicken the recorded elapsed time includes marination. All 15 records, substitute advice, commercial blends, yields and nutrition estimates await human review. Review calorie-sensitive fat quantities and the chicken edible fraction first. [Recipe provenance](pakistani_recipe_sources.json) · [USDA source data](https://fdc.nal.usda.gov/download-datasets/)

The added dictionary entries distinguish whole cumin seeds from powder, split red lentils from generic lentils and fresh pods from dried okra. The existing generic alias “okra” still maps to dried okra. Use “fresh okra” or “bhindi” for fresh pods. A purchased spice blend needs label verification. Absence of a mapped category gives no cross-contact assurance.

The 18 cases contain six lookups, four substitutions, four conversions/scalings, two retrieval-to-tool follow-ups and two conversational turns. Muneeb’s five retrieval cases test quantities, allergen categories, a two-stage cooking time and two distinct substitutions. His conversational case depends on a previous scaling turn. Questions and references were recorded before comparative runs. The 12 teammate references were preserved. The risotto record declares celery and milk, but the ingredient map treats celery in stock as label-dependent. Its vegetarian tag also needs the recipe’s vegetarian-rennet substitution. Bosnian grah includes overnight soaking in its steps but lists 110 total minutes. The grah vegetarian reference includes an unsolicited vegan adaptation and may penalize retrieval even when the direct answer is correct. The numeric conversion and scaling references agree with the stored quantities. [Case records](../data/eval_cases.json) · [Corpus checks](../results/corpus.json)

## Data flow and observability

1. Streamlit owns one `ChatSession` per browser session. Its compiled LangGraph, UUID checkpoint thread, asynchronous runner and transcript survive reruns together. New conversation replaces all four. An API client stays on the session's event loop across turns.
2. `run_turn` adds a per-call LangChain usage callback and times the graph with a monotonic timer. The graph recognizes clear local intents, resumes incomplete requests and invokes the Groq structured router for other inputs. The sidebar explicitly identifies the selected mode.
3. Retrieval normally requests four section chunks. The graph selects the top recipe. The generator receives only hits from that recipe. Some requests return saved ingredients, serving counts or instructions directly. The inspector records retrieved and generator-supplied chunks separately. A section score is the retriever adapter's returned score. A reranked score comes from the cross-encoder. Comparing the numeric scales across those models is inappropriate.
4. Scaling, conversion and pantry ranking execute through a FastMCP HTTP client. The trace records the invoked tool name, arguments, returned structured content and failure type where available. Pantry ranking filters the saved catalog and requires at least one match beyond staples. It ranks by fewest missing ingredients, then most on hand and shortest cooking time. Follow-ups can narrow the results to the previous recommendations.
5. The graph updates recipe, batch quantity, ingredients and pending request. The UI shows the completed response and a collapsible inspector. While a turn runs, a callback reports observed graph-node starts. The inspector shows Groq chat-model invocations, returned input/output token totals and total agent latency. SDK retries can cause additional HTTP requests within a single model invocation. Missing usage stays unavailable. Tokenizer context counts in the benchmark are estimates using LlamaIndex’s tokenizer. Provider prompt tokens include instructions, structured-output overhead and input evidence.
6. Model TTFT is unavailable for this path. The endpoint returns the complete structured response. The elapsed time around `ainvoke` measures the whole turn, and UI rendering happens afterward. The UI reports TTFT as unavailable. [Groq structured output support](https://console.groq.com/docs/structured-outputs)

## Experiment and oral defense

The bi-encoder embeds recipe text independently and finds nearby vectors in Chroma. With reranking, a second transformer reads the question and each of ten retrieved passages jointly and reorders them before selecting four. It cannot recover evidence outside that pool. Fixed chunks use a sentence-aware splitter with a 128-token ceiling and 20-token overlap. A boundary can separate ingredients or a substitution qualifier. Section chunks keep each overview, ingredient list, method or set of substitutions together and repeat the recipe title. Section lengths vary, which matters for token cost.

The controlled run sends the same ten retrieval questions through all four conditions. It verifies both stored collections against the corpus text and calls the existing structured answerer with all four hits in rank order. Those exact texts are also supplied to the metrics. Ground truth stays out of the generation prompt. This isolates the chunk and ranking choices from the graph’s filtering and deterministic paths. The independent graph replay uses fresh checkpoints, replays history and captures the actual context policy and each tool result.

| Ragas 0.4.4 metric | Input and interpretation |
|---|---|
| Context Precision with reference | For each ranked passage the judge decides usefulness to the reference. Average precision rewards placing useful passages earlier. |
| Context Recall | The judge checks which reference claims the passages support. Additional claims in a reference can lower this score even if the direct question can be answered. |
| Faithfulness | The judge breaks the generated answer into statements, checks their support in the generator’s passages and reports the supported fraction. A short or incomplete answer can be entirely faithful. |

The generator is Groq GPT-OSS 20B at temperature zero. The judge is GPT-OSS 120B via Groq’s OpenAI-compatible endpoint, Instructor JSON mode and Ragas collections. Judge sampling is fixed at temperature zero, top-p one and a 4096-token ceiling. The judge is larger and independently invoked, though both models share a family. Structured output validates format. It cannot guarantee correct judgments. API quotas, backend changes and nondeterminism remain relevant. The client retries transient errors within a bounded policy. `--pause` spaces judgment calls. Failed or undefined values are missing. Means use valid observations and deltas use matched question pairs. With ten retrieval questions, a single example can materially shift a mean. [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) · [Groq rate limits](https://console.groq.com/docs/rate-limits)

For the live defense, open one row in `results/controlled/cases`, point to its ranked chunks, then locate the exact quantity or qualifier supporting its reference. Show how a correct recipe at rank one can still lack that evidence. In the UI, scale Chapati to ten servings and ask which recipe was selected. Expand both turns to show the MCP request and reply, and the later use of session state. Start a new chat and ask again to demonstrate isolation. Use the paired-delta file to explain the measured benefit and cost of reranking.

## Requirements and submission ownership

| Official weighting | Evidence to show | Remaining review |
|---|---|---|
| Corpus and chunking · 25% | Validated 45-record corpus, source ledger, nutrition inputs, both local indexes, chunk-size experiment | Peer review recipe adaptations, timings, aliases and commercial products |
| Agent and MCP · 35% | Stateful graph, three registered tools, HTTP traces, 18-case replay and multi-turn tests | Demonstrate a clarification and a failed service in person |
| Evaluation and iteration · 20% | Frozen references, 2 × 2 controlled experiment, per-question evidence, paired scores and failures | Explain weak cases and validate the interpretation independently |
| Local pipeline, telemetry and UI · 10% | Working Streamlit chat, per-session state, token counts, elapsed time and visible MCP activity | Explain the structured endpoint’s TTFT limitation |
| Process and transparency · 10% | Existing team entries plus Muneeb’s disclosure and reproducible commands | Record actual peer feedback and individual defense rehearsal |
| Extra Mile | Cross-encoder ablation with Ragas, recipe-hit diagnostics and measured latency | Defend a deployment choice using measured deltas and uncertainty |

The test machine has an AMD Ryzen 9 5900HX (16 logical CPUs), 27.86 GiB usable RAM and an RTX 3050 Laptop GPU with 4096 MiB VRAM. NVIDIA’s driver reports CUDA capability 13.0. The installed PyTorch wheel is CPU-only. Ollama was absent from PATH. A 20B model at four bits would need roughly 10 GB for weights alone, before runtime and context costs. Fully GPU-resident baseline parity falls outside this hardware budget. A smaller local model or CPU offload changes the experiment. No edge performance or local token-rate claim was measured.

The team still owns the final PDF, slides, peer review and submission ZIP. A defensible commit split is (1) sourced corpus, aliases, nutrition and frozen cases, (2) evaluation, experiments, results and regression tests, then (3) graph observability, Streamlit, runbook and disclosure. Include graph dependencies with any tests that import the new interface.

## Measured failure analysis

The initial Groq replay matched the expected final route on 15/18 scenarios. Five of six tool cases passed tool-name, argument and numerical checks over actual MCP. Both conversational checks passed, including retention of the ten-serving chapati batch. One of the 15 route matches still returned a generation error. Route accuracy alone overstates the user experience. Across 21 turns including history, 25 Groq model invocations were observed. Usage was available for 17 turns, totaling 22,710 prompt and 1,546 completion tokens on those turns. Median end-to-end turn latency was 5.35 seconds in this run. The separate rule-router replay passed its 18 route/recipe/tool/conversation checks with zero Groq calls. It does not evaluate free-form generation. [Groq replay](../results/agent/groq/cases.csv) · [Local replay](../results/agent/local/cases.csv)

The graph originally collapsed provider and parsing failures into the same user message. The inspector now records the exception class, stage and available HTTP status, without persisting error bodies. A separate four-case replay recovered the halwa allergen answer and mint-raita substitution. It also exposed two semantic routing failures. The model interpreted the grah ingredient request as pantry discovery, so the subsequent pronoun had no selected recipe. It interpreted a quantity lookup for three people as a scaling request. The MCP returned the correct spinach and potato quantities, but the operation did not match the specified route. The initial failures have no recorded status code, so attributing them specifically to rate limits would exceed the evidence. Keep these repeats separate from the original denominator. [Diagnostic replay](../results/diagnostic_replay/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/cases.csv)

Fixed splitting broke the literal ingredient line for 0.5 g cayenne in Aloo Palak between the decimal point and the next digit. Across the collection, the experiment counted a line as intact if any single chunk from the same recipe contained the entire original line. Using a newline as the splitter's first paragraph separator kept all 770 tested lines intact under the same token budget. Stored token occurrences rose by 146 (0.9%) over fixed-128. This is a structural diagnostic. Its effect on answer quality would need another controlled generation and judge run.

| Splitter | Chunks | Stored token occurrences | Intact ingredient lines | Intact preparation steps | Intact substitutions |
|---|---:|---:|---:|---:|---:|
| Fixed 128, overlap 20 | 174 | 15,874 | 450/457 | 221/241 | 67/72 |
| Recipe sections | 180 | 14,803 | 457/457 | 241/241 | 72/72 |
| Fixed 128, newline first | 160 | 16,020 | 457/457 | 241/241 | 72/72 |

Section chunks averaged 326.9 context tokens at top four in the vector-only experiment. Fixed 64, 128 and 256 averaged 215.7, 392.6 and 758.4 respectively. Each configuration placed the expected recipe first on all ten questions. Named dishes make this a weak discriminator. The per-passage judgments and boundary analysis discriminate between evidence sets that tie on recipe rank. [Boundary experiment](../results/boundary_summary.csv) · [Affected recipe lines](../results/boundary_fragments.json) · [Chunk-size comparison](../results/chunking_summary.csv)

Eleven automated tests passed with live integrations enabled. They cover the corpus and aliases, calorie reconciliation, scaling, missing scores and paired denominators, actual generation inputs, direct-answer bypass, session isolation and Streamlit reset. Three controlled failure/evidence tests inject a retriever, answerer, router or MCP failure. Live tests contact the local HTTP server and both vector collections with and without reranking. Streamlit also served its local health endpoint successfully. Original submission-model outcomes and the Ragas run are separate from the regression tests.

Two further tests passed after the quota-aware resume path was added. They verify metric input identity, ordering, provider retry timing and the wait-budget cutoff with a simulated HTTP transport. Thirteen distinct tests passed across the two invocations.

## Ragas results and deployment decision

The [controlled results brief](../results/controlled/FINDINGS.md) contains the measured four-way comparison, matched deltas and valid sample sizes. The JSON files preserve each input and response. For the gluten-free spaghetti question, fixed-vector recall was 0 and fixed-reranked recall was 1. Neither set of four passages contained the reference instruction to check the packet cooking time. The substitution itself appeared in the evidence. The score gain therefore overstates recovery of the complete reference. [Vector evidence](../results/controlled/cases/fixed-0-vivi-05.json) · [Reranked evidence](../results/controlled/cases/fixed-1-vivi-05.json)

For Masoor Dal, fixed reranking returned four chunks from the target recipe. The answer gave the recorded 14 g alternative and added a comment about finishing fat. Faithfulness was 0.75. The scalar does not identify which claim the judge rejected. For Aloo Palak, section reranking promoted the ingredient list above the overview. Both chunks identify the right recipe, but the ingredient list contains the requested weights. [Dal answer](../results/controlled/cases/fixed-1-muneeb-05.json) · [Ranked hits by question](../results/rerank_per_question.csv)

Keep section-vector retrieval as the demonstration default. It achieved 1.00 Context Recall on these ten questions, used fewer context tokens than fixed-128 and avoided cross-encoder latency. Host load varied during timing and the sample is small. Prioritize human review of reference and source assumptions first, then evaluate unseen named-dish and pantry paraphrases. Test the newline-first splitter on new retrieval questions before promoting it into the production index.

The Groq daily token quota interrupted the 120B judge run. The score-only resume command checks the original input fingerprint and model settings, then reuses scores only for identical metric-specific inputs, including the ordered passage texts. Faithfulness additionally requires the identical generated answer. Each reused observation records its origin. Remaining requests honor the provider's retry time under a bounded wait budget. No model switch is involved. To resume on another day and regenerate the brief:

```powershell
.\.venv\Scripts\python -m evaluation.resume_judge --wait-hours 0
.\.venv\Scripts\python -m evaluation.findings
python -m evaluation.figure
```

`--wait-hours 0` stops on the first quota response and keeps each judgment already saved. Run the same command again when the quota permits. A positive value lets the command wait up to the supplied number of hours for a provider retry. Run one writer per results directory.

At the 9 December checkpoint, all 40 controlled answers were available and 101 of 120 judgment cells were filled. Twelve cells reused a judgment for an identical input. The missing cells are one section-vector Faithfulness score and six scores per metric for section reranking. Use the paired denominators in the results brief when citing the section reranking comparison.

## Final integration pass

The targeted GPT-OSS replay passed the four affected scenarios. The same subset initially had one passing case under the route and tool assertions, and that passing case returned a generation error. This gives a before-and-after comparison for the selected failures. It does not estimate post-fix accuracy across all 18 cases. [Original replay](../results/agent/groq/cases.csv) · [Final targeted replay](../results/post_fix/groq/subset_vivi-06_muneeb-01_muneeb-02_muneeb-04/cases.csv)

| Case | Previously observed | Final measured behavior |
|---|---|---|
| Grah lookup then scaling | Recipe lookup took the pantry route and left no recipe for the follow-up. The numerical check could not pass because the tool never ran. | Saved ingredient lookup selected the recipe. Local HTTP MCP scaled to eight servings and returned 1,000 g beans, 600 g beef and the other expected quantities. |
| Aloo Palak ingredient quantities | Initial router failure. Diagnostic replay interpreted the existing three-person yield as a scaling request. | Reads the saved three-serving ingredient list. Reports 450 g spinach and 250 g potatoes. |
| Sooji ka Halwa allergens | Retrieval route matched, but the answerer failed. The original trace lacked an error category. | Reads wheat semolina and butter flags directly from the ingredient map. Reports gluten and milk and gives label and cross-contact guidance. |
| Mint Raita substitution | Initial router failure. The first diagnostic replay recovered. The original trace lacked an error category. | Selects grounded retrieval for the named substitution. One live Groq generation returned the 1 g alternative and the steps to skip. |

The planner gives clear saved recipe lookups and explicit numeric commands precedence over model classification. A change to a named dish's serving count uses MCP. The substitution path prefers the named recipe and falls back to its saved options on model failure, with the original error in the trace. General requests still go through the model. The Streamlit inspector identifies direct answers by the absence of generator-supplied passages. Publisher links are available for the two cuisines with source ledgers. Retrieval controls apply to recipe search and start a fresh session. Component telemetry measures classification when invoked, vector search with any reranking, generation when invoked and the MCP HTTP client exchange. These wall-clock durations do not measure TTFT.

The production changes are outside the controlled benchmark fingerprint. Recipe data, retrieval engine, structured answerer, experimental questions, original answers and judge settings were retained. All 18 final regression tests passed with live integrations enabled. They check that top-four vector results match the prefix of the vector candidate pool, that reranked hits come from that pool, and that scores are sorted for both chunking strategies across all ten frozen questions. They also verify actual Chroma dietary and time filters, real MCP scaling for an unseen yield question and simulated provider and transport failures.

### Extension scope

- **Culinary safeguards.** The custom graph checks use the stored allergen map for explicit questions, account for labels and unmapped ingredients, decline safety screening through the pantry tool, and detect some explicit prompt overrides and unsafe poultry requests. Tests exercise an unseen allergy follow-up, an override request and an unsafe preparation request. This is a lightweight implementation. The phrase checks cover common cases and can miss paraphrases. They provide no ingredient-label, cross-contact, allergy or cooking-safety certification. A NeMo deployment would need an independently tested policy and model integration.
- **Local LLM.** No Ollama or llama.cpp executable was found. A small quantized model may fit with a short context on 4 GB VRAM. A fair comparison would first confirm structured routing and citations, then measure peak VRAM, cold and warm latency, prompt and generated tokens, and answer quality. Evaluate privacy based on actual local traffic and fallback configuration. No local LLM run was measured. Groq remains the model backend, and local rule mode remains available for deterministic functions.
- **GraphRAG.** The recipe substitution entries are directional, local to the recipe and often carry conditions. A credible graph would model the source and validity of each replacement edge, propagate product-dependent allergen rules and test independently annotated multi-hop paths against vector retrieval. Transitive substitution and dietary compatibility cannot be assumed from the current records. This is a team extension candidate and no graph evaluation is claimed.

### Individual defense prompts

1. In `agent/graph.py`, show how the first Grah turn selects the recipe and how the second resolves “it.” Explain why the scale result proves an MCP call completed and show the request and response.
2. In `flavor_data/index.py`, explain independent BGE embeddings and joint cross-encoder scoring. Show the spaghetti packet-time evidence and distinguish recipe hit rate, recall of reference claims and faithfulness of the generated response.
3. In `evaluation/benchmark.py` and `evaluation/resume_judge.py`, explain why exact text and ordering matter, how a missing observation affects the denominator, and why reusing a judgment for identical inputs provides paired evidence without an independent second verdict.
4. In `app/session.py`, explain why a graph, event loop and checkpoint thread are per chat. Show model usage for the raita answer and zero Groq calls for the halwa facts. Explain why a completed structured response provides no observed first-token timestamp.

## Corpus v2 and final application evidence

The original controlled files belong to corpus v1. The input archive contains the exact 53 files in the original SHA-256 calculation, in the original byte order. The expected digest is `0f245cb0e650fcbe1e22bb1c59afd67c02620703413c2ab38f4de5bbc507244e`. For an independent v1 rerun, copy the project to a scratch location, use an empty `data/` there, extract the archive over the scratch copy and rebuild its indexes. Keep a replicate in a separate results directory. A score-only resume reads the immutable prompts, passages and generated responses from the checkpoints and verifies the archived input hash. [Archived inputs](../results/controlled/inputs-v1.zip) · [Measured results](../results/controlled/FINDINGS.md)

At this historical checkpoint the v1 benchmark had 103/120 valid scores and all 40 answers. The remaining 17 scores were subsequently completed. Use the complete findings for the final paired tables. Section-vector remains the demo default. In the spaghetti case, the fixed-reranked recall scalar credited the full reference while the packet-time qualifier was absent. The aggregate retains the score and the source passages support a reviewer check. [Completed Ragas findings](../results/controlled/FINDINGS.md)

```powershell
.\.venv\Scripts\python -m evaluation.resume_judge --verify-only
.\.venv\Scripts\python -m evaluation.resume_judge --wait-hours 0
.\.venv\Scripts\python -m evaluation.findings
python -m evaluation.figure
```

Corpus v2 still has 45 recipes, with 124 distinct recipe ingredients and 60 repeated ingredients. Declared recipe allergens include milk in 25, gluten in 18, eggs in 13, celery in four and nuts in one. Bhindi uses the adapted amounts of 180 g onion, 240 g tomatoes and 75 g oil across two okra batches and a separate masala stage. The publisher lists 300 g onion and 200 to 225 g tomatoes. Sweet Lassi now requires ready-made ice and calls for liquid whipping cream. Its half-and-half replacement retains milk. The data distinguish juice from whole lemon, with an explicit compatibility rule for legacy liquid measurements and a one-way pantry rule for juicing whole fruit. All Pakistani calories reconcile to the recorded energy coefficients and edible grams. The 70% edible chicken fraction, oil and marinade accounting, spice-blend labels and portion yields remain estimates for human review. [Bhindi recipe card](https://www.teaforturmeric.com/bhindi-okra-curry/) · [Lassi recipe card](https://www.teaforturmeric.com/lassi/) · [Provenance](pakistani_recipe_sources.json)

Structured substitution rules support a 70:30 flour blend by weight and a 1:1 liquid cream replacement by volume. The MCP tool computes amounts with the original unit and returns the mapped allergens. Run the chat prompt `Substitution plan for atta flour in Chapati` to see 196 g white whole wheat flour and 84 g plain flour, both with gluten. Other corpus substitutions resolve to canonical targets, compounds or explicit omissions. Unspecified ratios remain unspecified. The knowledge layer adds selected recipe aliases and source-supported elapsed-time components. The automatic validator checks those components against recorded elapsed time. The production indexes were rebuilt at 174 fixed and 180 section chunks. [Semantic rules](../data/substitution_rules.json) · [Recipe aliases and stages](../data/recipe_knowledge.json)

### Streaming and replay

The default app streams Groq JSON Object Mode for generation and validates the complete response against `RecipeAnswer`. The graph still checks citation IDs. A rejected or malformed stream can fall back to the existing strict schema answerer. The routing classifier retains strict structured output. The original controlled benchmark retains its strict generator. Streamed JSON, reasoning events and tool metadata stay outside the chat. The first non-empty answer-content delta uses a monotonic timer from invocation. It excludes time before the invocation and does not measure browser paint. The browser receives the validated answer after completion. For strict calls model TTFT remains unavailable. For deterministic turns it is inapplicable. [Groq structured outputs](https://console.groq.com/docs/structured-outputs) · [Groq chat API](https://console.groq.com/docs/api-reference)

The full v2 replay passed 18/18 route, recipe, tool and conversational checks. Three streams completed with first content at 710.1, 760.0 and 797.8 ms. Their content arrived close to stream completion. Two streams hit HTTP 429 and used saved substitution evidence. Route checks count those fallbacks and do not establish that all model answers completed or were correct. The replay logs graph stages, component durations, actual tool payloads and available per-call usage. [Live replay](../results/final_v2/groq/turns.json)

The final 28-test suite passed on Windows with live vector indexes, MCP, Neo4j and the NeMo overlay enabled. Ollama used a simulated HTTP exchange. Earlier comparisons and the final replay remain separately stored.

```powershell
.\.venv\Scripts\python -m evaluation.agent_cases --streaming --output results/v2_replay
```

### Optional extensions

| Extension | Integration and evidence |
|---|---|
| Cross-encoder | Existing ten-candidate reordering verified on both v2 indexes. The original v1 Ragas run and visualizations document precision, recall and faithfulness effects with paired sample counts. |
| Neo4j GraphRAG | Neo4j Community 5.26.35 ingested 45 recipes and 72 substitution records. The graph follows recipe → documented substitution → replacement ingredient → allergen and adds recipe diet tags and source provenance. Requests use parameterized Cypher. Path validity is recipe-specific. Two live MCP queries returned the Chapati blend and Lassi replacements with part-level allergens. The corresponding top-four vector results contained the replacement text for both questions. The graph adds ratios and explicitly connects allergen evidence. Sample latency includes a cold model load on the first vector query and a first graph/MCP query on the first graph sample. It cannot establish a speed advantage. |
| NeMo Guardrails | The actual NeMo 0.25 SDK loaded the Colang input/output rails and passed benign input/output plus adversarial input/output checks with deterministic actions. A supplied fake chat model avoided external inference in this test. The app can opt in around Groq generation. Its existing deterministic allergy checks remain in the graph. The rails are lexical and partial. They give no guarantee against general jailbreaks, unsafe advice or mislabeled ingredients. |
| Ollama | Loopback-only provider adapter requests schema-constrained streaming for both routing and answers. It validates complete JSON, exposes first content and uses the server's own evaluation duration for throughput. Protocol and rejection behavior were tested with a simulated HTTP response. Ollama and its model were absent on this machine, so no local inference, VRAM, throughput or comparative quality measurements are claimed. |

[Graph comparison](../results/final_v2/graph_evidence.json) · [NeMo check API](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages) · [Ollama chat API](https://docs.ollama.com/api/chat)

For Neo4j, install Java 17 and a compatible Neo4j Community 5.26 release. Start its local server, set the three connection values in the ignored `.env` and give the test app its own database instance. Use the same settings for the MCP server and Streamlit. The Neo4j driver is optional.

```powershell
.\.venv\Scripts\python -m pip install "neo4j>=5.26,<6"
# .env keys are FLAVOR_NEO4J_URI, FLAVOR_NEO4J_USER, FLAVOR_NEO4J_PASSWORD
.\.venv\Scripts\python -m flavor_data.neo4j_graph
.\.venv\Scripts\python -m mcp_server.server
# In a second terminal after startup
.\.venv\Scripts\python -m evaluation.graph_evidence
```

Prompt `Graph substitutions for Chapati without gluten` to inspect the rejected replacement path. The graph reports conflicts and label-dependent products. It has no evidence to declare a product personally safe. To try NeMo without changing the benchmark environment, create a separate environment and select the NeMo option in the app.

```powershell
py -3.13 -m venv .venv-nemo
.\.venv-nemo\Scripts\python -m pip install -r requirements.txt -r requirements-extensions.txt
$env:FLAVOR_TEST_NEMO = '1'
.\.venv-nemo\Scripts\python -m unittest discover -s tests -p test_extensions.py
.\.venv-nemo\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

For a local inference demonstration, install Ollama and fetch the small quantized model below. Select Ollama in the app. Use `FLAVOR_OLLAMA_MODEL` to change the model and `FLAVOR_OLLAMA_URL` to change the loopback address. Start MCP and keep the embedding and reranking weights cached for an offline session. The 4 GB RTX 3050 warrants a small model and a bounded context. Verify model load, GPU allocation and quality before using local inference in the defense.

```powershell
winget install -e --id Ollama.Ollama
ollama pull qwen2.5:0.5b
$env:FLAVOR_OLLAMA_MODEL = 'qwen2.5:0.5b'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

## Final engineering handoff

The controlled benchmark is complete with **120/120** scores. The final resume preserved the archived fingerprint, all 40 answers and the 107 previously recorded scores. A rolling token budget paced requests below Groq's 8,000 TPM allowance and the resume transport supports bounded retries for temporary limits. Across ten matched questions, section reranking raised precision by 0.050, lowered recall and faithfulness by 0.050 each, and increased mean retrieval from 21.6 ms to 349.3 ms. Section-vector stays the demo default. [Final score tables and paired deltas](../results/controlled/FINDINGS.md)

### Task-specific models

```mermaid
flowchart LR
    UI[Streamlit chat] --> Session[Session checkpoint]
    Session --> Plan[LangGraph planning and safety checks]
    Plan --> Router[Configured routing model]
    Plan --> Tools[HTTP MCP deterministic tools]
    Router --> Search[Chroma vector search and optional reranker]
    Plan --> Search
    Search --> Writer[Configured grounded answer model]
    Tools --> Neo[Optional Neo4j evidence]
    Writer --> Validate[Schema, citations and optional NeMo rails]
    Validate --> UI
    Tools --> UI
```

`agent/model_config.py` resolves router and answerer independently. Each role accepts `groq:<model>` or `ollama:<model>`. The original strict GPT-OSS routing contract and streaming answerer remain the app defaults. Groq JSON-mode routing for ALLaM is parsed and validated against the same Pydantic decision schema. A fallback from a rejected structured stream uses the same model if it supports strict schema mode. Graph checks, deterministic MCP arithmetic and the Ragas judge each remain independent. Successful HTTP completion and successful application-level schema validation are different observations.

The authenticated Groq catalog listed `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `allam-2-7b` and `qwen/qwen3.8-27b`. This credential's catalog lacked Llama 3.1 8B, Gemma and DeepSeek chat models. ALLaM is the light English/Arabic JSON Object Mode routing candidate. Qwen 3.8 27B is the alternate writer candidate. GPT-OSS 120B retains its original judging role. Published limits vary by account and model. The probe did not infer an account's allowance from the public rate-limit table. [Groq supported models](https://console.groq.com/docs/models) · [ALLaM model card](https://console.groq.com/docs/model/allam-2-7b)

| Router / writer | Matched routes | Validated cited generations | Median final turn | Measured first content |
|---|---:|---:|---:|---:|
| GPT-OSS 20B / GPT-OSS 20B | 8/8 | 2 | 387.2 ms | 802.7 ms median, n=2 |
| ALLaM 7B / GPT-OSS 20B | 6/8 | 1 | 191.6 ms | 899.7 ms, n=1 |
| ALLaM 7B / Qwen 3.8 27B | 0/2 of 8 planned | 0 | 256.3 ms | Unavailable |
| Qwen writer probe on the deterministic Mint Raita route | 1/1 | 1 | 3,796.2 ms, cold index | 561.7 ms |

ALLaM's two router HTTP calls in the completed specialized run took a median 287.2 ms and failed Pydantic parsing. GPT-OSS's two router calls took a median 537.4 ms and selected valid actions. The specialized run's lower turn median includes cheap failures and fewer generations. The alternate run reached one parse failure and one 429 before its writer was called. The isolated Qwen probe preserved the 1 g cumin substitution and steps to skip. The fixed reference-fragment checks are diagnostic and neither entailment judges nor comprehensive answer-quality scores. The measured samples support keeping GPT-OSS 20B on both roles. [Model comparison and figure](../results/model_specialization/summary.csv) · [Qwen probe](../results/model_generation_probe/cases.csv)

The separate v2 embedding experiment built isolated Chroma indexes for BGE-small and all-MiniLM-L6-v2. Each achieved 1.000 recipe Recall@4 and MRR on ten mostly named dishes with section chunking. Recipe Recall@4 is the fraction of all expected recipe IDs found, whereas Hit@4 checks whether at least one appears. MiniLM reduced mean warm vector search from 26.66 to 15.42 ms. The two independent cold builds took 13.15 s and 10.29 s respectively. Reranking added about 316 ms with BGE and 350 ms with MiniLM. Process RSS was unavailable for these two runs. Keep BGE so deployment matches the higher-quality v1 evidence base. A faster retrieval result with saturated recipe rank offers little evidence about semantic or claim coverage. [BGE evidence](../results/embedding_bge/evidence.json) · [MiniLM evidence](../results/embedding_minilm/evidence.json)

### Reproduction on team hardware

Select **Custom** in Streamlit or set `FLAVOR_ROUTER_MODEL` and `FLAVOR_ANSWERER_MODEL` to role specifications. For Ollama presets set `FLAVOR_OLLAMA_ROUTER` and `FLAVOR_OLLAMA_ANSWERER` to local model tags. `FLAVOR_OLLAMA_CONTEXT` defaults to 4,096, `FLAVOR_OLLAMA_MAX_TOKENS` to 512, temperature to zero and `FLAVOR_OLLAMA_KEEP_ALIVE` to five minutes. Enable `FLAVOR_OFFLINE=1` to reject cloud model specs and non-loopback MCP and Neo4j endpoints. Start Ollama with cloud features disabled and set `HF_HUB_OFFLINE=1` once the embedding models are cached. Run MCP with the same offline and cache flags. The UI can use local rules without any inference provider.

On the 4 GB RTX 3050, try `qwen3.5:2b` at a short context and run one local model for both roles before trying a split. Its published download is about 2.7–3.1 GB. Runtime memory and KV cache consume additional space. `qwen2.5:0.5b` is a connectivity baseline. `llama3.2:3b` is a separate lightweight comparison candidate. Qwen 3.5 4B is likely to require tighter context or CPU offload on 4 GB. Try Qwen 3.5 9B or GPT-OSS 20B only after confirming Tom's VRAM and RAM. Consult the current tags for quantization and sizes. Qwen, Llama, Gemma and DeepSeek have different instruction and reasoning behaviors. Availability alone gives no evidence that one follows the recipe schema better. [Ollama Qwen tags](https://ollama.com/library/qwen3.5/tags) · [Llama 3.2](https://ollama.com/library/llama3.2) · [GPT-OSS](https://ollama.com/library/gpt-oss)

```powershell
ollama pull qwen3.5:2b
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
# In a second terminal
$env:FLAVOR_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python -m evaluation.model_experiment --preset local --full --repeats 2 --output results/local_laptop
# Remove FLAVOR_OFFLINE from the cloud-comparison terminal before invoking Groq.
.\.venv\Scripts\python -m evaluation.model_experiment --preset baseline --full --repeats 2 --output results/cloud_laptop
```

Start the local benchmark after Ollama and MCP are reachable. A first versus later turn is only a cold/warm proxy. Record Ollama's per-call load duration, version, quantization and before/after `/api/ps` snapshots. Snapshot resident VRAM is not peak VRAM. A timed benchmark can add external GPU sampling using `nvidia-smi`; this run did not capture the peak. Install `psutil` in the benchmark interpreter for RAM and process RSS. Local preflight returned a connection error on this machine. No local inference measurements were produced.

In Windows Git Bash use the same commands with POSIX environment syntax and the Windows interpreter path.

```bash
py -3.13 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
export OMP_NUM_THREADS=4
.venv/Scripts/python.exe build_index.py
.venv/Scripts/python.exe -m mcp_server.server
# In another terminal, with the same cache and provider settings
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

For rubric evidence, present corpus curation and chunk boundaries under the 25% data criterion, the actual MCP discovery and calls under the 35% orchestration criterion, and archived paired Ragas results and diagnostic cases under the 20% evaluation criterion. Show measured first content and the inspector for the 10% UI/telemetry criterion. The remaining 10% requires transparent tool use, demonstrated individual understanding and team feedback. The local inference extension remains configuration-blocked, and the graph evidence supports recipe-scoped multi-hop allergen checks rather than transitive replacement claims. Human source and kitchen review, a clean independent install on teammate hardware, and the final PDF, slides and ZIP remain team tasks.

The preceding integration pass had **33 passing tests** with live MCP and Neo4j and the isolated NeMo install. The run covered protocol-level tool validation, provider selection, the offline network boundary and a NeMo output block inside a real LangGraph turn. A later suite verified version-owned graph replacement and all response-path validation. [Final validation and reproduction](FINAL_VALIDATION.md)
