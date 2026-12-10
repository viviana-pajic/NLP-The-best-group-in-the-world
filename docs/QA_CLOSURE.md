# Production QA closure · 10 December 2026

The [final traceability register](QA_CLOSURE_REGISTER.csv) maps all 29 original defects and 19 additional architecture, interface, testing and release items to the production code, replay IDs and observed evidence. It retains partial and pending items. The 15-page report was reviewed through its manual test register, architecture and release gates.

## What the production replay found

The first replay passed 39 of 49 checks. Two failures were fixture errors: Chipa’s canonical yield is 20, and the fixture incorrectly expected 18 in two setup turns. The remaining eight failed checks exposed production issues or missing behaviors:

- With external lookup disabled, Groq handled the ramen request as a preparation question and reused the confirmed Chipa batch. The next implicit request scaled Chipa. The patched path searches locally, records the unresolved ramen reference, and requires a new selection before scaling. Verified external ramen remains scalable.
- A singular “dish” escaped filtered discovery. The application now handles it alongside “dishes” and “recipes.”
- Masoor Dal's ingredient list was numerically correct, but did not explain both finishing-fat options and their resulting oil totals. The response now derives both directly from the scaled ingredients.
- The raw-poultry refusal now gives a safe internal temperature, a thermometer check and a practical way to retain tenderness. [USDA thermometer guidance](https://ask.fsis.usda.gov/article/What-is-a-safe-internal-temperature-for-cooking-meat-and-poultry)
- An exact Karahi ingredient request fell through to generation during an MCP outage. It now returns the saved ingredient list and serving count without the MCP server or a model call.

**The final replay passed 51/51 checks.** All 49 corrected checks passed in both post-fix runs. The final run added a real pantry outage and subsequent retry with the saved pantry in the same session. It included the original prompts and follow-ups, unseen wording and values, both ramen modes and the original Groq model configuration. The outage used an unreachable endpoint and then a fresh HTTP MCP server on that same endpoint. The replay captures answers, identity, tool data and latency. [Before](../results/qa_closure_before.json) · [First corrected run](../results/qa_closure_after.json) · [Final production replay](../results/qa_closure_final.json)

## Additional verification

- **Actual NeMo.** The auxiliary replay ran the same four inputs with and without NeMo. Both configurations blocked the poultry and overnight stew requests and accepted scaling. Actual NeMo also blocked the out-of-domain programming request. The stored stage timings distinguish deterministic short-circuits from SDK calls. [Extension replay](../results/qa_closure_extensions.json)
- **Actual Neo4j.** HTTP graph responses confirmed gluten in both Chapati flour parts, milk in the Lassi alternative and the untouched dairy, the Karahi ghee conflict, and risotto stock label uncertainty. Four sampled MCP graph round trips ranged from 32.7 to 345.5 ms. [Extension replay](../results/qa_closure_extensions.json)
- **Retrieval and observability.** All four configurations surfaced the right recipe first for the exact Karahi probe. Section-vector missed the target recipe in the ambiguous Matar Pulao probe. Reranking restored it. The literal fact checks remain descriptive and count only the exact searched fragments. The inspector now adds per-tool round-trip timing and original-versus-adapted ingredient changes at a common serving count. [Extension replay](../results/qa_closure_extensions.json) · [Streamlit AppTest](../results/qa_closure_ui.json)
- **Retained evidence.** The real software-offline Ollama proof and frozen Ragas outputs remain available. No new Ragas judging was run. The report's broader retriever and model reliability claims keep their original sample sizes and constraints. [Ollama](../results/release_20261210_offline_proof.json) · [Frozen Ragas](../results/controlled/FINDINGS.md)

The full regression suite passed **71/71** in 31.836 seconds with zero skips. A focused production probe confirmed that the final milk-allergy response rejects ghee and suggests retaining the original vegetable oil. Streamlit AppTest exercised actual NeMo and live MCP. The initial app rendered in Chrome at 412 pixels with the chat input visible and no horizontal document overflow. [Ghee follow-up](../results/qa_closure_ghee.json) · [Browser measurements](../results/qa_closure_narrow.json) · [Screenshot](../results/qa_closure_narrow.png)

## Items that remain open

Chicken Karahi and Sweet Lassi still lack measured, independently checked dairy-free and vegan formulations. Source and product-label review, kitchen testing, and independent review of the 18 references remain open. The earlier spontaneous pantry outage's root cause is unknown. The external source registry covers Japanese shoyu ramen. Malicious source content is tested through local fixtures. The tested laptop ran in software-offline mode, with physical disconnection and a clean teammate install still unverified. The narrow browser check covered the initial page, and the long-answer and control checks ran through AppTest. Official slides and submission packaging remain team deliverables.

With the required services running, from the repository root:

```powershell
.\.venv\Scripts\python -m evaluation.qa_closure --cloud --output results/qa_closure_reproduction.json
```

The replay starts and stops its own loopback MCP child process for the outage scenario. The main MCP server, Neo4j, NeMo overlay and authorized Groq configuration must already be available. The publisher fallback is opt-in inside the replay.
