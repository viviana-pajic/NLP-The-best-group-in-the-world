# Tavily external knowledge

Tavily Search is the primary configured provider for external recipe discovery and general culinary questions. The existing registered ramen workflow remains available. Brave is optional for general web evidence, and TheMealDB is the credential-free recipe discovery fallback. Local recipe records and source cards work without provider credentials.

A request for a named dish checks the saved recipes first. When no name matches and online lookup is enabled, the agent sends only the dish name to recipe discovery. A confirmed publisher recipe can be scaled and have its supported units converted in the same turn. Serving instructions and dietary details stay in the app.

## Setup

From the repository root, set `TAVILY_API_KEY` in the ignored local `.env` or the environment of the MCP process. Optionally configure `BRAVE_SEARCH_API_KEY`. Start `python -m mcp_server.server`, then enable `FLAVOR_EXTERNAL_RECIPES=1` in the app terminal before launching Streamlit. `python -m evaluation.preflight` shows credential availability without displaying its value. Set `FLAVOR_OFFLINE=1` in both terminals for an offline deployment.

- “Find an online recipe for classic scones with jam and clotted cream.” searches external publishers if the local catalog cannot establish an identity. If the yield, measurements and directions validate, the turn cites and remembers the recipe. “Scale it to 16 servings” uses the existing HTTP MCP scaler and the confirmed source without making a new external request.
- “Search online for blind baking pastry.” supplies relevant attributed excerpts to the configured model. The answerer cites the passages it actually used. A query without sufficient evidence receives a limitation or a sourced local answer where one is available.
- The inspector shows the selected provider, validation state, attempted operations, latency and cache hits. The chat cites the source and distinguishes external recipe and local reference evidence.

## Safety and credit controls

All provider traffic goes to fixed HTTPS API endpoints. Extract accepts only validated HTTPS publisher URLs returned by Search. The application rejects user-controlled fetch URLs, credentials or ports in destination URLs, traversal segments, query strings, and unexpected returned URLs. The publisher allowlist and relevance screen are prerequisites to extraction. Tavily performs retrieval from the publisher. The application does not open discovered pages directly.

The recipe parser requires an explicit, unambiguous serving count, a measured ingredient list and identifiable directions. Unmeasured extras are listed separately where recognized; material omissions or uncertain structure prevent confirmation. Instruction-like source text is rejected from the parsed recipe, and culinary model prompts treat excerpts as data. External recipes are not used to certify allergy suitability.

The transport uses basic Search and basic Extract, bounded results and response sizes, a 15-minute in-process cache, and a per-process request limit of 12 per minute. A 429 triggers a cooldown based on the provider's `Retry-After` when available. It does not automatically retry. The telemetry records reported credits rather than estimating them from the number of URLs. [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search) · [Tavily Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract) · [Rate limits](https://docs.tavily.com/documentation/rate-limits) · [Credits](https://docs.tavily.com/documentation/api-credits)

## Measured validation

Live Search returned relevant leads for British scones, Greek lemon potatoes and Japanese cucumber salad. Recipe extracts without sufficiently clear structure stayed unselected. The more specific British query validated the BBC Good Food card at eight servings. The subsequent MCP call scaled the batch to sixteen and raised measured flour from 350 g to 700 g. Search took 3,419.4 ms and Extract 734.0 ms on that cold request. Repeating the same query produced cache hits for both operations and reported zero credits. Streamlit displayed the provider, both cached operations and the citation. [Initial live discovery](../results/tavily_production_live.json) · [Validated recipe and cache](../results/tavily_production_refined.json) · [Streamlit evidence](../results/tavily_streamlit_live.json)

The blind-baking and bread-temperature questions produced model answers cited to approved publishers. The numerical bread guidance came from one sourdough recipe. The culinary reply now explicitly scopes such measurements to the cited recipe. Broth and dry-brining probes abstained after insufficient evidence. Contract tests cover missing credentials, provider rate limits and cooldown, malformed or ambiguous extraction, unsafe URLs and source text, and strict offline routing. [Blind-baking and broth](../results/tavily_production_refined.json) · [Bread temperature](../results/tavily_culinary_bread.json) · [Dry-brining abstention](../results/tavily_culinary_extra.json)

The full regression suite passed 83/83 in 55.048 seconds with zero skips, including the live Tavily discovery and scaling test. A subsequent focused run passed 7/7 and verified that the confirmed batch's 700 g flour converts to 0.7 kg through MCP. Both operations retain the source URL and scaling records no new provider attempts. The captured application probes reported 11 credits across ten uncached searches and four uncached extraction calls. That count excludes the exploratory API-format check. [Verification summary](../results/tavily_verification.json)

`FLAVOR_TEST_TAVILY=1` enables the live recipe discovery and scaling test against the updated MCP endpoint configured in `FLAVOR_MCP_URL`. Run only the contract tests without that flag to avoid external calls:

```powershell
python -m unittest discover -s tests -p test_tavily.py -v
```

## Final release behavior

Flavor Chef extracts the first two unique eligible recipe URLs in one Basic Extract call. If neither validates, it can attempt one further Basic Extract using the third unique URL from the same search. Transport failures stop that extraction sequence. The recipe still requires measured ingredients, usable instructions and one explicit yield before it can enter conversation memory. Plain section labels such as `Ingredients:` and `Method:` also qualify. The inspect panel distinguishes initial and corrective requests and shows the returned cache and credit information. [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search) · [Tavily Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract)
