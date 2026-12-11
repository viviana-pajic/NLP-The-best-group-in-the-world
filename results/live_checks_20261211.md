# Live integration checks · 11 December 2026

We ran the 33 previously skipped integration checks on revision `7615a636433cf911dc62bd3531b18560f857c3f2`. **32 passed, one failed, and none were skipped.** The selected checks took 32.79 seconds. [Machine-readable results](live_checks_20261211.json)

| Area | Passed | Failed |
| --- | ---: | ---: |
| FastMCP and retrieval | 27 | 0 |
| Neo4j | 2 | 0 |
| NeMo | 2 | 0 |
| Online recipe sources | 1 | 1 |

The run used Windows and Python 3.13 with built local retrieval indexes, HTTP FastMCP, a local Neo4j instance, and NeMo 0.25.0. The NeMo tests used a simulated model. General online recipe discovery was disabled by default, and the two live publisher checks enabled it for their own test cases. The temporary Neo4j test data and its ingestion markers were cleaned up.

## The Tavily test failure

Tavily verified the [BBC Good Food classic scone recipe](https://www.bbcgoodfood.com/recipes/classic-scones-jam-clotted-cream), and FastMCP scaled it from eight to sixteen servings. The follow-up using `self-raising flour` asked for clarification and called no conversion tool. On a separate live replay, using the full saved ingredient label, `self-raising flour plus more for dusting`, invoked `convert_units` and returned **0.7 kg** of measured flour. Extra flour for dusting remained unmeasured. The shorter name still needs to be handled, so the automated check remains a failure. [Live test](../tests/test_tavily.py#L131)

The separate standard test run recorded 93 passes and 33 skips. These integration checks also differ from the frozen Ragas study, which contains 40 saved answers and 120 scores, including 12 identical-input reuses. The Ragas study was not rerun here. [Frozen evaluation](controlled/FINDINGS.md)
