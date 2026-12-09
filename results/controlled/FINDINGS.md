# Flavor Chef experimental results · Complete

The controlled run has 40 saved question/configuration records and 120/120 available Ragas scores. 12 scores reuse a previous judgment of identical metric inputs under the same run configuration. Each reuse names the original case file. Unavailable scores are excluded from means.

Generator: `openai/gpt-oss-20b`. Judge: `openai/gpt-oss-120b`. Each condition returns up to 4 passages for each of ten frozen questions.

| Chunking | Rerank | Context precision (n) | Context recall (n) | Faithfulness (n) | Retrieval ms | Context tokens |
|---|---|---:|---:|---:|---:|---:|
| Fixed | No | 0.858 (10) | 0.867 (10) | 1.000 (10) | 20.5 | 392.6 |
| Fixed | Yes | 0.958 (10) | 0.933 (10) | 0.975 (10) | 223.8 | 401.6 |
| Section | No | 0.906 (10) | 1.000 (10) | 1.000 (10) | 21.6 | 326.9 |
| Section | Yes | 0.956 (10) | 0.950 (10) | 0.950 (10) | 349.3 | 332.8 |

## Within-question changes

Each difference is computed on questions with observations in both conditions. Parentheses give the number of matched pairs. When a group is incomplete, the matched subset can be unrepresentative.

| Change | Precision delta | Recall delta | Faithfulness delta |
|---|---:|---:|---:|
| Add reranking to fixed | +0.100 (10) | +0.067 (10) | -0.025 (10) |
| Add reranking to sections | +0.050 (10) | -0.050 (10) | -0.050 (10) |
| Use sections, vector only | +0.047 (10) | +0.133 (10) | +0.000 (10) |
| Use sections, reranked | -0.003 (10) | +0.017 (10) | -0.025 (10) |

![Quality and local retrieval cost](comparison.png)

See the [integration and defense notes](../../docs/INTEGRATION.md) for diagnostic cases, agent outcomes, timing limitations and the submission decision based on the December run.
