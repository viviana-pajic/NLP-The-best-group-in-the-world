"""Render the contribution's report tables directly from saved case records."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from .reporting import CONFIGS, METRICS, ROOT, read_json


def signed_delta(before, after, metric):
    differences = [after[i][metric] - before[i][metric] for i in sorted(before.keys() & after.keys())
                   if before[i].get(metric) is not None and after[i].get(metric) is not None]
    return f"{mean(differences):+.3f} ({len(differences)})" if differences else "Unavailable (0)"


def render(directory):
    rows = [read_json(p) for p in sorted((directory / "cases").glob("*.json"))]
    groups = {(s, r): {x["id"]: x for x in rows if (x["strategy"], x["rerank"]) == (s, r)} for s, r in CONFIGS}
    count = sum(x.get(m) is not None for x in rows for m in METRICS)
    reused = sum(len(x.get("judgment_reused_from", {})) for x in rows)
    config = read_json(directory / "config.json")
    status = "Provisional" if count < 120 else "Complete"
    lines = [f"# Flavor Chef experimental results · {status}", "",
             f"The controlled run has {len(rows)} saved question/configuration records and {count}/120 available Ragas scores. "
             f"{reused} scores reuse a previous judgment of identical metric inputs under the same run configuration. "
             "Each reuse names the original case file. Unavailable scores are excluded from means.",
             "", f"Generator: `{config['generation_model']}`. Judge: `{config['judge_model']}`. "
             f"Each condition returns up to {config['top_k']} passages for each of ten frozen questions.",
             "", "| Chunking | Rerank | Context precision (n) | Context recall (n) | Faithfulness (n) | Retrieval ms | Context tokens |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s, r in CONFIGS:
        group = groups[s, r].values()
        entries = []
        for m in METRICS:
            vals = [row[m] for row in group if row.get(m) is not None]
            entries.append(f"{mean(vals):.3f} ({len(vals)})" if vals else "Unavailable (0)")
        for m in ("retrieval_ms", "context_tokens"):
            vals = [row[m] for row in group if row.get(m) is not None]
            entries.append(f"{mean(vals):.1f}" if vals else "Unavailable")
        lines.append("| " + " | ".join([s.title(), "Yes" if r else "No", *entries]) + " |")
    lines.extend(["", "## Within-question changes", "",
                  "Each difference is computed on questions with observations in both conditions. Parentheses give the number of matched pairs. "
                  "When a group is incomplete, the matched subset can be unrepresentative.",
                  "", "| Change | Precision delta | Recall delta | Faithfulness delta |",
                  "|---|---:|---:|---:|"])
    comparisons = [("Add reranking to fixed", ("fixed", False), ("fixed", True)),
                   ("Add reranking to sections", ("section", False), ("section", True)),
                   ("Use sections, vector only", ("fixed", False), ("section", False)),
                   ("Use sections, reranked", ("fixed", True), ("section", True))]
    for label, before, after in comparisons:
        values = [signed_delta(groups[before], groups[after], m) for m in METRICS]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines.extend(["", "![Quality and local retrieval cost](comparison.png)", "",
                  "See the [integration and defense notes](../../docs/INTEGRATION.md) for diagnostic cases, "
                  "agent outcomes, timing limitations and the submission decision based on the December run.", ""])
    path = directory / "FINDINGS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"{count}/120 available scores, {reused} identical-input reuses. Wrote {path}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/controlled")
    render(parser.parse_args().directory)
