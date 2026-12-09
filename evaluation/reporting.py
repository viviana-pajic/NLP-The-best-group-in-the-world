"""Report available observations and within-question differences."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("context_precision", "context_recall", "faithfulness")
DIAGNOSTICS = ("hit_at_1", "hit_at_k", "reciprocal_rank", "context_tokens", "retrieval_ms",
               "generation_ms", "groq_calls", "prompt_tokens", "completion_tokens")
CONFIGS = list(product(("fixed", "section"), (False, True)))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            # Windows indexers can briefly hold the destination without delete sharing.
            if attempt == 5:
                raise
            sleep(0.05 * 2 ** attempt)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, directory):
    groups = {(s, r): {row["id"]: row for row in rows if (row["strategy"], row["rerank"]) == (s, r)}
              for s, r in CONFIGS}
    summary, deltas = [], []
    for (strategy, rerank), group in groups.items():
        for metric in (*METRICS, *DIAGNOSTICS):
            values = [r[metric] for r in group.values() if r.get(metric) is not None]
            summary.append(dict(strategy=strategy, rerank=rerank, metric=metric,
                                valid=len(values), cases=len(group), mean=mean(values) if values else None))
    comparisons = [((s, False), (s, True)) for s in ("fixed", "section")]
    comparisons.extend([(("fixed", r), ("section", r)) for r in (False, True)])
    for a, b in comparisons:
        for metric in (*METRICS, *DIAGNOSTICS):
            differences = [groups[b][i][metric] - groups[a][i][metric] for i in groups[a].keys() & groups[b].keys()
                           if all(groups[c][i].get(metric) is not None for c in (a, b))]
            deltas.append(dict(from_strategy=a[0], from_rerank=a[1], to_strategy=b[0], to_rerank=b[1],
                               metric=metric, valid_pairs=len(differences),
                               mean_paired_delta=mean(differences) if differences else None))
    columns = ("id", "strategy", "rerank", "user_input", "reference", "response", *METRICS, *DIAGNOSTICS, "errors")
    write_csv(directory / "per_question.csv", [{k: row.get(k) for k in columns} for row in rows])
    write_csv(directory / "summary.csv", summary)
    write_csv(directory / "paired_deltas.csv", deltas)
