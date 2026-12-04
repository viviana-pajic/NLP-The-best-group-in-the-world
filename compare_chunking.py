"""Chunking experiment: fixed-size chunks vs one chunk per recipe section.

Uses the questions in data/eval_cases.json that should be answered by retrieval
(expected_route == "retrieval"). No LLM is needed, so it is fast and free.
Ragas is run on the same questions afterwards for the full pipeline.

For every setup it measures:
  hit@1       the top chunk comes from the correct recipe
  recall@k    at least one of the top-k chunks comes from the correct recipe
  MRR         mean reciprocal rank of the first correct chunk (1.0 = always first)
  ctx_tokens  average tokens in the top-k chunks = what the LLM has to read (cost / latency)

    python compare_chunking.py
    python compare_chunking.py --top-k 3 --sizes 64 128 256 --show-misses
"""
import argparse
import csv
import json
from pathlib import Path

from llama_index.core.utils import get_tokenizer

import flavor_data.index as index
from flavor_data.index import build_index, retrieve

ROOT = Path(__file__).resolve().parent
count_tokens = get_tokenizer()


def rebuild(strategy: str, chunk_size: int | None = None) -> int:
    """Rebuild one collection. For "fixed", use the given chunk size."""
    if chunk_size is not None:
        index.FIXED_CHUNK_SIZE = chunk_size
    index._loaded.pop(strategy, None)  # forget the old index so retrieve() loads the new one
    return build_index(strategy)


def evaluate(cases: list[dict], strategy: str, top_k: int, label: str, show_misses: bool):
    hit1 = recall = mrr = tokens = 0
    rows = []
    for case in cases:
        hits = retrieve(case["user_input"], strategy=strategy, top_k=top_k)
        found = [h["recipe_id"] for h in hits]
        rank = next((i + 1 for i, r in enumerate(found) if r in case["expected_recipe_ids"]), None)
        ctx = sum(len(count_tokens(h["text"])) for h in hits)

        hit1 += rank == 1
        recall += rank is not None
        mrr += 1 / rank if rank else 0
        tokens += ctx
        rows.append({"setup": label, "case": case["id"], "question": case["user_input"],
                     "rank_of_correct_recipe": rank or "not found", "context_tokens": ctx,
                     "retrieved": " | ".join(f"{h['recipe_id']} [{h['section']}] {h['score']}" for h in hits)})
        if show_misses and rank != 1:
            print(f"  MISS ({label}) {case['id']}: {case['user_input']}")
            for h in hits:
                print(f"       {h['score']:.3f} {h['recipe_id']} [{h['section']}]")

    n = len(cases)
    summary = {"setup": label, "hit@1": hit1 / n, f"recall@{top_k}": recall / n,
               "MRR": mrr / n, "ctx_tokens": tokens / n}
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256],
                        help="fixed chunk sizes (tokens) to test")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    all_cases = json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))
    cases = [c for c in all_cases if c["expected_route"] == "retrieval" and c["expected_recipe_ids"]]
    print(f"{len(cases)} retrieval questions (of {len(all_cases)} eval cases), top_k={args.top_k}\n")

    default_size = index.FIXED_CHUNK_SIZE
    summaries, rows = [], []
    for size in args.sizes:
        n_chunks = rebuild("fixed", size)
        s, r = evaluate(cases, "fixed", args.top_k, f"fixed-{size} ({n_chunks} chunks)", args.show_misses)
        summaries.append(s); rows += r
    n_chunks = rebuild("section")
    s, r = evaluate(cases, "section", args.top_k, f"section ({n_chunks} chunks)", args.show_misses)
    summaries.append(s); rows += r

    rebuild("fixed", default_size)  # put the default index back for the app

    keys = list(summaries[0])
    print(f"\n{'setup':28s}" + "".join(f"{k:>12s}" for k in keys[1:]))
    for s in summaries:
        print(f"{s['setup']:28s}" + "".join(f"{s[k]:12.2f}" for k in keys[1:]))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for name, data in [("chunking_summary.csv", summaries), ("chunking_per_question.csv", rows)]:
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print("\nSaved results/chunking_summary.csv and results/chunking_per_question.csv")


if __name__ == "__main__":
    main()
