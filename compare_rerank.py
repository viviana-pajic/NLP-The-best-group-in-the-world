"""Re-ranking experiment: vector search alone vs vector search + cross-encoder reranker.

Uses the questions in data/eval_cases.json that should be answered by retrieval
(expected_route == "retrieval"), on the current index (run build_index.py first).
No LLM is needed. The Ragas delta (what the brief asks for) is measured afterwards
by running the Ragas script with rerank=False and rerank=True.

For every setup it measures:
  hit@1       the top chunk comes from the correct recipe
  MRR         mean reciprocal rank of the first correct chunk (1.0 = always first)
  ctx_tokens  average tokens in the top-k chunks = what the LLM has to read
  ms          average search time per question (the cost of the reranker)

    python compare_rerank.py
    python compare_rerank.py --top-k 3 --show-top
"""
import argparse
import csv
import json
import time
from pathlib import Path

from llama_index.core.utils import get_tokenizer

from flavor_data.index import retrieve

ROOT = Path(__file__).resolve().parent
count_tokens = get_tokenizer()
SETUPS = [("section", False), ("section", True), ("fixed", False), ("fixed", True)]


def evaluate(cases, strategy, rerank, top_k, show_top):
    label = f"{strategy} + reranker" if rerank else f"{strategy}"
    retrieve(cases[0]["user_input"], strategy=strategy, top_k=top_k, rerank=rerank)  # warm-up: load models first
    hit1 = mrr = tokens = ms = 0
    rows = []
    for case in cases:
        start = time.perf_counter()
        hits = retrieve(case["user_input"], strategy=strategy, top_k=top_k, rerank=rerank)
        elapsed = (time.perf_counter() - start) * 1000
        found = [h["recipe_id"] for h in hits]
        rank = next((i + 1 for i, r in enumerate(found) if r in case["expected_recipe_ids"]), None)
        ctx = sum(len(count_tokens(h["text"])) for h in hits)

        hit1 += rank == 1
        mrr += 1 / rank if rank else 0
        tokens += ctx
        ms += elapsed
        top = f"{hits[0]['recipe_id']} [{hits[0]['section']}]" if hits else "-"
        rows.append({"setup": label, "case": case["id"], "question": case["user_input"],
                     "rank_of_correct_recipe": rank or "not found", "top_chunk": top,
                     "context_tokens": ctx, "ms": round(elapsed),
                     "retrieved": " | ".join(f"{h['recipe_id']} [{h['section']}] {h['score']}" for h in hits)})
        if show_top:
            print(f"  {label:20s} {case['id']}: top = {top}")

    n = len(cases)
    return {"setup": label, "hit@1": hit1 / n, "MRR": mrr / n,
            "ctx_tokens": tokens / n, "ms": ms / n}, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--show-top", action="store_true", help="print the top chunk per question")
    args = parser.parse_args()

    all_cases = json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))
    cases = [c for c in all_cases if c["expected_route"] == "retrieval" and c["expected_recipe_ids"]]
    print(f"{len(cases)} retrieval questions (of {len(all_cases)} eval cases), top_k={args.top_k}")
    print("The first run with the reranker downloads its model (~90 MB) once.\n")

    summaries, rows = [], []
    for strategy, rerank in SETUPS:
        s, r = evaluate(cases, strategy, rerank, args.top_k, args.show_top)
        summaries.append(s); rows += r

    print(f"\n{'setup':22s}{'hit@1':>8s}{'MRR':>8s}{'ctx_tokens':>12s}{'ms':>8s}")
    for s in summaries:
        print(f"{s['setup']:22s}{s['hit@1']:8.2f}{s['MRR']:8.2f}{s['ctx_tokens']:12.1f}{s['ms']:8.0f}")

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for name, data in [("rerank_summary.csv", summaries), ("rerank_per_question.csv", rows)]:
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print("\nSaved results/rerank_summary.csv and results/rerank_per_question.csv")


if __name__ == "__main__":
    main()
