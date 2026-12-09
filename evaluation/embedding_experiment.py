"""Compare alternate embedding checkpoints using isolated local Chroma data."""
import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from llama_index.core.utils import get_tokenizer

from flavor_data import index
from .reporting import ROOT, read_json, write_csv, write_json


def rss_mib():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1024**2, 1)
    except ImportError:
        return None


def run(model, strategy, output):
    if output.exists():
        raise ValueError("Choose a new results directory.")
    cases = [c for c in read_json(ROOT / "data/eval_cases.json") if c["expected_route"] == "retrieval"]
    store = index.CHROMA_DIR / "embedding_experiments" / uuid4().hex
    tokens = get_tokenizer()
    rows = []
    with patch.object(index, "EMBED_MODEL", model), patch.object(index, "CHROMA_DIR", store), patch.object(index, "_loaded", {}):
        memory_before = rss_mib()
        start = perf_counter()
        chunks = index.build_index(strategy)
        build_ms = round((perf_counter() - start) * 1000, 1)
        query = cases[0]["user_input"]
        index.retrieve(query, strategy=strategy)
        index.retrieve(query, strategy=strategy, rerank=True)
        for rerank in (False, True):
            for case in cases:
                timings = {}
                hits = index.retrieve(case["user_input"], strategy=strategy, rerank=rerank, timings=timings)
                expected = set(case["expected_recipe_ids"])
                present = [h["recipe_id"] for h in hits]
                rank = next((i for i, rid in enumerate(present, 1) if rid in expected), None)
                rows.append(dict(id=case["id"], rerank=rerank, hit_at_1=int(rank == 1), hit_at_4=int(rank is not None),
                                 recipe_recall_at_4=len(expected.intersection(present)) / len(expected),
                                 reciprocal_rank=1 / rank if rank else 0,
                                 context_tokens=sum(len(tokens(h["text"])) for h in hits),
                                 vector_ms=timings["vector search"], reranking_ms=timings.get("reranking"), hits=hits))
    fields = ("hit_at_1", "hit_at_4", "recipe_recall_at_4", "reciprocal_rank",
              "context_tokens", "vector_ms", "reranking_ms")
    summary = []
    for mode in (False, True):
        group = [r for r in rows if r["rerank"] == mode]
        summary.append({"model": model, "strategy": strategy, "rerank": mode, "queries": len(group),
                        **{key: mean(values) if (values := [r[key] for r in group if r[key] is not None]) else None
                           for key in fields}})
    write_json(output / "evidence.json", {"model": model, "strategy": strategy, "top_k": 4,
                                         "reranker": index.RERANK_MODEL, "build_ms": build_ms, "chunks": chunks,
                                         "process_rss_mib_before": memory_before, "process_rss_mib_after": rss_mib(),
                                         "cases": rows})
    write_csv(output / "summary.csv", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=index.EMBED_MODEL)
    parser.add_argument("--strategy", choices=index.STRATEGIES, default="section")
    parser.add_argument("--output", type=Path, required=True)
    settings = parser.parse_args()
    run(settings.model, settings.strategy, settings.output)
