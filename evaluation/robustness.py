"""Frozen v3 robustness comparison, independent of the historical Ragas run."""
import argparse
import hashlib
from functools import partial
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from llama_index.core.utils import get_tokenizer

from flavor_data import index
from .reporting import ROOT, read_json, write_csv, write_json

ANNOTATIONS = Path(__file__).with_name("robustness_cases.json")
MODELS = {"bge": ("BAAI/bge-small-en-v1.5", 384), "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 384)}


def evaluate_case(case, hits, pool, timings, tokenize):
    relevant = set(case["recipes"])
    ids = [hit["recipe_id"] for hit in hits]
    rank = next((i for i, rid in enumerate(ids, 1) if rid in relevant), None)
    passages = [hit["text"] for hit in hits if hit["recipe_id"] in relevant]
    coverage = {term: any(re.search(term, p, re.I) for p in passages) for term in case["facts"]}
    eligible = bool(relevant)
    if not eligible:
        diagnosis = "negative fixture; vector similarity cannot establish absence"
    elif rank is None:
        diagnosis = "candidate miss" if not relevant.intersection({h["recipe_id"] for h in pool}) else "top-four recipe miss"
    elif not all(coverage.values()):
        from flavor_data.recipes import get_recipe, recipe_text
        source = [recipe_text(get_recipe(recipe_id)) for recipe_id in case["recipes"]]
        missing = [term for term, hit in coverage.items() if not hit]
        pool_text = [h["text"] for h in pool if h["recipe_id"] in relevant]
        diagnosis = ("missing labelled facts even in complete candidate recipes" if any(
            not any(re.search(term, full, re.I) for full in source) for term in missing
        ) else "ranked out supporting facts" if all(
            any(re.search(term, text, re.I) for text in pool_text) for term in missing
        ) else "candidate pool lacks supporting facts")
    else:
        diagnosis = "all annotated facts present"
    return dict(id=case["id"], question=case["question"], hit_at_1=int(rank == 1) if eligible else None,
                recipe_recall_at_4=len(relevant.intersection(ids)) / len(relevant) if eligible else None,
                reciprocal_rank=1 / rank if rank else 0 if eligible else None,
                fact_coverage=sum(coverage.values()) / len(coverage) if coverage else None,
                any_answer_passage=int(any(coverage.values())) if coverage else None,
                complete_evidence=int(all(coverage.values())) if coverage else None,
                context_tokens=sum(len(tokenize(h["text"])) for h in hits), retrieval_ms=sum(timings.values()),
                timing_components=timings, diagnosis=diagnosis, facts_found=coverage, hits=hits,
                candidate_ids=[(h["recipe_id"], h["section"]) for h in pool])


def run(output):
    if output.exists():
        raise ValueError("Choose a fresh output directory.")
    data = read_json(ANNOTATIONS)
    cases = data["queries"]
    recipes = index.load_recipes()
    if len({c["id"] for c in cases}) != len(cases) or any(set(c["recipes"]) - {r["id"] for r in recipes} for c in cases):
        raise ValueError("Invalid frozen annotation IDs.")
    base = index.CHROMA_DIR / "robustness" / uuid4().hex
    tokenize = get_tokenizer()
    digest = hashlib.sha256()
    for path in sorted((ROOT / "data").rglob("*.json")):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    write_json(output / "config.json", {"annotations_sha256": hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest(),
                                        "production_data_sha256": digest.hexdigest(), "models": MODELS,
                                        "top_k": 4, "rerank_pool": 10, "reranker": index.RERANK_MODEL,
                                        "annotation_note": data["annotation"]})
    summaries = []
    for model_key, layouts in (("bge", ("section", "fixed", "newline")), ("minilm", ("section",))):
        model, _ = MODELS[model_key]
        for layout in layouts:
            strategy = "fixed" if layout == "newline" else layout
            splitter = partial(index.SentenceSplitter, paragraph_separator="\n") if layout == "newline" else index.SentenceSplitter
            modes = (False, True) if layout == "section" else (False,)
            with patch.object(index, "EMBED_MODEL", model), patch.object(index, "CHROMA_DIR", base / model_key / layout), \
                 patch.object(index, "_loaded", {}), patch.object(index, "SentenceSplitter", splitter):
                nodes = index.make_chunks(recipes, strategy)
                sizes = [len(tokenize(n.text)) for n in nodes]
                started = perf_counter()
                index.build_index(strategy)
                build_ms = (perf_counter() - started) * 1000
                for rerank in modes:
                    index.retrieve(cases[0]["question"], strategy=strategy, rerank=rerank)
                    rows = []
                    for case in cases:
                        options = {"strategy": strategy, "diet": case.get("diet"), "max_time": case.get("max_time")}
                        timings = {}
                        hits = index.retrieve(case["question"], **options, rerank=rerank, timings=timings)
                        pool = index.retrieve(case["question"], **options, top_k=10)
                        rows.append(evaluate_case(case, hits, pool, timings, tokenize))
                    key = f"{model_key}-{layout}" + ("-rerank" if rerank else "")
                    write_json(output / (key + ".json"), rows)
                    metrics = ("hit_at_1", "recipe_recall_at_4", "reciprocal_rank", "fact_coverage", "any_answer_passage",
                               "complete_evidence", "context_tokens", "retrieval_ms")
                    summaries.append({"config": key, "positive_cases": sum(bool(c["recipes"]) for c in cases),
                                      "chunks": len(nodes), "build_ms": round(build_ms, 1), "min_chunk_tokens": min(sizes),
                                      "median_chunk_tokens": median(sizes), "max_chunk_tokens": max(sizes),
                                      "stored_tokens": sum(sizes), **{m: mean(r[m] for r in rows if r[m] is not None) for m in metrics}})
                    write_csv(output / "summary.csv", summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for result in run(parser.parse_args().output):
        print(result)
