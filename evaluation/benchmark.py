"""Paired retrieval/generation benchmark. Run as python -m evaluation.benchmark."""
import argparse
import asyncio
import hashlib
import math
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from langchain_core.runnables import RunnableLambda
from llama_index.core.utils import get_tokenizer

from agent.answering import create_groq_answerer
from agent.routing import GROQ_MODEL, create_groq_model
from agent.telemetry import GroqUsage
from flavor_data import index
from flavor_data.recipes import load_recipes
from .reporting import CONFIGS, METRICS, ROOT, read_json, summarize, write_json


def settings(args):
    digest = hashlib.sha256()
    paths = sorted((ROOT / "data").rglob("*.json")) + [
        ROOT / s for s in ("flavor_data/index.py", "flavor_data/recipes.py", "agent/answering.py",
                           "agent/routing.py", "evaluation/benchmark.py")]
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return dict(input_code_sha256=digest.hexdigest(), top_k=args.top_k, generation_model=GROQ_MODEL,
                judge_model=args.judge, judge_endpoint="https://api.groq.com/openai/v1",
                temperature=0, judge_max_tokens=4096, judge_top_p=1, judge_mode="JSON",
                embed=index.EMBED_MODEL, reranker=index.RERANK_MODEL, candidate_pool=index.RERANK_CANDIDATES,
                fixed_tokens=index.FIXED_CHUNK_SIZE, overlap=index.FIXED_OVERLAP,
                versions={p: version(p) for p in ("ragas", "chromadb", "llama-index-core", "sentence-transformers",
                                                   "langchain-groq", "instructor", "openai")})


def verify_indexes():
    """Reject missing, stale or partial collections before computing any scores."""
    import chromadb
    client = chromadb.PersistentClient(path=str(index.CHROMA_DIR))
    recipes = load_recipes()
    for strategy in index.STRATEGIES:
        expected = {node.node_id: node.text for node in index.make_chunks(recipes, strategy)}
        actual = client.get_collection("recipes_" + strategy).get(include=["documents"])
        if dict(zip(actual["ids"], actual["documents"])) != expected:
            raise ValueError(f"{strategy} collection differs from the corpus. Run python build_index.py.")


def retrieval_record(case, hits, ms, count_tokens):
    ids = case["expected_recipe_ids"]
    rank = next((i for i, hit in enumerate(hits, 1) if hit["recipe_id"] in ids), None)
    contexts = [hit["text"] for hit in hits]
    return dict(hits=hits, retrieved_contexts=contexts, hit_at_1=int(rank == 1), hit_at_k=int(rank is not None),
                reciprocal_rank=1 / rank if rank else 0, context_tokens=sum(len(count_tokens(c)) for c in contexts),
                retrieval_ms=round(ms, 2))


def metric_input(row, name):
    payload = dict(user_input=row["user_input"], retrieved_contexts=row["retrieved_contexts"])
    if name == "faithfulness":
        payload["response"] = row["response"]
    else:
        payload["reference"] = row["reference"]
    return payload


def judge_metrics(client, model):
    from instructor import Mode
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness
    judge = llm_factory(model, client=client, adapter="instructor", mode=Mode.JSON,
                        temperature=0, top_p=1, max_tokens=4096)
    return dict(zip(METRICS, (m(llm=judge) for m in (ContextPrecision, ContextRecall, Faithfulness))))


async def generate(row, answerer):
    usage = GroqUsage()
    async def invoke(inputs):
        return await answerer(inputs["user_input"], inputs["hits"])

    start = perf_counter()
    try:
        answer = await RunnableLambda(invoke).ainvoke(row, config={"callbacks": [usage]})
        row["source_ids"] = answer.source_ids
        if not (answer.answer and answer.answer.strip() and answer.source_ids and
                all(1 <= i <= len(row["hits"]) for i in answer.source_ids)):
            row["generation_status"] = "abstained_or_invalid_evidence"
            row["response"] = None
        else:
            row.update(response=answer.answer.strip(), generation_status="answered")
    finally:
        elapsed = (perf_counter() - start) * 1000
        row.update(generation_ms=round(elapsed, 2), **{k: v for k, v in usage.for_turn(elapsed).items()
                   if k in ("groq_calls", "prompt_tokens", "completion_tokens")})


async def run(args):
    from openai import AsyncOpenAI
    config = settings(args)
    directory = args.output
    config_path = directory / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Inputs or settings changed. Choose a new --output directory.")
    verify_indexes()
    write_json(config_path, config)
    key = os.getenv("GROQ_API_KEY") or dotenv_values(ROOT / ".env").get("GROQ_API_KEY")
    client = AsyncOpenAI(api_key=key, base_url=config["judge_endpoint"], max_retries=2, timeout=45) if key else None
    scorers = judge_metrics(client, args.judge) if client else {}
    answerer = create_groq_answerer(create_groq_model()) if key else None
    cases = [c for c in read_json(ROOT / "data/eval_cases.json") if c["expected_route"] == "retrieval"]
    count = get_tokenizer()
    rows = []
    try:
        for strategy, rerank in CONFIGS:
            index.retrieve(cases[0]["user_input"], strategy=strategy, top_k=args.top_k, rerank=rerank)
            for case in cases:
                path = directory / "cases" / f"{strategy}-{int(rerank)}-{case['id']}.json"
                row = read_json(path) if path.exists() else dict(case, strategy=strategy, rerank=rerank, errors={})
                if "hits" not in row:
                    start = perf_counter()
                    hits = index.retrieve(case["user_input"], strategy=strategy, top_k=args.top_k, rerank=rerank)
                    row.update(retrieval_record(case, hits, (perf_counter() - start) * 1000, count))
                    write_json(path, row)
                if "generation_status" not in row:
                    if answerer and row["hits"]:
                        try:
                            await generate(row, answerer)
                            row["errors"].pop("generation", None)
                        except Exception as exc:
                            row["errors"]["generation"] = type(exc).__name__
                    else:
                        row["errors"]["generation"] = "credential unavailable" if not key else "empty retrieval"
                    write_json(path, row)
                for name in METRICS:
                    if row.get(name) is not None:
                        continue
                    if not scorers or not row["hits"] or (name == "faithfulness" and not row.get("response")):
                        row["errors"][name] = ("credential unavailable" if not scorers else
                                               "no contexts" if not row["hits"] else "no supported generated answer")
                    else:
                        try:
                            result = await scorers[name].ascore(**metric_input(row, name))
                            value = float(result.value)
                            if not math.isfinite(value) or not 0 <= value <= 1:
                                raise ValueError("Undefined score")
                            row[name] = value
                            row["errors"].pop(name, None)
                        except Exception as exc:
                            row["errors"][name] = type(exc).__name__
                        if args.pause:
                            await asyncio.sleep(args.pause)
                    write_json(path, row)
                rows.append(row)
    finally:
        if client:
            await client.close()
        summarize(rows, directory)
    print(f"{len(rows)} paired-design rows in {directory}. Valid judgments: "
          + ", ".join(f"{m}={sum(r.get(m) is not None for r in rows)}" for m in METRICS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--judge", default="openai/gpt-oss-120b")
    parser.add_argument("--pause", type=float, default=1, help="Seconds between judgments.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled")
    args = parser.parse_args()
    if args.top_k < 1 or args.pause < 0:
        parser.error("Use positive top-k and a nonnegative pause.")
    asyncio.run(run(args))
