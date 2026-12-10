"""Chunking, embeddings and the Chroma vector store.

Two chunking strategies, each stored in its own Chroma collection so they
can be compared later on the same evaluation questions:

  "fixed"   - the whole recipe as one text, split every FIXED_CHUNK_SIZE
              tokens with FIXED_OVERLAP tokens of overlap (baseline).
  "section" - one chunk per recipe section: overview, ingredients,
              steps, substitutions (structure-aware chunking).

Optional re-ranking (retrieve(..., rerank=True)): the vector search first
finds RERANK_CANDIDATES chunks (fast bi-encoder), then a cross-encoder reads
the question and each candidate together and re-orders them (slower, more
precise). Only the best top_k are returned.
"""
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from .recipes import DIETARY_TAGS, load_recipes, recipe_sections, recipe_text

CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small, free, runs locally
STRATEGIES = ["fixed", "section"]
FIXED_CHUNK_SIZE = 128   # our recipes are ~300 tokens, so 128 splits them into a few chunks
FIXED_OVERLAP = 20
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # cross-encoder, free, runs locally (~90 MB, downloaded once)
RERANK_CANDIDATES = 10                    # how many vector-search hits the reranker re-orders


def get_embed_model():
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)  # load the reranker model only once
def get_reranker():
    # top_n is set high on purpose: retrieve() keeps the best top_k itself
    return SentenceTransformerRerank(model=RERANK_MODEL, top_n=100)


def recipe_metadata(recipe: dict) -> dict:
    """Stored next to every chunk. Used for filters and shown in the UI.
    Chroma only accepts str/int/float, so each diet tag becomes a 0/1 field."""
    metadata = {
        "recipe_id": recipe["id"],
        "title": recipe["title"],
        "cuisine": recipe["cuisine"],
        "cooking_time_min": recipe["cooking_time_min"],
        "timing_has_unmeasured_prerequisite": int(bool(recipe.get("time_prerequisite"))),
        "calories_per_serving": recipe["calories_per_serving"],
    }
    for tag in DIETARY_TAGS:
        metadata["is_" + tag.replace("-", "_")] = 1 if tag in recipe["dietary_tags"] else 0
    return metadata


def make_chunks(recipes: list[dict], strategy: str) -> list[TextNode]:
    chunks = []
    for recipe in recipes:
        metadata = recipe_metadata(recipe)
        if strategy == "section":
            for section, text in recipe_sections(recipe).items():
                chunks.append(TextNode(id_=f"{recipe['id']}-{section}", text=text,
                                       metadata={**metadata, "section": section}))
        elif strategy == "fixed":
            splitter = SentenceSplitter(chunk_size=FIXED_CHUNK_SIZE, chunk_overlap=FIXED_OVERLAP)
            for n, text in enumerate(splitter.split_text(recipe_text(recipe))):
                chunks.append(TextNode(id_=f"{recipe['id']}-chunk{n}", text=text,
                                       metadata={**metadata, "section": f"chunk {n}"}))
        else:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
    # Only the text is embedded; metadata is used for filtering, not for similarity.
    for chunk in chunks:
        chunk.excluded_embed_metadata_keys = list(chunk.metadata)
        chunk.excluded_llm_metadata_keys = list(chunk.metadata)
    return chunks


def _chroma_collection(strategy: str, delete_old: bool = False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    name = f"recipes_{strategy}"
    if delete_old and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def build_index(strategy: str) -> int:
    """(Re)build one Chroma collection from all recipes. Returns the number of chunks."""
    chunks = make_chunks(load_recipes(), strategy)
    store = ChromaVectorStore(chroma_collection=_chroma_collection(strategy, delete_old=True))
    VectorStoreIndex(chunks, storage_context=StorageContext.from_defaults(vector_store=store),
                     embed_model=get_embed_model())
    return len(chunks)


_loaded = {}


def retrieve(question: str, strategy: str = "section", top_k: int = 4,
             diet: list[str] | None = None, max_time: int | None = None,
             rerank: bool = False, timings: dict | None = None, recipe_id: str | None = None) -> list[dict]:
    """Find the chunks most similar to the question.

    diet      e.g. ["vegan"]  -> only recipes with all these tags
    max_time  e.g. 30         -> only recipes with cooking_time_min <= 30
    rerank    True -> re-order the vector-search candidates with the cross-encoder

    Returns a list (best first) of:
      {"text", "score", "recipe_id", "title", "section", "strategy", "reranked"}
    "score" is the cosine similarity, or the reranker's relevance score (0-1) when rerank=True.
    """
    start = perf_counter()
    if strategy not in _loaded:
        store = ChromaVectorStore(chroma_collection=_chroma_collection(strategy))
        _loaded[strategy] = VectorStoreIndex.from_vector_store(store, embed_model=get_embed_model())

    filters = [MetadataFilter(key="is_" + d.replace("-", "_"), value=1) for d in (diet or [])]
    if recipe_id is not None:
        filters.append(MetadataFilter(key="recipe_id", value=recipe_id))
    if max_time is not None:
        filters.append(MetadataFilter(key="cooking_time_min", value=max_time, operator=FilterOperator.LTE))
        filters.append(MetadataFilter(key="timing_has_unmeasured_prerequisite", value=0))

    retriever = _loaded[strategy].as_retriever(
        similarity_top_k=max(top_k, RERANK_CANDIDATES) if rerank else top_k,
        filters=MetadataFilters(filters=filters) if filters else None)
    hits = retriever.retrieve(question)
    if timings is not None:
        timings["vector search"] = round((perf_counter() - start) * 1000, 1)
    if rerank and hits:
        start = perf_counter()
        hits = get_reranker().postprocess_nodes(hits, query_str=question)
        if timings is not None:
            timings["reranking"] = round((perf_counter() - start) * 1000, 1)
    return [
        {
            "text": hit.node.get_content(),
            "score": round(float(hit.score), 3),
            "recipe_id": hit.node.metadata["recipe_id"],
            "title": hit.node.metadata["title"],
            "section": hit.node.metadata["section"],
            "strategy": strategy,
            "reranked": rerank,
        }
        for hit in hits[:top_k]
    ]
