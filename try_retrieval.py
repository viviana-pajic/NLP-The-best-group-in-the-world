"""Ask a question and see which chunks come back. Run after build_index.py.

    python try_retrieval.py
    python try_retrieval.py "Which allergens are in the risotto?"
"""
import json
import sys
from pathlib import Path

from flavor_data import retrieve

question = sys.argv[1] if len(sys.argv) > 1 else "Can I make grah with canned beans?"
print(f"Question: {question}\n")

for strategy in ["fixed", "section"]:
    print(f"--- strategy: {strategy} ---")
    for hit in retrieve(question, strategy=strategy, top_k=3):
        print(f"{hit['score']:.3f}  {hit['title']}  [{hit['section']}]")
        print("       " + hit["text"][:90].replace("\n", " ") + "...")
    print()

print("--- with filters: vegetarian, max 45 min ---")
for hit in retrieve("dinner idea", diet=["vegetarian"], max_time=45, top_k=3):
    print(f"{hit['score']:.3f}  {hit['title']}  [{hit['section']}]")

# Example of the exact output the agent, UI and evaluation receive
example = Path("docs/example_retrieve_output.json")
example.parent.mkdir(exist_ok=True)
example.write_text(json.dumps(retrieve(question, top_k=2), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nExample output saved to {example}")
