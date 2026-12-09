"""Check whether recipe facts survive splitting within the 128-token budget."""
from collections import Counter
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.utils import get_tokenizer

from flavor_data.index import FIXED_CHUNK_SIZE, FIXED_OVERLAP
from flavor_data.recipes import load_recipes, recipe_sections, recipe_text
from .reporting import ROOT, write_csv, write_json


def audit():
    tokenize = get_tokenizer()
    fixed = SentenceSplitter(chunk_size=FIXED_CHUNK_SIZE, chunk_overlap=FIXED_OVERLAP)
    line_first = SentenceSplitter(chunk_size=FIXED_CHUNK_SIZE, chunk_overlap=FIXED_OVERLAP,
                                  paragraph_separator="\n")
    totals, failures = {}, []
    for recipe in load_recipes():
        sections = recipe_sections(recipe)
        document = recipe_text(recipe)
        for label, chunks in (("fixed", fixed.split_text(document)), ("section", list(sections.values())),
                              ("fixed_line_first", line_first.split_text(document))):
            counts = totals.setdefault(label, Counter())
            counts["chunks"] += len(chunks)
            counts["stored_tokens"] += sum(len(tokenize(chunk)) for chunk in chunks)
            for section in ("ingredients", "steps", "substitutions"):
                for line in sections[section].splitlines()[1:]:
                    counts[f"{section}_total"] += 1
                    if any(line in chunk for chunk in chunks):
                        counts[f"{section}_intact"] += 1
                    else:
                        failures.append(dict(strategy=label, recipe_id=recipe["id"], section=section, fact=line))
    return [{"strategy": label, **counts} for label, counts in totals.items()], failures


if __name__ == "__main__":
    summary, failures = audit()
    write_csv(ROOT / "results/boundary_summary.csv", summary)
    write_json(ROOT / "results/boundary_fragments.json", failures)
    for row in summary:
        print(row)
