"""Optional report figure. Requires matplotlib in the plotting interpreter."""
import argparse
import csv
from pathlib import Path

from .reporting import CONFIGS, METRICS, ROOT


def plot(directory):
    import matplotlib.pyplot as plt

    with (directory / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = {(r["strategy"], r["rerank"] == "True", r["metric"]): r for r in csv.DictReader(file)}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    colors = ("#9e4439", "#257772")
    for index, (strategy, rerank) in enumerate(CONFIGS):
        name = f"{strategy.title()}{' + rerank' if rerank else ''}"
        counts = [summary[strategy, rerank, m]["valid"] for m in METRICS]
        name += " (n=" + "/".join(counts) + ")"
        for j, metric in enumerate(METRICS):
            row = summary[strategy, rerank, metric]
            if row["mean"]:
                axes[0].plot(float(row["mean"]), j + (index - 1.5) * 0.12, marker="s" if rerank else "o",
                             color=colors[index // 2], linestyle="none", label=name if j == 0 else None)
        latency = summary[strategy, rerank, "retrieval_ms"]
        if latency["mean"]:
            axes[1].barh(index, float(latency["mean"]), height=0.56, color=colors[index // 2],
                         alpha=1 if rerank else 0.55)
    axes[0].set_yticks(range(3), ["Context precision", "Context recall", "Faithfulness"])
    axes[0].set_xlim(0, 1.03)
    axes[0].set_xlabel("Mean valid Ragas score")
    axes[0].set_title("Evidence and answer quality")
    axes[0].legend(fontsize=8, loc="lower left", frameon=False)
    axes[1].set_yticks(range(4), ["Fixed", "Fixed + rerank", "Section", "Section + rerank"])
    axes[1].set_xlabel("Mean retrieval time (ms)")
    axes[1].set_title("Local retrieval cost")
    for axis in axes:
        axis.invert_yaxis()
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(directory / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/controlled")
    plot(parser.parse_args().directory)
