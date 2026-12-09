"""Plot the measured model comparison without pooling incomplete configurations."""
import argparse
import csv
from pathlib import Path


def plot(directory):
    import matplotlib.pyplot as plt

    with (directory / "summary.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    labels = [r["preset"].title() for r in rows]
    attempted = [int(r["attempted"]) for r in rows]
    passed = [int(r["route_matches"]) for r in rows]
    observed = [int(r["first_content_observations"]) for r in rows]
    figure, (routes, streaming) = plt.subplots(1, 2, figsize=(9.4, 3.2))
    routes.barh(labels, attempted, color="#eae4da")
    routes.barh(labels, passed, color="#267872")
    for i, row in enumerate(rows):
        routes.text(attempted[i] + 0.1, i, f"{passed[i]}/{attempted[i]} of {row['planned']} planned", va="center")
    routes.set_xlim(0, max(attempted) + 3.1)
    routes.set_xlabel("Route matches / attempted")
    times = [float(r["median_first_content_ms"]) if r["median_first_content_ms"] else None for r in rows]
    for i, value in enumerate(times):
        if value is not None:
            streaming.barh(i, value, color="#a24936")
            streaming.text(value + 15, i, f"{value:.0f} ms (n={observed[i]})", va="center")
        else:
            streaming.text(0, i, "No stream measured", va="center")
    streaming.set_yticks(range(len(labels)), labels)
    streaming.set_xlabel("Median first model content (ms)")
    streaming.set_xlim(0, max((t for t in times if t is not None), default=0) + 220)
    for axis in (routes, streaming):
        axis.invert_yaxis()
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(directory / "comparison.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
