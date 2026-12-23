# dot plot of the headline scores, one dot per training seed
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [("full", "Every pixel labelled"), ("selflabel", "One box,\nself-labelling"),
        ("lossmask", "One box,\nloss masked"), ("matched", "One box, cropped\nat test scale"),
        ("sparse", "One box, cropped\nat native scale")]
BOX_ARMS = [arm for arm, _ in ROWS[1:]]
INK, MUTED, GRID, DOT, SURFACE = "#191919", "#666666", "#e4e4e4", "#257de0", "#ffffff"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/corrected_rerun.json")
    parser.add_argument("--out", default="docs/headline.png")
    args = parser.parse_args()

    with open(args.results) as f:
        runs = json.load(f)["runs"]
    dice = {arm: {r["seed"]: r["dice"] for r in runs if r["arm"] == arm} for arm, _ in ROWS}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 4.0), facecolor=SURFACE)
    height = {arm: len(ROWS) - 1 - i for i, (arm, _) in enumerate(ROWS)}

    # the box arms use the same boxes for the same seed
    for seed in dice["sparse"]:
        ax.plot([dice[arm][seed] for arm in BOX_ARMS], [height[arm] for arm in BOX_ARMS],
                color="#b9b9b9", lw=1, zorder=1)

    for arm, _ in ROWS:
        scores = list(dice[arm].values())
        y, mean = height[arm], sum(scores) / len(scores)
        ax.scatter(scores, [y] * len(scores), s=64, color=DOT, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.plot([mean, mean], [y - 0.24, y + 0.24], color=INK, lw=2, zorder=4)
        # below the last row, the lines run through the space above it
        side, align = (-1, "top") if arm == "sparse" else (1, "bottom")
        ax.annotate(f"{mean:.3f}", (mean, y + side * 0.31), ha="center", va=align, color=INK, fontweight="bold",
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})

    ax.set_yticks([height[arm] for arm, _ in ROWS], [label for _, label in ROWS], color=INK)
    ax.set_ylim(-0.65, len(ROWS) - 0.35)
    ax.set_xlabel("Dice on the 18 test images", color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)


if __name__ == "__main__":
    main()
