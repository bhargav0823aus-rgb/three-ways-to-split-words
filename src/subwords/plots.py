"""Draw how many pieces each method needs, and how it splits a few words."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
SHADES = ["#dbe8f8", "#fde8d7", "#dff1e5", "#ece3f4", "#fff3c4", "#e3e3e3"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
METHODS = [("bpe", "BPE", BLUE), ("wordpiece", "WordPiece", ORANGE), ("unigram", "Unigram", GREEN), ("wordpiece-ratio", "WordPiece, tutorial formula", GREY)]


def main():
    runs = {key: json.loads(Path(f"results/{key}.json").read_text(encoding="utf-8"))["sizes"] for key, _, _ in METHODS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), sharex=True)
    for ax, field, title in ((a, "pieces_per_word", "Pieces per word (lower is shorter text)"), (b, "kept_whole", "Share of words kept in one piece")):
        for key, name, colour in METHODS:
            sizes = [int(s) for s in runs[key]]
            ax.plot(sizes, [v[field] for v in runs[key].values()], marker="o", lw=2, color=colour, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
        ax.set(title=title, xlabel="Vocabulary size")
        ax.set_ylim(bottom=0)
    a.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=9)
    fig.tight_layout()
    fig.savefig("results/comparison.png")

    words = ["unhappiness", "tokenization", "antidisestablishmentarianism"]
    fig, axes = plt.subplots(len(words), 1, figsize=(9.5, 1.55 * len(words)))
    for ax, word in zip(axes, words):
        for row, (key, name, colour) in enumerate(METHODS[:3]):
            x = 0
            for n, piece in enumerate(p.replace("##", "").replace("_", "") for p in runs[key]["8000"]["examples"][word]):
                ax.add_patch(plt.Rectangle((x, row + 0.08), len(piece), 0.84, facecolor=SHADES[n % len(SHADES)], edgecolor="white", lw=2))
                ax.text(x + len(piece) / 2, row + 0.5, piece, ha="center", va="center", family="monospace", fontsize=10)
                x += len(piece)
            ax.text(-0.4, row + 0.5, name, ha="right", va="center", color=colour)
        ax.set(xlim=(-5, 29), ylim=(3, 0))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("results/splits.png")


if __name__ == "__main__":
    main()
