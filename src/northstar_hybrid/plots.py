"""Charts for the milestone reports."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, without a window
import matplotlib.pyplot as plt

INK, MUTED = "#191919", "#666666"


def plot_threshold(rows: list[dict], threshold: float, path: Path) -> None:
    """Plot the top score of every cases.json question by type, with the threshold line."""
    styles = {
        "supported": ("#257de0", "o", "Supported"),
        "near-miss": ("#f47230", "D", "Near-miss"),
        "off-topic": ("#00b894", "s", "Off-topic"),
    }
    figure, axes = plt.subplots(figsize=(8, 5.2), layout="constrained")
    for kind, (color, marker, label) in styles.items():
        points = [(row["top_score"], y) for y, row in enumerate(rows) if row["type"] == kind]
        x, y = zip(*points, strict=True)
        axes.scatter(x, y, s=70, color=color, marker=marker, label=label, zorder=3)
    for y, row in enumerate(rows):
        axes.annotate(
            f"{row['top_score']:.2f}", (row["top_score"], y), xytext=(9, 0),
            textcoords="offset points", va="center", fontsize=8, color=MUTED,
        )
    axes.axvline(threshold, color=INK, linewidth=1.5, linestyle="--", zorder=2)
    axes.annotate(
        f"Threshold {threshold:.3f}", (threshold, 1), xycoords=("data", "axes fraction"),
        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK,
    )
    axes.set_yticks(range(len(rows)), [row["id"] for row in rows], fontsize=9, color=INK)
    axes.invert_yaxis()
    axes.set_xlim(0, 1)
    axes.set_xlabel("Cosine similarity of the best chunk", color=MUTED)
    axes.set_title("Top retrieval score of each question in cases.json", color=INK, loc="left", pad=22)
    axes.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    axes.tick_params(length=0, colors=MUTED)
    axes.spines[:].set_visible(False)
    axes.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=9)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_losses(losses: dict[int, list[float]], path: Path) -> None:
    """Plot the mean training loss per epoch, one line per seed."""
    styles = [("#257de0", "o"), ("#f47230", "D"), ("#00b894", "s"), ("#f2a600", "^"), ("#ee7fac", "v")]
    figure, axes = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for (seed, values), (color, marker) in zip(losses.items(), styles, strict=True):
        epochs = range(1, len(values) + 1)
        axes.plot(epochs, values, color=color, marker=marker, markersize=7, linewidth=2, label=f"Seed {seed}")
    axes.set_ylim(bottom=0)
    axes.set_xlabel("Epoch", color=MUTED)
    axes.set_ylabel("Mean loss per example", color=MUTED)
    axes.set_title("Training loss on the 16 examples, answer tokens only", color=INK, loc="left")
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes.tick_params(length=0, colors=MUTED)
    axes.spines[:].set_visible(False)
    axes.legend(frameon=False, labelcolor=INK, fontsize=9)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_scoreboard(rows: list[dict], path: Path) -> None:
    """Plot decision accuracy and coverage per system, with the seed range where there is one."""
    metrics = [("accuracy", "#257de0", "Decision accuracy"), ("coverage", "#f47230", "Coverage")]
    figure, axes = plt.subplots(figsize=(9, 4.8), layout="constrained")
    width = 0.36
    for offset, (name, color, label) in zip((-0.19, 0.19), metrics, strict=True):
        for x, row in enumerate(rows):
            mean, low, high = row[name]
            axes.bar(x + offset, mean, width, color=color, label=label if x == 0 else None, zorder=2)
            if row["seeds"]:
                axes.errorbar(
                    x + offset, mean, yerr=[[mean - low], [high - mean]], color=INK, capsize=4,
                    linewidth=1.5, zorder=3,
                )
            axes.annotate(
                f"{mean:.2f}", (x + offset, high), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=9, color=INK,
            )
    axes.set_xticks(range(len(rows)), [row["label"] for row in rows], fontsize=9, color=INK)
    axes.set_ylim(0, 1)
    axes.set_title(
        "Decision accuracy and coverage on all 32 cases", color=INK, loc="left", pad=24
    )
    axes.annotate(
        "Lines on (d) and (e) show the lowest and highest of 5 seeds", (0, 1), xycoords="axes fraction",
        xytext=(0, 7), textcoords="offset points", fontsize=9, color=MUTED,
    )
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes.tick_params(length=0, colors=MUTED)
    axes.spines[:].set_visible(False)
    axes.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9, ncols=2)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
