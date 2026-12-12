"""Headless figures from the same measured aggregates used for summary.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


STYLES = {
    "single_agent": ("Single agent", "#475569", "o"),
    "voting_3": ("Voting · 3", "#2878a4", "s"),
    "voting_6": ("Voting · 6", "#174c77", "D"),
    "debate_standard": ("Standard debate", "#b8642e", "^"),
    "debate_critical": ("Critical debate", "#864e81", "P"),
    # Adaptive twins: same ballots, counted with the rule the selector picks (lighter shade of the twin).
    "voting_3_adaptive": ("Voting · 3\n(adaptive)", "#7fb6d5", "s"),
    "voting_6_adaptive": ("Voting · 6\n(adaptive)", "#5f8fb8", "D"),
    "debate_standard_adaptive": ("Standard debate\n(adaptive)", "#e0a272", "^"),
    "debate_critical_adaptive": ("Critical debate\n(adaptive)", "#b98bb4", "P"),
}


def save(fig: Figure, path: Path) -> None:
    try:
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)


def bars(ax: Axes, labels: list[str], values: list[float], colors: list[str]) -> None:
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=colors, width=0.63)
    ax.set_xticks(positions, labels)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)


def make_plots(directory: Path, summary: list[dict]) -> None:
    dataset = summary[0]["dataset"].upper()
    subtitle = f"{dataset} · {summary[0]['n_questions']} questions"
    labels = [STYLES[r["method"]][0].replace(" debate", "\ndebate") for r in summary]
    colors = [STYLES[r["method"]][1] for r in summary]
    positions = np.arange(len(summary))
    width = max(9, 1.15 * len(summary))
    fig, ax = plt.subplots(figsize=(width, 4.7), layout="constrained")
    budget_labels = [f"{label}\n{r['calls_per_question']:g} call" +
                     ("s" if r["calls_per_question"] != 1 else "") for label, r in zip(labels, summary)]
    bars(ax, budget_labels, [r["accuracy"] for r in summary], colors)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(ylim=(0, 1), ylabel="Correct questions", title=f"Accuracy by generation budget · {subtitle}")
    save(fig, directory / "accuracy_comparison.png")

    fig, ax = plt.subplots(figsize=(width, 4.7), layout="constrained")
    inputs = [r["avg_input_tokens"] for r in summary]
    outputs = [r["avg_output_tokens"] for r in summary]
    ax.bar(positions, inputs, color="#306a89", label="Input", width=0.63)
    ax.bar(positions, outputs, bottom=inputs, color="#efac58", label="Output", width=0.63)
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Mean attributed tokens per question", title=f"Token consumption · {subtitle}")
    ax.legend()
    save(fig, directory / "average_tokens.png")

    fig, ax = plt.subplots(figsize=(width, 4.7), layout="constrained")
    bars(ax, labels, [r["avg_time_per_question_seconds"] for r in summary], colors)
    ax.set(ylabel="Mean attributed generation time (seconds/question)", title=f"Inference time · {subtitle}")
    save(fig, directory / "average_inference_time.png")

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for row in summary:
        label, color, marker = STYLES[row["method"]]
        ax.scatter(row["avg_total_tokens"], row["accuracy"], s=85, marker=marker,
                   color=color, alpha=0.85, edgecolor="white", linewidth=0.6, label=label)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Mean measured input + output tokens per question", ylabel="Accuracy",
           title=f"Accuracy versus token consumption · {subtitle}", ylim=(-0.03, 1.03))
    ax.set_xlim(left=0)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.grid(alpha=0.2)
    save(fig, directory / "accuracy_vs_tokens.png")

    fig, axes = plt.subplots(1, 2, figsize=(max(12, 1.6 * len(summary)), 4.8), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [2, 1]})
    for ax, suffix, title in zip(axes, ("single", "voting3"), ("Against single agent", "Against voting · 3")):
        subset = [r for r in summary if (r["method"] != "single_agent" if suffix == "single"
                                          else r["method"] in ("debate_standard", "debate_critical"))]
        for i, row in enumerate(subset):
            for offset, metric, color in ((-0.18, "correction", "#347d66"), (0.18, "degradation", "#ad503c")):
                rate = row[f"{metric}_rate_vs_{suffix}"]
                x = i + offset
                ax.bar(x, np.nan if rate is None else rate, width=0.33, color=color,
                       label=metric.capitalize() if i == 0 else None)
                if rate is None:
                    ax.text(x, 0.02, "N/A", ha="center", va="bottom", rotation=90, fontsize=8)
        ax.set_xticks(range(len(subset)), [STYLES[r["method"]][0].replace(" debate", "\ndebate") for r in subset])
        ax.set(title=title, ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Fraction of eligible questions")
    axes[0].legend()
    fig.suptitle(f"Group-level changes in correctness · {subtitle}")
    save(fig, directory / "correction_degradation.png")
