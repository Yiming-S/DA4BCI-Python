"""Figures of the documentation. Colors mark sessions and shapes mark classes."""

import io
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

INK, MUTED, LINE = "#191919", "#5f6368", "#d9dcdf"
SOURCE, TARGET = "#24598e", "#b8863b"
STYLE = {
    "svg.fonttype": "none", "svg.hashsalt": "da4bci", "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
}


def svg(draw, space):
    with plt.rc_context(STYLE):
        figure = draw(space)
        out = io.BytesIO()
        figure.savefig(out, format="svg", bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
        plt.close(figure)
    text = out.getvalue().decode()
    text = re.sub(r"font: ([^;\"]*?)'Helvetica Neue'[^;\"]*", r"font: \1'Helvetica Neue', Arial, sans-serif", text)
    return re.sub(r"(<svg [^>]*?)>", r'\1 role="img">', text, count=1).encode()


def size(data):
    width, height = re.search(rb'width="([\d.]+)pt" height="([\d.]+)pt"', data).groups()
    return round(float(width) * 4 / 3), round(float(height) * 4 / 3)


def plane(a, b, la):
    """Score of a classifier trained on session 1, and the largest variation besides it."""
    model = LinearDiscriminantAnalysis().fit(a, la)
    weight = model.coef_[0] / np.linalg.norm(model.coef_[0])
    rest = [x - np.outer(x @ weight, weight) for x in (a, b)]
    both = np.vstack(rest)
    axis = np.linalg.svd(both - both.mean(axis=0), full_matrices=False)[2][0]
    axis = axis * np.sign(axis[np.abs(axis).argmax()])
    return [np.column_stack([model.decision_function(x), r @ axis]) for x, r in zip((a, b), rest)]


def scatter(ax, a, b, la, lb, small=False):
    a, b = plane(a, b, la)
    names = [("Session 1", SOURCE), ("Session 2", TARGET)]
    for points, classes, (name, color) in zip((a, b), (la, lb), names):
        for value, marker in enumerate("o^"):
            rows = classes == value
            ax.scatter(points[rows, 0], points[rows, 1], s=(11 if small else 24) * (1.15 if value else 1),
                       marker=marker, facecolor=color if value else "white", edgecolor=color, linewidth=0.7 if small else 1,
                       alpha=0.85, label=f"{name}, class {value}")
    ax.axvline(0, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=0)
    ax.margins(0.06)
    ax.locator_params(nbins=5)


def labels_of(space):
    return space["labels"], space.get("target_labels", space["labels"])


def before_after(space):
    """The original trials and the two matrices in ``fit``."""
    la, lb = labels_of(space)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
    scatter(axes[0], space["source"], space["target"], la, lb)
    scatter(axes[1], space["fit"]["weighted_source_data"], space["fit"]["target_data"], la, lb)
    for ax, title in zip(axes, ("Before", "After")):
        ax.set_title(title)
        ax.set_xlabel("Classifier score")
    axes[0].set_ylabel("Largest other variation")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=4, handletextpad=0.2, columnspacing=1.6)
    return fig


def all_methods(space):
    """One panel per method, for the results in ``fits``."""
    la, lb = labels_of(space)
    panels = {"No adaptation": (space["source"], space["target"]), **space["fits"]}
    fig, axes = plt.subplots(3, 4, figsize=(7.8, 6.2), layout="constrained")
    for ax, (name, (a, b)) in zip(axes.flat, panels.items()):
        scatter(ax, a, b, la, lb, small=True)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=4, markerscale=1.5, handletextpad=0.2, columnspacing=1.6)
    return fig


def online(space):
    """Share of correct predictions so far, with and without recentering."""
    fig, ax = plt.subplots(figsize=(7.4, 2.9), layout="constrained")
    for name, color in (("Recentered online", SOURCE), ("Fixed decoder", TARGET)):
        correct = space["correct"][name]
        block = np.reshape(correct, (-1, 20)).mean(axis=1) * 100
        trials = np.arange(20, len(correct) + 1, 20)
        ax.plot(trials, block, color=color, linewidth=2, marker="o", markersize=5)
        ax.annotate(name, (trials[-1], block[-1]), xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    ax.axhline(50, color=LINE, linewidth=1, zorder=0)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Correct in blocks of 20 (%)")
    ax.set_ylim(28, 103)
    ax.set_xlim(12, len(correct) * 1.02)
    return fig
