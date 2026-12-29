"""Draw the benchmark figures from the tables written by analyze.py."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#ec4647", "#f4a9a5", "#f0f0f0", "#a3c6f1", "#257de0"])
NAMES = dict(center="Centering", zscore="Domain z-score", sa="SA", coral="CORAL", tca="TCA", mida="MIDA (max=True)",
             mida_inv="MIDA (max=False)", gfk="GFK", rd="RD", pt="PT", art="ART", ot="OT", m3d="M3D", none="None")
ORDER = ["center", "zscore", "pt", "art", "ot", "sa", "mida_inv", "m3d", "coral", "gfk", "tca", "mida", "rd"]
SETTINGS = dict(split="No shift", session="Cross-session", subject="Cross-participant")
FEATURES = dict(csp="CSP", ts="Tangent space")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 9})


def forest(gain, path):
    """Accuracy gain over no adaptation, raw inputs."""
    gain = gain[gain.alignment == "raw"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.7), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (setting, title) in zip(axes, SETTINGS.items()):
        for shift, color, feature in ((0.17, BLUE, "csp"), (-0.17, ORANGE, "ts")):
            t = gain[(gain.setting == setting) & (gain.feature == feature)].set_index("method").reindex(ORDER)
            ax.hlines(y + shift, 100 * t.low, 100 * t.high, color=color, lw=1.6)
            p = t.p_holm.fillna(t.p)
            ax.scatter(100 * t["mean"], y + shift, s=26, zorder=3, edgecolor=color, linewidth=1.3,
                       color=[color if v < 0.05 else "white" for v in p], label=FEATURES[feature])
        ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
        ax.axhline(len(ORDER) - 2.5, color=GRID, lw=0.8)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_yticks(y, [NAMES[m] for m in ORDER])
    axes[1].set_xlabel("Change in balanced accuracy from no adaptation (percentage points)")
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.6, ms=5, label=n)
               for c, n in ((BLUE, "CSP"), (ORANGE, "Tangent space"))]
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", mfc="white", lw=0, ms=5, label="Not significant"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def heat(ax, table, limit, rows, columns):
    values = 100 * table.to_numpy(float)
    ax.imshow(values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i, j in np.ndindex(values.shape):
        if np.isfinite(values[i, j]):
            strong = abs(values[i, j]) > 0.75 * limit
            text = f"{values[i, j]:+.1f}" if round(values[i, j], 1) else "0.0"
            ax.text(j, i, text.replace("-", "\u2212"), ha="center", va="center", fontsize=6.6,
                    color="white" if strong else INK)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


def conditions(gain, path):
    """Gain of each method over no adaptation when the inputs were aligned beforehand."""
    methods = ORDER[2:]
    order = ["raw", "centered", "ea", "ra"]
    labels = ["Raw", "Cent.", "EA", "RA"]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.1), sharey=True)
    panels = [(s, f) for s in ("session", "subject") for f in FEATURES]
    for ax, (setting, feature) in zip(axes, panels):
        t = gain[(gain.setting == setting) & (gain.feature == feature)].pivot(index="method", columns="alignment",
                                                                              values="mean")
        heat(ax, t.reindex(index=methods, columns=order), 10, [NAMES[m] for m in methods], labels)
        ax.set_title(f"{SETTINGS[setting]}\n{FEATURES[feature]}", loc="left", fontsize=8)
    fig.supxlabel("Input condition", fontsize=8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def distances(correlation, selection, path):
    names = ["MMD", "Energy", "Wasserstein", "PAD", "Mahalanobis"]
    rules = names + ["fixed", "oracle"]
    labels = names + ["Best on other datasets", "Oracle (target labels)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), width_ratios=(1, 1.15))
    style = [("session", "csp", BLUE, "o"), ("session", "ts", ORANGE, "o"), ("subject", "csp", BLUE, "s"),
             ("subject", "ts", ORANGE, "s")]
    offsets = (0.27, 0.09, -0.09, -0.27)
    for ax, table, key, items, scale in ((axes[0], correlation, "distance", names, 1),
                                         (axes[1], selection, "method", rules, 100)):
        y = np.arange(len(items))[::-1]
        for (setting, feature, color, marker), shift in zip(style, offsets):
            t = table[(table.setting == setting) & (table.feature == feature)].set_index(key).reindex(items)
            filled = setting == "session"
            ax.hlines(y + shift, scale * t.low, scale * t.high, color=color, lw=1.3)
            ax.scatter(scale * t["mean"], y + shift, s=20, marker=marker, zorder=3, edgecolor=color, linewidth=1.2,
                       color=color if filled else "white")
        ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_yticks(y, names if ax is axes[0] else labels)
    axes[0].set_xlabel("Rank correlation of distance and accuracy")
    axes[1].set_xlabel("Gain when the rule picks the method (points)")
    for ax, letter in zip(axes, "AB"):
        ax.set_title(letter, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.3, ms=4.5, mfc=c if s == "session" else "white",
                          label=f"{SETTINGS[s]}, {FEATURES[f]}") for s, f, c, m in style]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.52, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def robustness(gain, batch, imbalance, path):
    """Target block size and class ratio, tangent space features, cross-session."""
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.4), sharey=True, width_ratios=(4, 4, 2, 2))
    pick = lambda t, f: t[(t.setting == "session") & (t.alignment == "raw") & (t.feature == f)]
    for ax, feature in zip(axes[:2], FEATURES):
        t = pick(batch, feature).pivot(index="method", columns="option", values="mean")
        t.columns = [str(c) for c in t.columns]
        t["all"] = pick(gain, feature).set_index("method")["mean"]
        heat(ax, t.reindex(index=ORDER, columns=["10", "20", "40", "all"]), 10, [NAMES[m] for m in ORDER],
             ["10", "20", "40", "All"])
        ax.set_title(f"{FEATURES[feature]}", loc="left")
        ax.set_xlabel("Target trials per block")
    for ax, feature in zip(axes[2:], FEATURES):
        t = pick(imbalance, feature).copy()
        t["ratio"] = t.option.astype(str).str.split("/").str[0]
        t = t.pivot_table(index="method", columns="ratio", values="mean")
        heat(ax, t.reindex(index=ORDER, columns=["0.5", "0.2"]), 10, [NAMES[m] for m in ORDER], ["50:50", "80:20"])
        ax.set_title(f"{FEATURES[feature]}", loc="left")
        ax.set_xlabel("Target class ratio")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def main():
    tables, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    read = lambda name: pd.read_csv(tables / f"{name}.csv")
    gain = read("gain_over_none")
    forest(gain, out / "gain.pdf")
    conditions(gain, out / "conditions.pdf")
    distances(read("distance_correlation"), read("selection"), out / "distances.pdf")
    robustness(gain, read("gain_batch"), read("gain_imbalance"), out / "robustness.pdf")


if __name__ == "__main__":
    main()
