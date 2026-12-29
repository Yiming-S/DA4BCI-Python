"""Write the LaTeX tables and every number quoted in the manuscript.

python figures.py TABLES paper/figures
python tables.py TABLES DATA results/environment.json paper
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import PACKAGE
from figures import FEATURES, NAMES, ORDER, SETTINGS
from run import DATASETS, EXCLUDED, participants

TASKS = dict(BNCI2014_001=("tangermann2012", "Left/right hand"), BNCI2014_004=("leeb2007", "Left/right hand"),
             Zhou2016=("zhou2016", "Left/right hand"), Zhou2020=("zhou2021", "Left/right hand"),
             Kumar2024=("kumar2024", "Left/right hand"), Ma2020=("ma2020", "Right hand/elbow"),
             Ma2022=("ma2022", "Left/right hand"), Yang2025=("yang2025", "Left/right hand"),
             Stieger2021=("stieger2021", "Left/right hand"))
tex = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")


def signed(value, digits=1):
    text = f"{100 * value:+.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$")


def interval(row, digits=1):
    low, high = (signed(v, digits).replace("$+$", "") for v in (row["low"], row["high"]))
    return f"{signed(row['mean'], digits)} [{low}, {high}]"


def dataset_table(data, out):
    lines = []
    total = 0
    for name in DATASETS:
        files = [Path(data) / f"{name}_{subject:03d}.npz" for subject in participants(data, name)]
        sessions, trials, channels = [], [], set()
        for path in files:
            with np.load(path) as z:
                s = z["session"] // 5 if name == "Ma2020" else z["session"]
                sessions.append(len(np.unique(s)))
                trials += list(np.unique(s, return_counts=True)[1])
                channels.add(z["cov"].shape[1])
        total += len(files)
        span = str(min(sessions)) if min(sessions) == max(sessions) else f"{min(sessions)}--{max(sessions)}"
        cite, task = TASKS[name]
        lines.append(f"{tex(name)}~\\cite{{{cite}}} & {task} & {len(files)} & {span} & "
                     f"{int(np.median(trials))} & {' or '.join(map(str, sorted(channels, reverse=True)))}\\\\")
    body = "\n".join(lines)
    (out / "table_datasets.tex").write_text(f"""\\begin{{table}}[!tb]
\\centering\\small
\\caption{{Public motor imagery datasets included in the benchmark after excluding participants affected by duplicate recordings (Section~\\ref{{sec:copies}}). Trials report the median count per session; Channels list the electrodes retained for analysis.}}
\\label{{tab:data}}
\\begin{{tabular}}{{@{{}}llrrrr@{{}}}}
\\toprule
Dataset & Task & Participants & Sessions & Trials & Channels\\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")
    return total


def copies_table(copies, out):
    """Recordings that a dataset contains twice."""
    lines = []
    for name, part in copies.groupby("dataset", sort=False):
        for row in part.itertuples():
            first, second = f"{row.subject}/{row.session}", f"{row.copy_subject}/{row.copy_session}"
            where = f"{second} ({row.offset} trials later)" if first == second else second
            lines.append(f"{name} & {first} & {where} & {row.trials} & {row.labels_differ}\\\\")
    (out / "table_copies.tex").write_text(r"""\begin{table}[htb]
\centering\small
\caption{Duplicate recordings detected in public releases, indexed as participant/session using each dataset's numbering. Trials count the matched analyzed trials, and Labels differ count matched trials carrying different class labels.}
\label{tab:copies}
\begin{tabular}{@{}lllrr@{}}
\toprule
Dataset & Recording & Duplicate of & Trials & Labels differ\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def gain_table(gain, accuracy, out):
    """Accuracy and gain of every method with raw inputs."""
    settings = ["session", "subject"]
    lines = []
    for method in ["none", "center", "zscore"] + [m for m in ORDER if m in PACKAGE]:
        cells = [re.sub(r"\((max=\w+)\)", r"(\\texttt{\1})", NAMES[method]) if method != "none" else "No adaptation"]
        for setting in settings:
            for feature in FEATURES:
                pick = lambda t: t[(t.setting == setting) & (t.alignment == "raw") & (t.feature == feature)
                                   & (t.method == method)].iloc[0]
                level = 100 * pick(accuracy)["mean"]
                if method == "none":
                    cells.append(f"{level:.1f} & --")
                    continue
                row = pick(gain)
                star = "$^{*}$" if row.p_holm < 0.05 else ""
                cells.append(f"{level:.1f} & {interval(row)}{star}")
        lines.append(" & ".join(cells) + r"\\")
        if method in ("none", "zscore"):
            lines.append(r"\midrule")
    (out / "table_gain.tex").write_text(r"""\begin{table}[!tb]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Balanced accuracy (\%, unweighted mean across datasets) and pooled gain over no adaptation (pp, with 95\% confidence intervals) on raw features. Asterisks mark package configurations with Holm-corrected $P<0.05$.}
\label{tab:gain}
\begin{tabular}{@{}lrlrlrlrl@{}}
\toprule
& \multicolumn{4}{c}{Cross-session} & \multicolumn{4}{c}{Cross-participant}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
& \multicolumn{2}{c}{CSP} & \multicolumn{2}{c}{Tangent space} & \multicolumn{2}{c}{CSP} & \multicolumn{2}{c}{Tangent space}\\
Method & Acc. & Gain & Acc. & Gain & Acc. & Gain & Acc. & Gain\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def contrast_table(contrast, methods, path, caption, label, place="!tb"):
    """Pooled differences with raw inputs, one row per method."""
    lines = []
    for method in methods:
        cells = [re.sub(r"\((max=\w+)\)", r"(\\texttt{\1})", NAMES[method])]
        for setting in ("session", "subject"):
            for feature in FEATURES:
                row = contrast[(contrast.setting == setting) & (contrast.alignment == "raw")
                               & (contrast.feature == feature) & (contrast.method == method)].iloc[0]
                cells.append(interval(row) + ("$^{*}$" if row.p_holm < 0.05 else ""))
        lines.append(" & ".join(cells) + r"\\")
        if method == "zscore":
            lines.append(r"\midrule")
    path.write_text(rf"""\begin{{table}}[{place}]
\centering\small
\caption{{{caption}}}
\label{{{label}}}
""" + r"""\begin{tabular}{@{}lrrrr@{}}
\toprule
& \multicolumn{2}{c}{Cross-session} & \multicolumn{2}{c}{Cross-participant}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Method & CSP & Tangent space & CSP & Tangent space\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def per_dataset_table(levels, out):
    """Tangent space accuracy by dataset for a few pipelines."""
    columns = [("raw", "none", "None"), ("raw", "center", "Center"), ("raw", "pt", "PT"), ("raw", "mida_inv", "MIDA$^{a}$"),
               ("raw", "coral", "CORAL"), ("raw", "tca", "TCA"), ("ea", "none", "EA"), ("ra", "none", "RA"),
               ("raw", "within", "Within")]
    lines = []
    for setting in ("session", "subject"):
        lines.append(rf"\multicolumn{{{len(columns) + 1}}}{{@{{}}l}}{{\emph{{{SETTINGS[setting]}}}}}\\")
        for name in DATASETS:
            t = levels[(levels.setting == setting) & (levels.dataset == name) & (levels.feature == "ts")]
            if t.empty:
                continue
            t = t.set_index(["alignment", "method"])["mean"]
            lines.append(" & ".join([tex(name)] + [f"{100 * t[a, m]:.1f}" for a, m, _ in columns]) + r"\\")
        if setting == "session":
            lines.append(r"\midrule")
    (out / "table_by_dataset.tex").write_text(r"""\begin{table}[!tb]
\centering\small
\setlength{\tabcolsep}{4.5pt}
\caption{Balanced accuracy (\%) by dataset with tangent space features. EA and RA are covariance alignments without a
feature-level method. Within: cross-validation inside the target session.}
\label{tab:bydataset}
\begin{tabular}{@{}l""" + "r" * len(columns) + r"""@{}}
\toprule
Dataset & """ + " & ".join(c[2] for c in columns) + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\raggedright\footnotesize $^{a}$ With \texttt{max=False}.
\end{table}
""")


def quoted(read):
    """Every pooled result as key -> text, for \\val{key} in the manuscript."""
    out = {}
    for name, short in (("gain_over_none", "gain"), ("gain_over_center", "center"), ("gain_auc", "auc"),
                        ("gain_with_copies", "all"), ("gain_without_ma2022", "noma"),
                        ("gain_logistic", "lr"), ("gain_of_alignment", "align"),
                        ("gain_of_alignment_auc", "alignauc"), ("gain_batch", "batch"),
                        ("gain_imbalance", "ratio"), ("gain_by_size", "size"), ("selection", "select"),
                        ("selection_against_center", "selectcenter"),
                        ("center_against_alignment", "aligncenter"),
                        ("center_against_alignment_auc", "aligncenterauc")):
        for _, row in read(name).iterrows():
            parts = [short, row["setting"]]
            parts += [str(row[c]) for c in ("alignment", "feature") if c in row]
            if "option" in row:
                parts.append(f"{row['option']:g}")
            key = ".".join(parts + [row["method"].replace("_", "")])
            out[key] = interval(row)
            out[key + ".m"] = signed(row["mean"])
            if row["p_holm"] == row["p_holm"]:
                out[key + ".p"] = f"{row['p_holm']:.3f}"
            out[key + ".harmed"] = f"{100 * row['harmed']:.0f}"
    for _, row in read("distance_correlation").iterrows():
        key = f"rho.{row['setting']}.{row['feature']}.{row['distance']}"
        out[key] = f"{row['mean']:.2f}".replace("-", "$-$")
    for _, row in read("accuracy").iterrows():
        key = f"acc.{row['setting']}.{row['alignment']}.{row['feature']}.{row['method'].replace('_', '')}"
        out[key] = f"{100 * row['mean']:.1f}"
    for _, row in read("m3d_blocks").iterrows():
        out[f"m3d.{row['length']}.{row['method']}"] = interval(row)
    for _, row in read("gfk_pca").iterrows():
        out[f"pca.{row['measure']}.{row['base']}.{row['method']}"] = interval(row)
    for _, row in read("timing").iterrows():
        out[f"time.{row['width']:.0f}.{row['n_source']:.0f}.{row['method'].replace('_', '')}"] = f"{row['seconds']:.2g}"
    ot = read("ot_convergence")
    for (setting, feature), t in ot[ot.experiment == "main"].groupby(["setting", "feature"]):
        out[f"ot.{setting}.{feature}"] = f"{100 * (1 - np.average(t['mean'], weights=t['size'])):.0f}"
    return out


def main():
    tables, data, environment, out = (Path(a) for a in sys.argv[1:5])
    read = lambda name: pd.read_csv(tables / f"{name}.csv")
    numbers = {}
    numbers["Nparticipants"] = dataset_table(data, out)
    numbers["Nexcluded"] = sum(len(v) for v in EXCLUDED.values())
    numbers["Nall"] = numbers["Nparticipants"] + numbers["Nexcluded"]
    copies_table(read("duplicates"), out)
    versions = json.loads(environment.read_text())
    numbers.update(PythonVersion=versions["python"], SklearnVersion=versions["scikit-learn"],
                   PyriemannVersion=versions["pyriemann"])
    gain_table(read("gain_over_none"), read("accuracy"), out)
    stars = r"Asterisks mark package configurations with Holm-corrected $P<0.05$."
    contrast_table(read("gain_auc"), ORDER, out / "table_auc.tex",
                   r"Pooled change in ROC AUC ($\times 100$, with 95\% confidence intervals) relative to no adaptation on raw "
                   r"features. " + stars, "tab:auc")
    contrast_table(read("gain_over_center"), ORDER[1:], out / "table_center.tex",
                   r"Pooled difference in balanced accuracy between each method and domain centering (pp, with 95\% confidence "
                   r"intervals) on raw features. Negative values mean lower accuracy than centering. " + stars, "tab:center", "htb")
    per_dataset_table(read("accuracy_by_dataset"), out)
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items())
    text += "".join(f"\\expandafter\\def\\csname v:{k}\\endcsname{{{v}}}\n" for k, v in quoted(read).items())
    text += "\\newcommand{\\val}[1]{\\ifcsname v:#1\\endcsname\\csname v:#1\\endcsname\\else\\errmessage{No result #1}\\fi}\n"
    (out / "numbers.tex").write_text(text)


if __name__ == "__main__":
    main()
