"""Statistics for the real-data benchmark: participant means, pooled contrasts, distances."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from run import EXCLUDED

PACKAGE = ["sa", "coral", "tca", "mida", "mida_inv", "gfk", "rd", "pt", "art", "ot", "m3d"]
REFERENCES = ["none", "center", "zscore"]
# Geodesic compares the spanned subspaces, so it is zero whenever trials outnumber features.
DISTANCES = ["MMD", "Energy", "PAD", "Mahalanobis", "Wasserstein"]
PROBLEM = ["setting", "experiment", "dataset", "subject", "target", "alignment", "feature", "option", "classifier"]


def excluded(frame):
    out = np.zeros(len(frame), bool)
    for dataset, subjects in EXCLUDED.items():
        out |= ((frame.dataset == dataset) & frame.subject.isin(subjects)).to_numpy()
    return out


def read(folder):
    parts = [pd.read_csv(path) for path in sorted(Path(folder).glob("*.csv"))]
    frame = pd.concat([p.assign(error=p["error"].fillna("").astype(str)) for p in parts], ignore_index=True)
    frame = frame[~excluded(frame)].reset_index(drop=True)
    frame["option"] = frame["option"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    return frame


def fill_failures(frame):
    """A failed fit counts as no adaptation."""
    base = frame[(frame.method == "none")].set_index(PROBLEM)[["accuracy", "auc"]]
    failed = frame["accuracy"].isna()
    if failed.any():
        keys = pd.MultiIndex.from_frame(frame.loc[failed, PROBLEM])
        frame.loc[failed, ["accuracy", "auc"]] = base.reindex(keys).to_numpy()
    return frame, int(failed.sum())


def reml(effect, variance):
    """Random-effects mean with REML heterogeneity and a Hartung-Knapp interval."""
    y, v = np.asarray(effect, float), np.asarray(variance, float)
    k = len(y)
    if np.allclose(y, 0):
        return dict(mean=0.0, low=0.0, high=0.0, p=1.0, tau=0.0, k=k)
    v = np.maximum(v, 1e-8)

    def loss(tau2):
        w = 1 / (v + tau2)
        m = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + tau2).sum() + np.log(w.sum()) + (w * (y - m) ** 2).sum())
    upper = max(1e-6, 10 * np.var(y, ddof=1) + v.max())
    fit = optimize.minimize_scalar(loss, bounds=(0, upper), method="bounded", options=dict(xatol=1e-10))
    tau2 = 0.0 if loss(0) <= fit.fun else fit.x
    w = 1 / (v + tau2)
    m = (w * y).sum() / w.sum()
    se = np.sqrt((w * (y - m) ** 2).sum() / ((k - 1) * w.sum()))
    half = stats.t.ppf(0.975, k - 1) * se
    p = 2 * stats.t.sf(abs(m) / se, k - 1) if se > 0 else 1.0
    return dict(mean=m, low=m - half, high=m + half, p=p, tau=np.sqrt(tau2), k=k)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def pooled(difference):
    """difference: participant-level series indexed by dataset and subject."""
    groups = difference.groupby(level="dataset")
    table = pd.DataFrame(dict(d=groups.mean(), v=groups.var(ddof=1) / groups.size(), n=groups.size()))
    return dict(reml(table.d, table.v), participants=len(difference), harmed=float((difference < 0).mean()),
                helped=float((difference > 0).mean()))


def contrasts(people, base, methods, by):
    """Each method minus a base method within the groups named in by."""
    rows = []
    for key, part in people.groupby(by):
        wide = part.pivot_table(index=["dataset", "subject"], columns="method", values="score")
        for method in methods:
            if method in wide and base in wide:
                rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,))) | dict(method=method, base=base)
                            | pooled((wide[method] - wide[base]).dropna()))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    family = out.method.isin(PACKAGE)
    out.loc[family, "p_holm"] = out[family].groupby(by, group_keys=False)["p"].transform(lambda p: holm(p.to_numpy()))
    return out


def average(frame, value="accuracy"):
    keys = ["setting", "experiment", "dataset", "subject", "alignment", "feature", "method", "option", "classifier"]
    return frame.groupby(keys, as_index=False)[value].mean().rename(columns={value: "score"})


def distance_analysis(main):
    """Within each target: do smaller distances go with higher accuracy, and can they pick the method?"""
    frame = main[(main.classifier == "lda") & (main.alignment == "raw") & main.method.isin(["none"] + PACKAGE)].copy()
    keys = ["setting", "dataset", "subject", "target", "feature"]
    correlation, choice = [], []
    fixed = {}
    means = frame.groupby(["setting", "feature", "dataset", "subject", "method"], as_index=False)["accuracy"].mean()
    for (setting, feature), part in means.groupby(["setting", "feature"]):
        table = part.groupby(["dataset", "method"])["accuracy"].mean().unstack()
        for dataset in table.index:  # best method on the other datasets
            fixed[setting, feature, dataset] = table.drop(index=dataset).mean().idxmax()
    for key, part in frame.groupby(keys):
        info = dict(zip(keys, key))
        part = part.set_index("method")
        accuracy = part["accuracy"]
        for name in DISTANCES:
            d = part[name]
            if d.notna().sum() >= 6 and accuracy.nunique() > 1 and d.nunique() > 1:
                correlation.append(info | dict(distance=name, rho=stats.spearmanr(d, accuracy, nan_policy="omit")[0]))
            if d.notna().any():
                choice.append(info | dict(rule=name, score=accuracy[d.idxmin()], chosen=d.idxmin()))
        choice.append(info | dict(rule="none", score=accuracy["none"], chosen="none"))
        choice.append(info | dict(rule="fixed", score=accuracy[fixed[key[0], key[4], key[1]]],
                                  chosen=fixed[key[0], key[4], key[1]]))
        choice.append(info | dict(rule="oracle", score=accuracy.max(), chosen=accuracy.idxmax()))
    return pd.DataFrame(correlation), pd.DataFrame(choice)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save = lambda table, name: table.to_csv(args.output / f"{name}.csv", index=False, float_format="%.6g")
    frame = read(args.results)
    frame, failures = fill_failures(frame)
    print("rows", len(frame), "failed fits", failures)
    errors = frame[frame.error != ""]
    save(errors.groupby(["setting", "experiment", "alignment", "feature", "method", "error"]).size()
         .reset_index(name="count"), "failures")
    ot = frame[(frame.method == "ot") & frame.converged.notna()]
    save(ot.groupby(["setting", "experiment", "alignment", "feature"])["converged"].agg(["mean", "size"]).reset_index(),
         "ot_convergence")

    people = average(frame)
    save(people, "participants")
    save(average(frame[frame.experiment == "main"], "auc"), "participants_auc")
    primary = people[(people.experiment == "main") & (people.classifier == "lda")]
    by = ["setting", "alignment", "feature"]
    everything = REFERENCES[1:] + PACKAGE
    save(contrasts(primary, "none", everything, by), "gain_over_none")
    save(contrasts(primary, "center", ["none", "zscore"] + PACKAGE, by), "gain_over_center")
    save(contrasts(primary[primary.dataset != "Ma2022"], "none", everything, by), "gain_without_ma2022")
    # Covariance alignment without any feature method, against raw inputs.
    auc = average(frame[(frame.experiment == "main") & (frame.classifier == "lda")], "auc")
    for scores, name in ((primary, "gain_of_alignment"), (auc, "gain_of_alignment_auc")):
        lone = scores[scores.method.isin(["none", "center"])].copy()
        lone["method"] = np.where(lone.method == "center", "center_" + lone.alignment, lone.alignment)
        save(contrasts(lone[lone.method.isin(["raw", "ea", "ra", "center_raw"])], "raw", ["ea", "ra", "center_raw"],
                       ["setting", "feature"]), name)
        save(contrasts(lone, "center_raw", ["ea", "ra"], ["setting", "feature"]), name.replace("gain_of", "center_against"))
    other = people[(people.experiment == "main") & (people.classifier == "lr")]
    save(contrasts(other, "none", everything, by), "gain_logistic")
    save(contrasts(auc, "none", everything, by), "gain_auc")
    levels = primary.groupby(by + ["method", "dataset"])["score"].agg(["mean", "std", "size"]).reset_index()
    save(levels, "accuracy_by_dataset")
    save(levels.groupby(by + ["method"])["mean"].mean().reset_index(), "accuracy")

    size = people[people.experiment == "size"].copy()
    size["method"] = size["method"] + ":" + size["option"]
    base = primary[primary.method == "none"]
    merged = pd.concat([size, base])
    save(contrasts(merged, "none", sorted(size.method.unique()), by), "gain_by_size")
    # Against centering on the same datasets: small montages have too few features for large counts.
    rows = []
    for (*key, option), part in size.groupby(by + ["option"]):
        center = primary[(primary.method == "center") & primary.dataset.isin(part.dataset.unique())]
        center = center[(center[by] == key).all(axis=1)]
        both = pd.concat([part, center])
        rows.append(contrasts(both, "center", sorted(part.method.unique()), by).assign(option=option))
    save(pd.concat(rows), "size_against_center")
    for name in ("batch", "imbalance"):
        part = people[people.experiment == name].copy()
        if name == "imbalance":  # average over which class is rare
            part["option"] = part["option"].str.split("/").str[0]
            keys = [c for c in part if c != "score"]
            part = part.groupby(keys, as_index=False)["score"].mean()
        save(contrasts(part, "none", everything, by + ["option"]), f"gain_{name}")
        save(part.groupby(by + ["option", "method", "dataset"])["score"].mean().groupby(by + ["option", "method"])
             .mean().reset_index(), f"accuracy_{name}")

    main_rows = frame[frame.experiment == "main"]
    correlation, choice = distance_analysis(main_rows)
    corr = correlation.groupby(["setting", "feature", "distance", "dataset", "subject"])["rho"].mean()
    save(pd.DataFrame([dict(zip(["setting", "feature", "distance"], key)) | pooled(part.droplevel([0, 1, 2]))
                       for key, part in corr.groupby(level=[0, 1, 2])]), "distance_correlation")
    picked = choice.groupby(["setting", "feature", "dataset", "subject", "rule"], as_index=False)["score"].mean()
    picked = picked.rename(columns={"rule": "method"})
    save(contrasts(picked, "none", DISTANCES + ["fixed", "oracle"], ["setting", "feature"]), "selection")
    centered = primary[(primary.alignment == "raw") & (primary.method == "center")]
    picked = pd.concat([picked, centered[picked.columns]])
    save(contrasts(picked, "center", DISTANCES + ["fixed"], ["setting", "feature"]), "selection_against_center")
    save(choice.groupby(["setting", "feature", "rule", "chosen"]).size().reset_index(name="count"), "selection_counts")
    lda = main_rows[(main_rows.classifier == "lda") & (main_rows.alignment == "raw")]
    save(lda.groupby(["setting", "feature", "method"])[["seconds", "Geodesic"] + DISTANCES].median().reset_index(), "distance_and_time")
    counts = frame[frame.experiment == "main"].groupby(["setting", "dataset"]).agg(
        participants=("subject", "nunique"), n_source=("n_source", "median"), n_target=("n_target", "median"))
    targets = main_rows.drop_duplicates(["setting", "dataset", "subject", "target"]).groupby(["setting", "dataset"]).size()
    save(counts.assign(targets=targets).reset_index(), "problems")


if __name__ == "__main__":
    main()
