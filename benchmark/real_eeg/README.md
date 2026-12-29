# Real EEG benchmark

This folder compares the ten methods of `da4bci` on nine public left/right (or
hand/elbow) motor imagery datasets. The plan below was fixed on 28 December 2026,
after a pilot on participant 1 of Zhou2016 and before the full run.

## Data

| Dataset | Participants | Sessions used | Channels used |
| --- | ---: | ---: | ---: |
| BNCI2014_001 | 9 | 2 | 22 |
| BNCI2014_004 | 9 | 5 | 3 bipolar |
| Zhou2016 | 4 | 3 | 14 |
| Zhou2020 | 20 | 6 or 7 | 41 or 26, unnamed |
| Kumar2024 | 18 | 6 | 22 |
| Ma2020 (right hand/elbow) | 25 | 3 days of 5 blocks | 21 |
| Ma2022 | 25 | 5 | 11 |
| Yang2025 | 51 | 3 | 20 |
| Stieger2021 | 62 | 7 or 11 | 21 |

Trials are filtered to 8-35 Hz, cut to the first 3 s of imagery and resampled to
128 Hz. Montages with more than 22 named electrodes keep the 21 FC, C and CP
positions that they contain. Features come from trial covariances after 0.1%
shrinkage.

## Problems

- `session`: first session to each later session of the same participant.
- `subject`: first sessions of all other participants (at most 1000 trials, equal
  shares) to the first session of one participant. Zhou2020 is left out because
  its electrodes are unnamed and differ between participants.
- `split`: random halves of the first session. Nothing shifts, so any loss is the
  cost of adapting.

Features are six CSP log variances or the tangent space vector. Both are fitted on
source trials and standardized with source statistics. Four input conditions are
compared: `raw`, `centered` (each domain's feature mean removed), `ea` (Euclidean
alignment) and `ra` (Riemannian recentering).

## Methods

All ten methods run with the package defaults at commit `b5bdb40`. MIDA runs in both
modes: `mida` is `max=True`, the default at that commit, and `mida_inv` is `max=False`.
References are `none`, `center` (domain means removed), `zscore` (domain means and
standard deviations removed) and `within` (five-fold cross-validation inside the
target session, which needs target labels). Target labels are otherwise used only
for scoring.

## Analysis

- Primary outcome: balanced accuracy of shrinkage LDA, averaged over the targets of
  a participant. The participant is the statistical unit.
- Primary contrast: each method minus `none` with `raw` inputs, for each problem
  and feature. Dataset means are pooled with a random-effects model (REML,
  Hartung-Knapp interval). Holm's correction covers the eleven package
  configurations within each problem and feature.
- Secondary contrasts: each method minus `none` under the other input conditions;
  each method minus `center` with `raw` inputs.
- Distances: within each target, the rank correlation over methods between a
  distance after adaptation and accuracy; and the accuracy reached by choosing the
  method with the smallest distance.
- Sensitivity: logistic regression, AUC, number of components, target blocks of 10,
  20 or 40 trials, and an 80:20 class ratio in the target.
- Failures and non-finite outputs are reported and count as `none`.

## Changes after the plan

- The geodesic distance was dropped from the distance analysis. It compares the
  subspaces spanned by the two domains and is zero whenever both have more trials
  than features.
- Direct contrasts of `ea` and `ra` with centering, and of the distance rules with
  centering, were added after the results were seen.
- `m3d_blocks.py` was added to explain why M3D failed on short target blocks, and
  `gfk_pca.py` to test whether the gain of GFK across participants is only a gain of
  dimension reduction.

## Results

`results/` holds every table behind the paper. `participants.csv.gz` has the
balanced accuracy and, for the main experiment, the AUC of each participant and
condition. `gain_*.csv` are pooled contrasts with confidence intervals. The paper is
`paper/main.tex`; `tables.py` writes its tables and every number quoted in the text.

## Running it

```sh
python prepare.py --help                       # raw files to one .npz per participant
python run.py session main Zhou2016 1 --data DATA --output RESULTS
python m3d_blocks.py DATA TABLES/m3d_blocks.csv 8
python gfk_pca.py DATA TABLES/gfk_pca.csv 8
python timing.py TABLES/timing.csv             # on an idle machine
python analyze.py RESULTS TABLES
python figures.py TABLES paper/figures
python tables.py TABLES DATA results/environment.json paper
```

`run.py` takes a problem (`session`, `subject`, `split`), an experiment (`main`,
`size`, `batch`, `imbalance`), a dataset and a participant. The full benchmark has
1521 such tasks.

The published tables were computed with the package at commit `b5bdb40`. Since then,
MIDA defaults to `max=False`; `run.py` sets the mode explicitly. M3D also limits the
components of its first stage when a domain has 30 or fewer trials.
With the current package, M3D therefore gives other results than `gain_batch.csv` for
tangent space features in target blocks of 10 and 20 trials.
