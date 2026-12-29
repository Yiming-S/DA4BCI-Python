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
| Ma2022 | 25, 15 analyzed | 5 | 11 |
| Yang2025 | 51 | 3 | 20 |
| Stieger2021 | 62, 61 analyzed | 7 or 11 | 21 |

Trials are filtered to 8-35 Hz, cut to the first 3 s of imagery and resampled to
128 Hz. Montages with more than 22 named electrodes keep the 21 FC, C and CP
positions that they contain. Features come from trial covariances after 0.1%
shrinkage.

### Copied recordings

`duplicates.py` compares all trials of a dataset with each other. Two datasets contain recordings twice:

- Ma2022 (figshare 19228725, versions 1 and 3): nine pairs of sessions share their EEG. Seven pairs belong to
  different participants. In two pairs about half of the labels differ.
- Stieger2021 (figshare 13123148): session 1 of participant 33 contains the same runs twice.

`results/duplicates.csv` lists them. Participants with a copied recording are excluded as targets and as sources:
1, 2, 8, 9 and 15 to 20 of Ma2022, and 33 of Stieger2021 (`EXCLUDED` in `run.py`).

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
- The copied recordings were found after a first run with all 223 participants. The rule to exclude eleven of them was
  therefore set after the results had been seen. `gain_with_copies.csv` holds the main contrasts of the first run, and
  `gain_without_ma2022.csv` those of the final run without the complete Ma2022 dataset.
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

## Methods added after the paper

LSC and online recentering were added to the package later. The paper does not cover them. Both were
designed on BNCI2014_001, BNCI2014_004 and Zhou2016. The other six datasets were used to test a plan written in
the scripts beforehand. The values below come from a second run without the participants with copied recordings, and are
pooled differences in balanced accuracy, in percentage points.

- `lsc.py`: with an 80:20 target, LSC minus centering was +0.02 and +0.07 across sessions and 0.00 and 0.00 across
  participants (CSP and tangent space features). None was significant. A later look at the same data suggests why. LSC
  gained 3.0 points (95% interval 1.8 to 4.1) across sessions for the 10 of 190 participants whom centering decoded
  above 80%, and nothing for the others. Class proportions cannot be estimated without labels when the classes overlap
  strongly.
- `online.py`: online Riemannian recentering minus no adaptation was +3.7 and +3.5 across sessions (Holm-corrected
  P = 0.034) and +2.0 and +2.8 across participants (P = 0.105, not significant). In the first run, with the copied
  recordings, all four were significant. The difference from batch recentering, which needs the complete target session,
  was between 0.0 and +0.2 points and not significant. It used a starting weight of 5 trials and a smallest step of 0.05.

`lsc.csv` and `online.csv` hold the pooled contrasts, and `lsc_participants.csv.gz` and `online_participants.csv.gz` the
participant means. In `online_participants.csv.gz` the endings are the starting weight and the smallest step.

## Running it

```sh
python prepare.py --help                       # raw files to one .npz per participant
python duplicates.py DATA TABLES/duplicates.csv
python run.py session main Zhou2016 1 --data DATA --output RESULTS
python m3d_blocks.py DATA TABLES/m3d_blocks.csv 1    # the last number is the count of processes
python gfk_pca.py DATA TABLES/gfk_pca.csv 1
python timing.py TABLES/timing.csv             # on an idle machine
python lsc.py run DATA LSC && python lsc.py table LSC TABLES/lsc.csv
python online.py run DATA ONLINE && python online.py table ONLINE TABLES/online.csv
python analyze.py RESULTS TABLES
python figures.py TABLES paper/figures
python tables.py TABLES DATA results/environment.json paper
```

`run.py` takes a problem (`session`, `subject`, `split`), an experiment (`main`,
`size`, `batch`, `imbalance`), a dataset and a participant. The full benchmark has
1444 such tasks.

The published tables were computed with the package at commit `b5bdb40`. Since then,
MIDA defaults to `max=False`; `run.py` sets the mode explicitly. M3D also limits the
components of its first stage when a domain has 30 or fewer trials.
With the current package, M3D therefore gives other results than `gain_batch.csv` for
tangent space features in target blocks of 10 and 20 trials.
