# Synthetic distribution measurements

10 methods × 10 scenarios. Each domain has 1,500 rows and 50 input features.
See the [protocol](../../README.md) for the distributions and interpretation.
The [JSON records](benchmark_results.json) include all three measures before and after alignment,
bandwidths, parameters and elapsed times.

Read small baselines and projected features with care. Changes in scale and dimension
can affect the distances, and small denominators magnify percentage changes.
The percentages below are rounded to one decimal place. Each cell links to its PCA plot.

| Scenario | Source and target pair | Initial MMD² | Initial energy distance | Initial Mahalanobis distance |
| --- | --- | ---: | ---: | ---: |
| 01 | Standard Normal | 0.00051543 | 0.11394 | 0.25709 |
| 02 | Uniform | 0.00040787 | 0.05728 | 0.22181 |
| 03 | Normal (Different Means) | 0.83956 | 11.088 | 70.644 |
| 04 | Exponential | 0.00041025 | 0.10474 | 0.21156 |
| 05 | Normal (Different SD) | 0.12448 | 2.0344 | 0.23869 |
| 06 | Poisson | 0.77222 | 7.893 | 19.091 |
| 07 | Student-t | 0.0038173 | 0.27264 | 0.26203 |
| 08 | Binomial | 0.75789 | 5.8781 | 19.376 |
| 09 | Normal (Target SD 3) | 0.1006 | 2.1761 | 0.2388 |
| 10 | Normal + Cauchy | 0.29914 | 5.8418 | 0.26447 |

## MMD² change

Each value is 100 × (1 − after / before). Negative values indicate an increase.
A zero baseline has no defined percentage.

| Method | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TCA | [100.0%](pic/tca_dist_1.png) | [100.0%](pic/tca_dist_2.png) | [100.0%](pic/tca_dist_3.png) | [100.0%](pic/tca_dist_4.png) | [100.0%](pic/tca_dist_5.png) | [100.0%](pic/tca_dist_6.png) | [100.0%](pic/tca_dist_7.png) | [100.0%](pic/tca_dist_8.png) | [100.0%](pic/tca_dist_9.png) | [100.0%](pic/tca_dist_10.png) |
| SA | [-531.7%](pic/sa_dist_1.png) | [-33,962.1%](pic/sa_dist_2.png) | [100.0%](pic/sa_dist_3.png) | [-566.6%](pic/sa_dist_4.png) | [99.5%](pic/sa_dist_5.png) | [100.0%](pic/sa_dist_6.png) | [62.8%](pic/sa_dist_7.png) | [100.0%](pic/sa_dist_8.png) | [99.9%](pic/sa_dist_9.png) | [100.0%](pic/sa_dist_10.png) |
| MIDA | [99.7%](pic/mida_dist_1.png) | [77.2%](pic/mida_dist_2.png) | [100.0%](pic/mida_dist_3.png) | [92.4%](pic/mida_dist_4.png) | [100.0%](pic/mida_dist_5.png) | [100.0%](pic/mida_dist_6.png) | [100.0%](pic/mida_dist_7.png) | [100.0%](pic/mida_dist_8.png) | [100.0%](pic/mida_dist_9.png) | [100.0%](pic/mida_dist_10.png) |
| RD | [12.5%](pic/rd_dist_1.png) | [-243,452.6%](pic/rd_dist_2.png) | [39.8%](pic/rd_dist_3.png) | [-121,664.1%](pic/rd_dist_4.png) | [0.1%](pic/rd_dist_5.png) | [-57.5%](pic/rd_dist_6.png) | [-0.7%](pic/rd_dist_7.png) | [-82.4%](pic/rd_dist_8.png) | [≈0%](pic/rd_dist_9.png) | [≈0%](pic/rd_dist_10.png) |
| CORAL | [18.5%](pic/coral_dist_1.png) | [-3,337.9%](pic/coral_dist_2.png) | [-2.2%](pic/coral_dist_3.png) | [-969.3%](pic/coral_dist_4.png) | [99.9%](pic/coral_dist_5.png) | [58.5%](pic/coral_dist_6.png) | [89.7%](pic/coral_dist_7.png) | [1.9%](pic/coral_dist_8.png) | [99.5%](pic/coral_dist_9.png) | [33.4%](pic/coral_dist_10.png) |
| GFK | [78.9%](pic/gfk_dist_1.png) | [65.2%](pic/gfk_dist_2.png) | [49.2%](pic/gfk_dist_3.png) | [36.1%](pic/gfk_dist_4.png) | [70.2%](pic/gfk_dist_5.png) | [28.6%](pic/gfk_dist_6.png) | [69.2%](pic/gfk_dist_7.png) | [15.2%](pic/gfk_dist_8.png) | [70.5%](pic/gfk_dist_9.png) | [49.8%](pic/gfk_dist_10.png) |
| ART | [75.6%](pic/art_dist_1.png) | [73.3%](pic/art_dist_2.png) | [100.0%](pic/art_dist_3.png) | [66.4%](pic/art_dist_4.png) | [100.0%](pic/art_dist_5.png) | [100.0%](pic/art_dist_6.png) | [97.5%](pic/art_dist_7.png) | [100.0%](pic/art_dist_8.png) | [99.7%](pic/art_dist_9.png) | [33.4%](pic/art_dist_10.png) |
| PT | [75.6%](pic/pt_dist_1.png) | [73.3%](pic/pt_dist_2.png) | [100.0%](pic/pt_dist_3.png) | [66.4%](pic/pt_dist_4.png) | [100.0%](pic/pt_dist_5.png) | [100.0%](pic/pt_dist_6.png) | [97.5%](pic/pt_dist_7.png) | [100.0%](pic/pt_dist_8.png) | [99.7%](pic/pt_dist_9.png) | [33.4%](pic/pt_dist_10.png) |
| OT | [-6,917.3%](pic/ot_dist_1.png) | [-8,260.5%](pic/ot_dist_2.png) | [100.0%](pic/ot_dist_3.png) | [-6,253.0%](pic/ot_dist_4.png) | [99.3%](pic/ot_dist_5.png) | [98.2%](pic/ot_dist_6.png) | [-591.2%](pic/ot_dist_7.png) | [99.3%](pic/ot_dist_8.png) | [-15.0%](pic/ot_dist_9.png) | [42.2%](pic/ot_dist_10.png) |
| M3D | [98.8%](pic/m3d_dist_1.png) | [4.0%](pic/m3d_dist_2.png) | [100.0%](pic/m3d_dist_3.png) | [98.9%](pic/m3d_dist_4.png) | [100.0%](pic/m3d_dist_5.png) | [100.0%](pic/m3d_dist_6.png) | [100.0%](pic/m3d_dist_7.png) | [100.0%](pic/m3d_dist_8.png) | [100.0%](pic/m3d_dist_9.png) | [100.0%](pic/m3d_dist_10.png) |

## Energy distance change

Each value is 100 × (1 − after / before). Negative values indicate an increase.
A zero baseline has no defined percentage.

| Method | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TCA | [93.6%](pic/tca_dist_1.png) | [86.8%](pic/tca_dist_2.png) | [99.9%](pic/tca_dist_3.png) | [93.2%](pic/tca_dist_4.png) | [93.7%](pic/tca_dist_5.png) | [98.5%](pic/tca_dist_6.png) | [95.2%](pic/tca_dist_7.png) | [99.9%](pic/tca_dist_8.png) | [95.2%](pic/tca_dist_9.png) | [98.2%](pic/tca_dist_10.png) |
| SA | [-597.8%](pic/sa_dist_1.png) | [-1,116.6%](pic/sa_dist_2.png) | [93.2%](pic/sa_dist_3.png) | [-509.8%](pic/sa_dist_4.png) | [63.8%](pic/sa_dist_5.png) | [90.6%](pic/sa_dist_6.png) | [-168.9%](pic/sa_dist_7.png) | [88.3%](pic/sa_dist_8.png) | [66.0%](pic/sa_dist_9.png) | [94.0%](pic/sa_dist_10.png) |
| MIDA | [64.8%](pic/mida_dist_1.png) | [28.1%](pic/mida_dist_2.png) | [99.9%](pic/mida_dist_3.png) | [47.6%](pic/mida_dist_4.png) | [75.0%](pic/mida_dist_5.png) | [94.3%](pic/mida_dist_6.png) | [77.6%](pic/mida_dist_7.png) | [99.6%](pic/mida_dist_8.png) | [80.6%](pic/mida_dist_9.png) | [94.8%](pic/mida_dist_10.png) |
| RD | [3.9%](pic/rd_dist_1.png) | [-4,323.5%](pic/rd_dist_2.png) | [16.7%](pic/rd_dist_3.png) | [-2,718.7%](pic/rd_dist_4.png) | [≈0%](pic/rd_dist_5.png) | [-28.1%](pic/rd_dist_6.png) | [-0.5%](pic/rd_dist_7.png) | [-42.5%](pic/rd_dist_8.png) | [≈0%](pic/rd_dist_9.png) | [≈0%](pic/rd_dist_10.png) |
| CORAL | [5.9%](pic/coral_dist_1.png) | [-356.6%](pic/coral_dist_2.png) | [-0.8%](pic/coral_dist_3.png) | [-162.5%](pic/coral_dist_4.png) | [96.2%](pic/coral_dist_5.png) | [36.8%](pic/coral_dist_6.png) | [57.5%](pic/coral_dist_7.png) | [0.9%](pic/coral_dist_8.png) | [91.6%](pic/coral_dist_9.png) | [-519.2%](pic/coral_dist_10.png) |
| GFK | [31.3%](pic/gfk_dist_1.png) | [24.3%](pic/gfk_dist_2.png) | [18.8%](pic/gfk_dist_3.png) | [12.0%](pic/gfk_dist_4.png) | [18.4%](pic/gfk_dist_5.png) | [10.1%](pic/gfk_dist_6.png) | [20.8%](pic/gfk_dist_7.png) | [3.0%](pic/gfk_dist_8.png) | [18.4%](pic/gfk_dist_9.png) | [23.4%](pic/gfk_dist_10.png) |
| ART | [28.7%](pic/art_dist_1.png) | [24.8%](pic/art_dist_2.png) | [99.3%](pic/art_dist_3.png) | [22.8%](pic/art_dist_4.png) | [97.2%](pic/art_dist_5.png) | [98.2%](pic/art_dist_6.png) | [68.1%](pic/art_dist_7.png) | [98.3%](pic/art_dist_8.png) | [93.5%](pic/art_dist_9.png) | [-548.4%](pic/art_dist_10.png) |
| PT | [28.7%](pic/pt_dist_1.png) | [24.8%](pic/pt_dist_2.png) | [99.3%](pic/pt_dist_3.png) | [22.8%](pic/pt_dist_4.png) | [97.2%](pic/pt_dist_5.png) | [98.2%](pic/pt_dist_6.png) | [68.1%](pic/pt_dist_7.png) | [98.3%](pic/pt_dist_8.png) | [93.5%](pic/pt_dist_9.png) | [-548.4%](pic/pt_dist_10.png) |
| OT | [-900.0%](pic/ot_dist_1.png) | [-958.7%](pic/ot_dist_2.png) | [81.9%](pic/ot_dist_3.png) | [-741.5%](pic/ot_dist_4.png) | [45.4%](pic/ot_dist_5.png) | [58.2%](pic/ot_dist_6.png) | [-331.9%](pic/ot_dist_7.png) | [62.6%](pic/ot_dist_8.png) | [-16.5%](pic/ot_dist_9.png) | [28.3%](pic/ot_dist_10.png) |
| M3D | [53.7%](pic/m3d_dist_1.png) | [8.5%](pic/m3d_dist_2.png) | [99.5%](pic/m3d_dist_3.png) | [51.6%](pic/m3d_dist_4.png) | [97.5%](pic/m3d_dist_5.png) | [99.2%](pic/m3d_dist_6.png) | [81.9%](pic/m3d_dist_7.png) | [99.0%](pic/m3d_dist_8.png) | [97.6%](pic/m3d_dist_9.png) | [93.9%](pic/m3d_dist_10.png) |

## Mahalanobis distance change

Each value is 100 × (1 − after / before). Negative values indicate an increase.
A zero baseline has no defined percentage.

| Method | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TCA | [100.0%](pic/tca_dist_1.png) | [99.9%](pic/tca_dist_2.png) | [100.0%](pic/tca_dist_3.png) | [100.0%](pic/tca_dist_4.png) | [100.0%](pic/tca_dist_5.png) | [100.0%](pic/tca_dist_6.png) | [100.0%](pic/tca_dist_7.png) | [100.0%](pic/tca_dist_8.png) | [100.0%](pic/tca_dist_9.png) | [100.0%](pic/tca_dist_10.png) |
| SA | [100.0%](pic/sa_dist_1.png) | [100.0%](pic/sa_dist_2.png) | [100.0%](pic/sa_dist_3.png) | [100.0%](pic/sa_dist_4.png) | [100.0%](pic/sa_dist_5.png) | [100.0%](pic/sa_dist_6.png) | [100.0%](pic/sa_dist_7.png) | [100.0%](pic/sa_dist_8.png) | [100.0%](pic/sa_dist_9.png) | [100.0%](pic/sa_dist_10.png) |
| MIDA | [99.9%](pic/mida_dist_1.png) | [100.0%](pic/mida_dist_2.png) | [100.0%](pic/mida_dist_3.png) | [99.4%](pic/mida_dist_4.png) | [100.0%](pic/mida_dist_5.png) | [100.0%](pic/mida_dist_6.png) | [100.0%](pic/mida_dist_7.png) | [100.0%](pic/mida_dist_8.png) | [100.0%](pic/mida_dist_9.png) | [100.0%](pic/mida_dist_10.png) |
| RD | [-8.5%](pic/rd_dist_1.png) | [-8,388.7%](pic/rd_dist_2.png) | [24.6%](pic/rd_dist_3.png) | [-4,845.4%](pic/rd_dist_4.png) | [12.1%](pic/rd_dist_5.png) | [-41.4%](pic/rd_dist_6.png) | [-14.0%](pic/rd_dist_7.png) | [-66.9%](pic/rd_dist_8.png) | [0.1%](pic/rd_dist_9.png) | [-0.3%](pic/rd_dist_10.png) |
| CORAL | [-1.9%](pic/coral_dist_1.png) | [-594.7%](pic/coral_dist_2.png) | [-0.8%](pic/coral_dist_3.png) | [-307.4%](pic/coral_dist_4.png) | [-18.4%](pic/coral_dist_5.png) | [49.0%](pic/coral_dist_6.png) | [-3.0%](pic/coral_dist_7.png) | [-0.1%](pic/coral_dist_8.png) | [-2.4%](pic/coral_dist_9.png) | [-9.2%](pic/coral_dist_10.png) |
| GFK | [54.7%](pic/gfk_dist_1.png) | [50.4%](pic/gfk_dist_2.png) | [33.6%](pic/gfk_dist_3.png) | [30.5%](pic/gfk_dist_4.png) | [43.7%](pic/gfk_dist_5.png) | [33.2%](pic/gfk_dist_6.png) | [47.2%](pic/gfk_dist_7.png) | [31.6%](pic/gfk_dist_8.png) | [43.0%](pic/gfk_dist_9.png) | [36.2%](pic/gfk_dist_10.png) |
| ART | [100.0%](pic/art_dist_1.png) | [100.0%](pic/art_dist_2.png) | [100.0%](pic/art_dist_3.png) | [100.0%](pic/art_dist_4.png) | [100.0%](pic/art_dist_5.png) | [100.0%](pic/art_dist_6.png) | [100.0%](pic/art_dist_7.png) | [100.0%](pic/art_dist_8.png) | [100.0%](pic/art_dist_9.png) | [100.0%](pic/art_dist_10.png) |
| PT | [100.0%](pic/pt_dist_1.png) | [100.0%](pic/pt_dist_2.png) | [100.0%](pic/pt_dist_3.png) | [100.0%](pic/pt_dist_4.png) | [100.0%](pic/pt_dist_5.png) | [100.0%](pic/pt_dist_6.png) | [100.0%](pic/pt_dist_7.png) | [100.0%](pic/pt_dist_8.png) | [100.0%](pic/pt_dist_9.png) | [100.0%](pic/pt_dist_10.png) |
| OT | [100.0%](pic/ot_dist_1.png) | [100.0%](pic/ot_dist_2.png) | [100.0%](pic/ot_dist_3.png) | [100.0%](pic/ot_dist_4.png) | [100.0%](pic/ot_dist_5.png) | [100.0%](pic/ot_dist_6.png) | [100.0%](pic/ot_dist_7.png) | [100.0%](pic/ot_dist_8.png) | [100.0%](pic/ot_dist_9.png) | [100.0%](pic/ot_dist_10.png) |
| M3D | [100.0%](pic/m3d_dist_1.png) | [100.0%](pic/m3d_dist_2.png) | [100.0%](pic/m3d_dist_3.png) | [100.0%](pic/m3d_dist_4.png) | [100.0%](pic/m3d_dist_5.png) | [100.0%](pic/m3d_dist_6.png) | [100.0%](pic/m3d_dist_7.png) | [100.0%](pic/m3d_dist_8.png) | [100.0%](pic/m3d_dist_9.png) | [100.0%](pic/m3d_dist_10.png) |

## Elapsed time

Each call was timed once. The median summarizes the selected scenarios,
which use different distributions. Timing excludes parameter preparation,
distance calculations and plotting. Other workers can affect elapsed time.

| Method | Median (ms) | Minimum (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: |
| TCA | 291.88 | 260.92 | 299.48 |
| SA | 3.92 | 3.81 | 4.28 |
| MIDA | 248.82 | 230.83 | 257.61 |
| RD | 1.39 | 1.10 | 3.57 |
| CORAL | 0.73 | 0.64 | 0.77 |
| GFK | 4.78 | 4.61 | 5.03 |
| ART | 3.23 | 2.03 | 4.52 |
| PT | 0.78 | 0.62 | 0.88 |
| OT | 19.58 | 13.35 | 1148.04 |
| M3D | 2627.94 | 2570.18 | 2707.33 |

## Run environment

- Darwin 27.2.0 on arm64. Worker count = 4.
- Python 3.13.9, NumPy 2.1.3, SciPy 1.15.3,
  scikit-learn 1.6.1, Matplotlib 3.10.0.
