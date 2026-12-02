# Experiment DReSP-TADPOLE-P2 — Hidden40 Geometry and Unsupervised t-SNE Sensitivity Analysis

**Status: COMPLETE_AUDITED**

This is a full-cohort descriptive representation analysis of the locked historical checkpoints. Results remain `TRAIN_TEST_OVERLAP_CONTAMINATED` because DReSP retains the historical 17 train–test overlapping patients. No model was trained and no labels entered t-SNE coordinate generation.

## PCA and effective rank

| Model | Space | PC1 | PC1–2 | PC1–5 | Effective rank | Participation ratio | PCs for 95% | |Spearman(PC1, class)| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DReSP | Raw | 0.649 ± 0.041 | 0.986 ± 0.014 | 1.000 ± 0.000 | 2.03 ± 0.12 | 1.86 ± 0.11 | 2.00 ± 0.00 | 0.697 ± 0.092 |
| DReSP | Standardized | 0.686 ± 0.063 | 0.967 ± 0.033 | 0.992 ± 0.013 | 2.17 ± 0.38 | 1.82 ± 0.20 | 2.50 ± 0.92 | 0.888 ± 0.011 |
| SPromptGL | Raw | 0.711 ± 0.131 | 0.976 ± 0.018 | 0.999 ± 0.001 | 1.96 ± 0.39 | 1.73 ± 0.35 | 2.00 ± 0.45 | 0.804 ± 0.104 |
| SPromptGL | Standardized | 0.545 ± 0.090 | 0.825 ± 0.072 | 0.988 ± 0.011 | 3.18 ± 0.53 | 2.55 ± 0.42 | 3.80 ± 0.87 | 0.768 ± 0.106 |

## Formal t-SNE results

| Config | Prep | Perp. | Exag. | LR | SPromptGL 2D Sil. | DReSP 2D Sil. | Δ | W/T/L | SP Trust@15 | DReSP Trust@15 | SP Overlap@15 | DReSP Overlap@15 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | Raw | 15 | 12 | 200 | 0.283 ± 0.150 | 0.584 ± 0.098 | 0.300 | 10/0/0 | 0.9986 | 0.9961 | 0.904 | 0.805 |
| R02 | Raw | 15 | 48 | 200 | 0.309 ± 0.111 | 0.567 ± 0.080 | 0.258 | 10/0/0 | 0.9984 | 0.9950 | 0.902 | 0.797 |
| R03 | Raw | 30 | 12 | 200 | 0.427 ± 0.081 | 0.640 ± 0.106 | 0.213 | 10/0/0 | 0.9989 | 0.9969 | 0.925 | 0.837 |
| R04 | Raw | 30 | 48 | 200 | 0.425 ± 0.074 | 0.625 ± 0.108 | 0.200 | 9/0/1 | 0.9991 | 0.9963 | 0.925 | 0.824 |
| R05 | Raw | 100 | 12 | 200 | 0.481 ± 0.079 | 0.652 ± 0.087 | 0.170 | 9/0/1 | 0.9979 | 0.9971 | 0.866 | 0.828 |
| R06 | Raw | 100 | 48 | 200 | 0.481 ± 0.079 | 0.656 ± 0.089 | 0.175 | 9/0/1 | 0.9978 | 0.9971 | 0.865 | 0.837 |
| Z01 | Standardized | 15 | 12 | 200 | 0.310 ± 0.131 | 0.579 ± 0.100 | 0.269 | 10/0/0 | 0.9975 | 0.9885 | 0.873 | 0.687 |
| Z02 | Standardized | 15 | 48 | 200 | 0.352 ± 0.097 | 0.574 ± 0.097 | 0.222 | 10/0/0 | 0.9972 | 0.9873 | 0.871 | 0.683 |
| Z03 | Standardized | 30 | 12 | 200 | 0.421 ± 0.078 | 0.640 ± 0.109 | 0.219 | 10/0/0 | 0.9979 | 0.9897 | 0.894 | 0.707 |
| Z04 | Standardized | 30 | 48 | 200 | 0.422 ± 0.078 | 0.630 ± 0.119 | 0.208 | 9/0/1 | 0.9977 | 0.9890 | 0.892 | 0.702 |
| Z05 | Standardized | 100 | 12 | 200 | 0.468 ± 0.083 | 0.641 ± 0.092 | 0.172 | 9/0/1 | 0.9975 | 0.9881 | 0.848 | 0.679 |
| Z06 | Standardized | 100 | 48 | 200 | 0.469 ± 0.083 | 0.639 ± 0.096 | 0.171 | 9/0/1 | 0.9974 | 0.9879 | 0.846 | 0.675 |
| L01 | Standardized | 30 | 12 | 100 | 0.416 ± 0.079 | 0.634 ± 0.106 | 0.218 | 10/0/0 | 0.9981 | 0.9900 | 0.895 | 0.708 |
| L02 | Standardized | 30 | 12 | 500 | 0.428 ± 0.087 | 0.648 ± 0.105 | 0.220 | 10/0/0 | 0.9979 | 0.9891 | 0.894 | 0.700 |

The complete trustworthiness and neighborhood-overlap tables at k=15/30 against actual input, common Raw reference, and common Standardized reference are in `formal_summary.csv`. All SDs are population SD across ten folds.

## Seed stability

| Model | Config | Seed | Silhouette mean ± SD | Trustworthiness@15 mean ± SD | Max coordinate difference vs seed 0 |
|---|---|---:|---:|---:|---:|
| DReSP | Z03 | 0 | 0.6401 ± 0.1092 | 0.9897 ± 0.0053 | 0.0000 |
| DReSP | Z03 | 1 | 0.6401 ± 0.1092 | 0.9897 ± 0.0053 | 0.0000 |
| DReSP | Z03 | 2 | 0.6401 ± 0.1092 | 0.9897 ± 0.0053 | 0.0000 |
| DReSP | Z06 | 0 | 0.6391 ± 0.0965 | 0.9879 ± 0.0069 | 0.0000 |
| DReSP | Z06 | 1 | 0.6351 ± 0.0971 | 0.9882 ± 0.0063 | 39.7185 |
| DReSP | Z06 | 2 | 0.6351 ± 0.0971 | 0.9882 ± 0.0063 | 39.7185 |
| SPromptGL | Z03 | 0 | 0.4206 ± 0.0776 | 0.9979 ± 0.0023 | 0.0000 |
| SPromptGL | Z03 | 1 | 0.4206 ± 0.0776 | 0.9979 ± 0.0023 | 0.0000 |
| SPromptGL | Z03 | 2 | 0.4206 ± 0.0776 | 0.9979 ± 0.0023 | 0.0000 |
| SPromptGL | Z06 | 0 | 0.4686 ± 0.0827 | 0.9974 ± 0.0028 | 0.0000 |
| SPromptGL | Z06 | 1 | 0.4675 ± 0.0827 | 0.9975 ± 0.0025 | 29.8407 |
| SPromptGL | Z06 | 2 | 0.4675 ± 0.0827 | 0.9975 ± 0.0025 | 29.8407 |

## Findings and interpretation

- SPromptGL has concentrated covariance spectra. Raw PC1 explains about 71% and its covariance effective rank is about 1.96. Standardization spreads variance somewhat, with PC1 about 54% and effective rank about 3.18. This supports a low effective-dimensionality explanation for the visually narrow embeddings, especially in Raw space.
- The PC1/class-order association is strong in both models, but PCA sign is arbitrary and class means vary by fold. That supports an ordered cross-sectional diagnostic representation description, not longitudinal disease progression.
- SPromptGL remains visually curve-like at perplexity 15, 30, and 100. Lowering early exaggeration affects compactness and 2D silhouette, while its low-rank input remains the primary geometric constraint. t-SNE layouts are not literal projections of variance.
- DReSP 2D Silhouette exceeds SPromptGL in all 14 parameter configurations. This is descriptive ten-fold consistency, with the acknowledged contaminated historical evaluation protocol.
- At the preregistered Z03, DReSP Silhouette is 0.640 ± 0.109 and SPromptGL is 0.421 ± 0.078. DReSP shows lower neighborhood overlap on average. This indicates a separation/neighbor-retention tradeoff. SPromptGL has higher trustworthiness and overlap across much of the grid.
- Z03 is the uniform display recommendation because it was preregistered, has moderate perplexity and early exaggeration, retains high trustworthiness, and avoids selecting a configuration after viewing model scores. Keep Z06 alongside it when documenting P1 comparability.
- P1 Hidden40 Silhouette conclusions are unchanged because the repair affects neighborhood overlap only. Corrected overlap means are shown in `metric_correction.csv`. P1 misnamed neither the standardized Hidden40 metric nor a PCA50 metric for Hidden40 because its preparation path did not apply PCA at 40 dimensions.
- PCA initialization made Z03 coordinates identical across seeds 0/1/2 for both models. Z06 seeds 1 and 2 matched each other and differed from the historical seed-0 cache. These observed coordinate differences are retained as computed.

These findings describe the selected historical checkpoints and cohort. Class separation uses true diagnoses only after unsupervised coordinate generation. The analysis does not estimate uncontaminated generalization, and cross-configuration KL values are not interpreted as a model ranking.

## Metric corrections

| stage             | model     | metric                                     |   old_mean |   new_mean |   old_population_sd |   new_population_sd | reason                                                                                                                                                                                                             | impact                                                                            |
|:------------------|:----------|:-------------------------------------------|-----------:|-----------:|--------------------:|--------------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| CAM240            | SPromptGL | Neighborhood Overlap@15 standardized input |   0.746499 |  0.786667  |           0.0900323 |           0.0854023 | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| CAM240            | DReSP     | Neighborhood Overlap@15 standardized input |   0.4466   |  0.492954  |           0.105071  |           0.10693   | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| Classifier Hidden | SPromptGL | Neighborhood Overlap@15 standardized input |   0.812274 |  0.845697  |           0.0734525 |           0.0669841 | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| Classifier Hidden | DReSP     | Neighborhood Overlap@15 standardized input |   0.627982 |  0.674771  |           0.0958403 |           0.0904441 | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| Logits            | SPromptGL | Neighborhood Overlap@15 standardized input |   0.84553  |  0.867915  |           0.036279  |           0.0350798 | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| Logits            | DReSP     | Neighborhood Overlap@15 standardized input |   0.819309 |  0.841026  |           0.0176501 |           0.0173607 | P1 used StandardScaler Hidden/CAM/Logits input; kneighbors self-query already excluded self and [:,1:] removed an actual nearest neighbor. Corrected deterministic Euclidean top-15 with tie by patient row index. | Corrects neighborhood-preservation metrics only; historical coordinates unchanged |
| CAM240            | SPromptGL | Historical t-SNE KL                        | nan        |  0.117484  |         nan         |           0.0520495 | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |
| Classifier Hidden | SPromptGL | Historical t-SNE KL                        | nan        |  0.0874547 |         nan         |           0.0224863 | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |
| Logits            | SPromptGL | Historical t-SNE KL                        | nan        |  0.0849059 |         nan         |           0.012456  | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |
| CAM240            | DReSP     | Historical t-SNE KL                        | nan        |  0.478672  |         nan         |           0.146634  | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |
| Classifier Hidden | DReSP     | Historical t-SNE KL                        | nan        |  0.185582  |         nan         |           0.0823607 | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |
| Logits            | DReSP     | Historical t-SNE KL                        | nan        |  0.122091  |         nan         |           0.0281362 | Recovered logged KL only after matching the historical model, fold, stage and coordinate record                                                                                                                    | Reported descriptively; not used for cross-model ranking                          |

All three P1 stages were recomputed from cached features and historical coordinates. Raw and standardized Silhouette spaces and high-dimensional versus 2D distance ratios are separately named in `p1_corrected_fold_metrics.csv`.

## Completion

Formal parameter records: 280/280. Additional seed records: 80/80. Total records: 360/360, including 20 historical Z06 coordinates and 340 new t-SNE fits. Figures: 41/41 PNGs. PCA diagnostics: 20 model-folds, Raw and Standardized spaces. See `audits/final_audit.json` for executed checks.

## P1 metric repair results

| Stage | Model | Raw Silhouette | Standardized Silhouette | 2D Silhouette | Corrected Overlap@15 | Trustworthiness@15 | Historical KL |
|---|---|---:|---:|---:|---:|---:|---:|
| CAM240 | SPromptGL | 0.5227 ± 0.1237 | 0.5077 ± 0.1286 | 0.4660 ± 0.0739 | 0.8082 ± 0.1005 | 0.9948 ± 0.0073 | 0.1175 ± 0.0520 |
| CAM240 | DReSP | 0.3086 ± 0.1156 | 0.1671 ± 0.0624 | 0.4301 ± 0.1315 | 0.3565 ± 0.0825 | 0.9190 ± 0.0329 | 0.4787 ± 0.1466 |
| Classifier Hidden | SPromptGL | 0.5618 ± 0.1137 | 0.4877 ± 0.0911 | 0.4686 ± 0.0827 | 0.8169 ± 0.0989 | 0.9960 ± 0.0056 | 0.0875 ± 0.0225 |
| Classifier Hidden | DReSP | 0.7325 ± 0.1075 | 0.6734 ± 0.1283 | 0.6391 ± 0.0965 | 0.5884 ± 0.1027 | 0.9827 ± 0.0093 | 0.1856 ± 0.0824 |
| Logits | SPromptGL | 0.5619 ± 0.1213 | 0.5784 ± 0.1106 | 0.4833 ± 0.0762 | 0.8327 ± 0.0822 | 0.9965 ± 0.0034 | 0.0849 ± 0.0125 |
| Logits | DReSP | 0.7438 ± 0.1018 | 0.7419 ± 0.0992 | 0.6532 ± 0.0774 | 0.8371 ± 0.0170 | 0.9969 ± 0.0009 | 0.1221 ± 0.0281 |

Corrected PC1 class-center ordering was NC–MCI–AD or its reverse in 8/10 SPromptGL folds in Raw space and 8/10 after standardization. DReSP showed 3/10 ordered folds in Raw space and 10/10 after standardization. PCA signs are arbitrary, so only either monotone direction was counted. This is cross-sectional diagnostic ordering evidence.
