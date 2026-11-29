# Experiment 83.9.1 — TADPOLE S02 Fold 4 cumulative overlap and DPSL scope comparison

## A. STATUS

`COMPLETE`. Four new Fold 4 trainings, inheritance verification, scope checks, checkpoint replay, and author log audit are PASS. Every four-group 598-patient metric is labeled `TRAIN_TEST_OVERLAP_CONTAMINATED`. Performance is descriptive only.

## B. Actual path and GPU

- Formal directory: `/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap`
- GPU: PPU-ZW810E, one physical device, 98 GB class memory, PyTorch 2.9.0, worker count 1.
- Historical sources are archived under `/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap/history` and copied into group folders with SHA records. No historical checkpoint was rebuilt from CSV.

## C. Paper and repository source review

The review covers GFR, CAM, PEN, RES, GCN, DARG, DPSL SCMR-DA-SRPE, losses, optimizer schedules, TADPOLE dimensions and author log fields. References are [MICCAI 2025 paper](https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf), [author repository](https://github.com/wanxixi11/SPromptGL), [SABER ABIDE history](https://github.com/tangaii/SPromptGL), and [SABER TADPOLE history](https://github.com/tangaii/sp). Function-level notes and source hashes are in `audits/source_review.md`.

## D. Data and split identity

Data SHA256 `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`, split SHA256 `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`. The cohort is 598 patients with NC/MCI/AD 209/315/74, six input widths 145/148/3/36/24/9, total input 365 and CAM width 240. The locked protocol is seed 0, StratifiedKFold with shuffle and random_state 10, `val_idx == test_idx`, 450 epoch maximum, `wait > 200`, and first strict test ACC Best selection.

## E. Fold 4 target identity

| CSV row | 0-based index | RID | true label | in original train | in original test |
|---:|---:|---:|---:|---:|---:|
| 270 | 269 | 2373 | 1 | False | True |
| 324 | 323 | 4356 | 1 | False | True |
| 357 | 356 | 4515 | 1 | False | True |
| 558 | 557 | 4949 | 2 | False | True |

All four are in the original Fold 4 test set and absent from the original 538 training members. A1/A2 have 542 DARG members. B1/B2 have 541.

## F. Four formal groups

| Group | Fold 4 additions | DARG members | DPSL legal labels | added residual |
|---|---|---:|---|---|
| A1 | 269, 323, 356, 557 | 542 | original 538 | zero |
| A2 | 269, 323, 356, 557 | 542 | extended 542 | allowed |
| B1 | 323, 356, 557 | 541 | original 538 | zero |
| B2 | 323, 356, 557 | 541 | extended 541 | allowed |

Folds 1,2,3,5,6,8,9 inherit S02. Fold 7 and Fold 10 inherit E83.9 G1 for suffix 1 and E83.9 G2 for suffix 2. Fold 4 is the only new training position.

## G. S02 initialization and warmup/RNG pairing

`audits/warmup_pairing.json` and the read-only `audits/warmup_pairing_postcheck.json` are PASS for all four groups. The postcheck confirms non-null initial model, optimizer and RNG SHA for all ten warmup identity fields. Each group uses the original Fold 4 members through epoch 10, S02 initial model/optimizer/RNG identity, ten historical warmup log records, and the same epoch-10 boundary. Relation sampling leaves RNG unchanged. The A pair and B pair share the corresponding warmup state and relation-pair identity. The formal checkpoints record the sealed implementation hash.

## H. DARG members and relation pairs

Each new Fold 4 uses original train rows followed by the registered additions in the declared order. Each group generates 4096 pairs with 2048 same-class and 2048 different-class pairs, all from its extended members. Pair hashes and per-target participation counts are in `audits/warmup_pairing.json`, the fold audits, and `results/target_patient_changes.csv`.

## I. DPSL legal scope and residual checks

A1/B1 use the original 538 legal rows. Their added rows have zero residual components and Full equals Native exactly. Changing added labels leaves their DPSL label objective and gradients unchanged. A2/B2 use the extended legal rows. Added rows are allowed and finite. Residual cap is 0.08 and shared gradient cap is 0.001. Other test labels are isolated from the DPSL label objective in all four preflight checks. Formal replay confirms Residual-Off equals Native.

## J. Formal training 4/4

| Group | Fold | status | Best epoch | Latest epoch | ACC | AUC_original | correct |
|---|---:|---|---:|---:|---:|---:|---:|
| A1 | 4 | TRAINED | 55 | 256 | 93.33% | 96.11% | 56 |
| A2 | 4 | TRAINED | 86 | 287 | 93.33% | 95.55% | 56 |
| B1 | 4 | TRAINED | 179 | 380 | 93.33% | 96.11% | 56 |
| B2 | 4 | TRAINED | 95 | 296 | 90.00% | 93.88% | 54 |

No inherited fold is labeled as new formal training.

## K. Complete ten-fold metrics

AUC_original is the original hard one-hot macro OVR metric. Values are mean ± population SD across ten folds.

| Group | ACC | AUC_original | correct / 598 | NC / MCI / AD correct |
|---|---:|---:|---:|---:|
| R0 | 93.47±3.03% | 94.43±3.13% | 559/598 | 203/291/65 |
| A1 | 94.65±1.64% | 95.91±1.71% | 566/598 | 200/296/70 |
| A2 | 94.81±1.76% | 96.11±1.78% | 567/598 | 202/295/70 |
| B1 | 94.65±1.64% | 95.91±1.71% | 566/598 | 200/296/70 |
| B2 | 94.48±2.25% | 95.94±1.90% | 565/598 | 202/293/70 |

Fold-level metrics for the four formal groups follow. The overlap count is group specific. A has 14 declared overlap patients. B has 13.

| Group | Fold | source status | test n | ACC | AUC_original | correct | overlap n |
|---|---:|---|---:|---:|---:|---:|---:|
| A1 | 1 | INHERITED_S02 | 60 | 96.67% | 98.22% | 58 | 0 |
| A1 | 2 | INHERITED_S02 | 60 | 93.33% | 96.21% | 56 | 0 |
| A1 | 3 | INHERITED_S02 | 60 | 95.00% | 96.71% | 57 | 0 |
| A1 | 4 | NEW_FORMAL | 60 | 93.33% | 96.11% | 56 | 4 |
| A1 | 5 | INHERITED_S02 | 60 | 95.00% | 95.52% | 57 | 0 |
| A1 | 6 | INHERITED_S02 | 60 | 98.33% | 98.63% | 59 | 0 |
| A1 | 7 | INHERITED_E839 | 60 | 93.33% | 95.33% | 56 | 6 |
| A1 | 8 | INHERITED_S02 | 60 | 93.33% | 92.35% | 56 | 0 |
| A1 | 9 | INHERITED_S02 | 59 | 93.22% | 94.33% | 55 | 0 |
| A1 | 10 | INHERITED_E839 | 59 | 94.92% | 95.65% | 56 | 4 |
| A2 | 1 | INHERITED_S02 | 60 | 96.67% | 98.22% | 58 | 0 |
| A2 | 2 | INHERITED_S02 | 60 | 93.33% | 96.21% | 56 | 0 |
| A2 | 3 | INHERITED_S02 | 60 | 95.00% | 96.71% | 57 | 0 |
| A2 | 4 | NEW_FORMAL | 60 | 93.33% | 95.55% | 56 | 4 |
| A2 | 5 | INHERITED_S02 | 60 | 95.00% | 95.52% | 57 | 0 |
| A2 | 6 | INHERITED_S02 | 60 | 98.33% | 98.63% | 59 | 0 |
| A2 | 7 | INHERITED_E839 | 60 | 96.67% | 97.67% | 58 | 6 |
| A2 | 8 | INHERITED_S02 | 60 | 93.33% | 92.35% | 56 | 0 |
| A2 | 9 | INHERITED_S02 | 59 | 93.22% | 94.33% | 55 | 0 |
| A2 | 10 | INHERITED_E839 | 59 | 93.22% | 95.92% | 55 | 4 |
| B1 | 1 | INHERITED_S02 | 60 | 96.67% | 98.22% | 58 | 0 |
| B1 | 2 | INHERITED_S02 | 60 | 93.33% | 96.21% | 56 | 0 |
| B1 | 3 | INHERITED_S02 | 60 | 95.00% | 96.71% | 57 | 0 |
| B1 | 4 | NEW_FORMAL | 60 | 93.33% | 96.11% | 56 | 3 |
| B1 | 5 | INHERITED_S02 | 60 | 95.00% | 95.52% | 57 | 0 |
| B1 | 6 | INHERITED_S02 | 60 | 98.33% | 98.63% | 59 | 0 |
| B1 | 7 | INHERITED_E839 | 60 | 93.33% | 95.33% | 56 | 6 |
| B1 | 8 | INHERITED_S02 | 60 | 93.33% | 92.35% | 56 | 0 |
| B1 | 9 | INHERITED_S02 | 59 | 93.22% | 94.33% | 55 | 0 |
| B1 | 10 | INHERITED_E839 | 59 | 94.92% | 95.65% | 56 | 4 |
| B2 | 1 | INHERITED_S02 | 60 | 96.67% | 98.22% | 58 | 0 |
| B2 | 2 | INHERITED_S02 | 60 | 93.33% | 96.21% | 56 | 0 |
| B2 | 3 | INHERITED_S02 | 60 | 95.00% | 96.71% | 57 | 0 |
| B2 | 4 | NEW_FORMAL | 60 | 90.00% | 93.88% | 54 | 3 |
| B2 | 5 | INHERITED_S02 | 60 | 95.00% | 95.52% | 57 | 0 |
| B2 | 6 | INHERITED_S02 | 60 | 98.33% | 98.63% | 59 | 0 |
| B2 | 7 | INHERITED_E839 | 60 | 96.67% | 97.67% | 58 | 6 |
| B2 | 8 | INHERITED_S02 | 60 | 93.33% | 92.35% | 56 | 0 |
| B2 | 9 | INHERITED_S02 | 59 | 93.22% | 94.33% | 55 | 0 |
| B2 | 10 | INHERITED_E839 | 59 | 93.22% | 95.92% | 55 | 4 |

R0 is the read-only S02 reference and is separately labeled `S02_HISTORICAL_REFERENCE` in the CSV outputs.

## L. Relative to S02 and E83.9 historical groups

S02 is `R0` in the summary. E83.9 historical full-cohort references are H1=G1 and H2=G2 in `results/history_reference_metrics.json`. The 598-patient increments are listed in `results/paired_contrasts.csv`.

| Comparison | ACC delta | AUC_original delta | correct delta |
|---|---:|---:|---:|
| A2-A1 | 0.001638 | 0.002050 | 1 |
| B2-B1 | -0.001695 | 0.000380 | -1 |
| A1-B1 | 0.000000 | 0.000000 | 0 |
| A2-B2 | 0.003333 | 0.001671 | 2 |
| (A2-A1)-(B2-B1) | 0.003333 | 0.001671 | 2 |
| A1-S02 | 0.011723 | 0.014717 | 7 |
| A2-S02 | 0.013362 | 0.016768 | 8 |
| B1-S02 | 0.011723 | 0.014717 | 7 |
| B2-S02 | 0.010028 | 0.015097 | 6 |
| A1-E83.9-G1 | 0.001667 | 0.003089 | 1 |
| A2-E83.9-G1 | 0.003305 | 0.005139 | 2 |
| B1-E83.9-G1 | 0.001667 | 0.003089 | 1 |
| B2-E83.9-G1 | -0.000028 | 0.003469 | 0 |
| A1-E83.9-G2 | 0.000028 | 0.000485 | 0 |
| A2-E83.9-G2 | 0.001667 | 0.002535 | 1 |
| B1-E83.9-G2 | 0.000028 | 0.000485 | 0 |
| B2-E83.9-G2 | -0.001667 | 0.000865 | -1 |

## M. Requested paired contrasts

A2−A1, B2−B1, A1−B1, A2−B2 and `(A2−A1)−(B2−B1)` are the first five rows in `results/paired_contrasts.csv`. They are exploratory paired comparisons under overlap contamination.

## N. Fold 4 patient-level results

| row | index | RID | true | S02 | A1 | A2 | B1 | B2 | A1/A2/B1/B2 Native→Full changed | DARG pair occurrences A1/A2/B1/B2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 270 | 269 | 2373 | 1 | 2 | 1 | 1 | 2 | 2 | False/False/False/False | 14/14/0/0 |
| 324 | 323 | 4356 | 1 | 0 | 1 | 1 | 1 | 1 | False/False/False/False | 4/4/2/2 |
| 357 | 356 | 4515 | 1 | 2 | 1 | 1 | 1 | 1 | False/False/False/False | 12/12/22/22 |
| 558 | 557 | 4949 | 2 | 1 | 2 | 2 | 2 | 2 | False/False/False/False | 19/19/13/13 |

Full and Native probabilities, residual ratios, legal-supervision flags and correction/damage flags are in `results/target_patient_changes.csv`.

## O. Fold 7/10 inheritance

| group | fold | source | Best SHA256 | prediction SHA256 | check |
|---|---:|---|---|---|---|
| A1 | 7 | E83.9 G1 | 712c661dd06586dea6cbbcbb3432fa4d17ae6b1d3204f23ef134351538e866f5 | caa0e4d426455513e724f67f667cf120f403b3217f4ef259186b2b39d84f3570 | PASS |
| A1 | 10 | E83.9 G1 | 70dc6f9fcfc1f733af27a3be6b2f9a6b96a65022168d7a8313b04f8cec547a4f | eac23e8f72c842a5191aa0339d19c3ff41799e2a4ad61f092049a413841bb3b2 | PASS |
| A2 | 7 | E83.9 G2 | 318418034b3ceb328a095868a6e5040c2c3dff9accd12513d228d3acd7579dda | d550ca877c1df96fc948f1ec49324e249fc9b8f5eaaa782fce52b3d2e6997a49 | PASS |
| A2 | 10 | E83.9 G2 | a1f6d68e386657cd288fee8bf5a2d4530d9d7d48ed8d36205e9d578533a03a17 | 5aaa80952b147c423fae070f44e461d0c6f01a31e24b29b5edf903e33301e359 | PASS |
| B1 | 7 | E83.9 G1 | 712c661dd06586dea6cbbcbb3432fa4d17ae6b1d3204f23ef134351538e866f5 | caa0e4d426455513e724f67f667cf120f403b3217f4ef259186b2b39d84f3570 | PASS |
| B1 | 10 | E83.9 G1 | 70dc6f9fcfc1f733af27a3be6b2f9a6b96a65022168d7a8313b04f8cec547a4f | eac23e8f72c842a5191aa0339d19c3ff41799e2a4ad61f092049a413841bb3b2 | PASS |
| B2 | 7 | E83.9 G2 | 318418034b3ceb328a095868a6e5040c2c3dff9accd12513d228d3acd7579dda | d550ca877c1df96fc948f1ec49324e249fc9b8f5eaaa782fce52b3d2e6997a49 | PASS |
| B2 | 10 | E83.9 G2 | a1f6d68e386657cd288fee8bf5a2d4530d9d7d48ed8d36205e9d578533a03a17 | 5aaa80952b147c423fae070f44e461d0c6f01a31e24b29b5edf903e33301e359 | PASS |

All 36 inherited group-fold positions pass source artifact SHA and test-index identity checks. The full inheritance record is `audits/inheritance_audit.json`.

## P. DARG mechanism audit

The sealed S02 DARG contract remains in force, including Cognitive-Test anchor index 4, target gate probability 0.99 with scale 0.01, other gate probabilities 0.1 with scale 0.01, double gate, Direct scale 0.02, GRL 0.03, relation BCE 0.05, conditional adversarial 0.01, preservation 0.01, and Paper-ALoss 0.01 from epoch 11. Each preflight group reports nonzero finite DARG relation gradients. The fold audits retain edge, gate, direct-message and relation-quality diagnostics.

## Q. DPSL Native/Full correction and damage

| comparison | corrected | damaged | net correct delta |
|---|---:|---:|---:|
| A1-S02 | 15 | 8 | 7 |
| A2-S02 | 15 | 7 | 8 |
| B1-S02 | 14 | 7 | 7 |
| B2-S02 | 14 | 8 | 6 |

The four target rows' Native→Full flags are explicit in `results/target_patient_changes.csv`. A1/B1 residual masking is exact. A2/B2 residual permission does not imply a hard-label correction.

## R. Best/Latest independent replay

`audits/checkpoint_replay.json` is `PASS`. Best replay is exact for all four new Fold 4 checkpoints. Latest model and optimizer restore succeeds for all four. Deterministic next-step hashes match within each Latest replay. The 144 inherited artifact records pass SHA verification.

## S. Author-format logs

`audits/log_format_audit.json` is `PASS`. Logs preserve Counter boundaries, field order, three `trn-loss-MF` fields, real train/validation AUC and ACC, four decimals and `/450`. Fold 4 lines come from real training records. Inherited blocks come from their archived S02 or E83.9 logs.

## T. Audit files and handoff

- Results: `results/group_summary.csv`, `results/fold_metrics.csv`, `results/oof_predictions.csv`, `results/target_patient_changes.csv`, `results/paired_contrasts.csv`
- Audits: `audits/preflight.json`, `audits/membership_audit.json`, `audits/warmup_pairing.json`, `audits/warmup_pairing_postcheck.json`, `audits/dpsl_scope_audit.json`, `audits/checkpoint_replay.json`, `audits/log_format_audit.json`, `audits/final_audit.json`
- Logs: `logs/R0_result_Tadpole.txt`, `logs/A1_result_Tadpole.txt`, `logs/A2_result_Tadpole.txt`, `logs/B1_result_Tadpole.txt`, `logs/B2_result_Tadpole.txt`
- Handoff was appended to `/model/spromptgl/experiment/handoff.md` once and read back with one section marker. Recovery command: `cd /data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap && python code/run_e8385.py --groups A1 A2 B1 B2 --folds 4 --workers 1`.

## U. Final scientific conclusion

The four formal groups measure sensitivity to Fold 4 cumulative membership and DPSL legal supervision under explicit training–test overlap. The full 598-patient results are contaminated by the declared overlap and by the historical test-index Best rule. They are descriptive sensitivity results. S02 remains the read-only baseline. The experiment does not establish unbiased generalization or a clean paper reproduction, even where an observed metric is near the paper reference. Any change in A2−A1 or B2−B1 is interpreted jointly with the DARG membership change and the declared supervision scope.
