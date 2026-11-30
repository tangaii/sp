# Experiment 83.9.5 — TADPOLE Six-Group E83.9.3 Cumulative Overlap

All formal results carry `TRAIN_TEST_OVERLAP_CONTAMINATED`. The experiment intentionally adds original test patients to training in Fold 8 and/or Fold 9. Results measure sensitivity to that overlap under the E83.9.3 protocol and do not establish clean independent generalization.

## Formal group summary

| Group | ACC mean ± population SD | AUC_original mean ± population SD | AUC_probability mean ± population SD | OOF correct | NC/MCI/AD correct | Best epochs | Latest epochs |
|---|---:|---:|---:|---:|---:|---|---|
| G1 | 94.3220% ± 1.5103% | 95.6839% ± 2.0018% | 97.7005% ± 1.0560% | 564/598 | 201/294/69 | [61, 34, 184, 55, 196, 52, 229, 189, 46, 252] | [262, 235, 385, 256, 397, 253, 430, 390, 247, 450] |
| G2 | 94.4887% ± 1.4838% | 95.6047% ± 2.0113% | 97.3834% ± 1.3092% | 565/598 | 202/295/68 | [61, 34, 184, 55, 196, 52, 229, 94, 46, 252] | [262, 235, 385, 256, 397, 253, 430, 295, 247, 450] |
| G3 | 94.6469% ± 1.8128% | 96.0724% ± 2.0267% | 98.1412% ± 1.1169% | 566/598 | 203/293/70 | [48, 44, 99, 66, 229, 317, 76, 114, 32, 180] | [249, 245, 300, 267, 430, 450, 277, 315, 233, 381] |
| G4 | 94.9859% ± 1.4847% | 96.2971% ± 1.7763% | 98.1254% ± 1.1457% | 568/598 | 204/294/70 | [48, 44, 99, 66, 229, 317, 76, 114, 53, 180] | [249, 245, 300, 267, 430, 450, 277, 315, 254, 381] |
| G5 | 94.4802% ± 1.6921% | 95.9249% ± 1.9524% | 98.0774% ± 1.2855% | 565/598 | 202/293/70 | [48, 44, 99, 67, 229, 317, 76, 102, 32, 423] | [249, 245, 300, 268, 430, 450, 277, 303, 233, 450] |
| G6 | 94.8192% ± 1.3762% | 96.1496% ± 1.7106% | 98.0349% ± 1.3539% | 567/598 | 203/294/70 | [48, 44, 99, 67, 229, 317, 76, 102, 46, 423] | [249, 245, 300, 268, 430, 450, 277, 303, 247, 450] |

AUC_original is the historical hard one-hot macro OVR measure. AUC_probability is auxiliary.

## Per-fold Best metrics

| Group | Fold | ACC | AUC_original | AUC_probability | correct | Best epoch | Latest epoch | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| G1 | 1 | 95.0000% | 97.3812% | 97.7441% | 57 | 61 | 262 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 2 | 95.0000% | 96.9405% | 99.5683% | 57 | 34 | 235 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 3 | 91.6667% | 93.3440% | 96.5164% | 55 | 184 | 385 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 4 | 93.3333% | 96.1052% | 96.4174% | 56 | 55 | 256 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 5 | 93.3333% | 91.0609% | 96.2179% | 56 | 196 | 397 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 6 | 95.0000% | 95.4120% | 98.2415% | 57 | 52 | 253 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 7 | 93.3333% | 95.3333% | 98.3034% | 56 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G1 | 8 | 93.3333% | 95.8012% | 98.1825% | 56 | 189 | 390 | NEW_FORMAL_TRAINING |
| G1 | 9 | 96.6102% | 97.7530% | 98.7551% | 57 | 46 | 247 | NEW_FORMAL_TRAINING |
| G1 | 10 | 96.6102% | 97.7080% | 97.0582% | 57 | 252 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 1 | 95.0000% | 97.3812% | 97.7441% | 57 | 61 | 262 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 2 | 95.0000% | 96.9405% | 99.5683% | 57 | 34 | 235 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 3 | 91.6667% | 93.3440% | 96.5164% | 55 | 184 | 385 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 4 | 93.3333% | 96.1052% | 96.4174% | 56 | 55 | 256 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 5 | 93.3333% | 91.0609% | 96.2179% | 56 | 196 | 397 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 6 | 95.0000% | 95.4120% | 98.2415% | 57 | 52 | 253 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 7 | 93.3333% | 95.3333% | 98.3034% | 56 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G2 | 8 | 95.0000% | 95.0086% | 95.0120% | 57 | 94 | 295 | NEW_FORMAL_TRAINING |
| G2 | 9 | 96.6102% | 97.7530% | 98.7551% | 57 | 46 | 247 | SHARED_VERIFIED_TRAINING_TRACK |
| G2 | 10 | 96.6102% | 97.7080% | 97.0582% | 57 | 252 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 1 | 95.0000% | 97.3812% | 98.2803% | 57 | 48 | 249 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 2 | 95.0000% | 92.6587% | 99.4343% | 57 | 44 | 245 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 3 | 93.3333% | 96.4330% | 98.9233% | 56 | 99 | 300 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 4 | 95.0000% | 96.9405% | 98.1891% | 57 | 66 | 267 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 5 | 95.0000% | 95.1154% | 96.3530% | 57 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 6 | 96.6667% | 98.2837% | 98.4619% | 58 | 317 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 7 | 91.6667% | 94.5820% | 97.3415% | 55 | 76 | 277 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 8 | 96.6667% | 98.1769% | 99.4988% | 58 | 114 | 315 | NEW_FORMAL_TRAINING |
| G3 | 9 | 91.5254% | 92.9424% | 96.1476% | 54 | 32 | 233 | VERIFIED_HISTORICAL_INHERITANCE |
| G3 | 10 | 96.6102% | 98.2105% | 98.7822% | 57 | 180 | 381 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 1 | 95.0000% | 97.3812% | 98.2803% | 57 | 48 | 249 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 2 | 95.0000% | 92.6587% | 99.4343% | 57 | 44 | 245 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 3 | 93.3333% | 96.4330% | 98.9233% | 56 | 99 | 300 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 4 | 95.0000% | 96.9405% | 98.1891% | 57 | 66 | 267 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 5 | 95.0000% | 95.1154% | 96.3530% | 57 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 6 | 96.6667% | 98.2837% | 98.4619% | 58 | 317 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 7 | 91.6667% | 94.5820% | 97.3415% | 55 | 76 | 277 | VERIFIED_HISTORICAL_INHERITANCE |
| G4 | 8 | 96.6667% | 98.1769% | 99.4988% | 58 | 114 | 315 | SHARED_VERIFIED_TRAINING_TRACK |
| G4 | 9 | 94.9153% | 95.1894% | 95.9898% | 56 | 53 | 254 | NEW_FORMAL_TRAINING |
| G4 | 10 | 96.6102% | 98.2105% | 98.7822% | 57 | 180 | 381 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 1 | 95.0000% | 97.3812% | 98.2803% | 57 | 48 | 249 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 2 | 95.0000% | 92.6587% | 99.4413% | 57 | 44 | 245 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 3 | 93.3333% | 96.4330% | 98.9233% | 56 | 99 | 300 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 4 | 95.0000% | 96.9405% | 98.1463% | 57 | 67 | 268 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 5 | 95.0000% | 95.1154% | 96.3530% | 57 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 6 | 96.6667% | 98.2837% | 98.4619% | 58 | 317 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 7 | 91.6667% | 94.3683% | 96.2884% | 55 | 76 | 277 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 8 | 95.0000% | 96.8085% | 98.8478% | 57 | 102 | 303 | NEW_FORMAL_TRAINING |
| G5 | 9 | 91.5254% | 92.9424% | 96.1476% | 54 | 32 | 233 | VERIFIED_HISTORICAL_INHERITANCE |
| G5 | 10 | 96.6102% | 98.3173% | 99.8843% | 57 | 423 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 1 | 95.0000% | 97.3812% | 98.2803% | 57 | 48 | 249 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 2 | 95.0000% | 92.6587% | 99.4413% | 57 | 44 | 245 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 3 | 93.3333% | 96.4330% | 98.9233% | 56 | 99 | 300 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 4 | 95.0000% | 96.9405% | 98.1463% | 57 | 67 | 268 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 5 | 95.0000% | 95.1154% | 96.3530% | 57 | 229 | 430 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 6 | 96.6667% | 98.2837% | 98.4619% | 58 | 317 | 450 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 7 | 91.6667% | 94.3683% | 96.2884% | 55 | 76 | 277 | VERIFIED_HISTORICAL_INHERITANCE |
| G6 | 8 | 95.0000% | 96.8085% | 98.8478% | 57 | 102 | 303 | SHARED_VERIFIED_TRAINING_TRACK |
| G6 | 9 | 94.9153% | 95.1894% | 95.7222% | 56 | 46 | 247 | NEW_FORMAL_TRAINING |
| G6 | 10 | 96.6102% | 98.3173% | 99.8843% | 57 | 423 | 450 | VERIFIED_HISTORICAL_INHERITANCE |

## Pre-registered paired contrasts

The CSV contains ACC and both AUC deltas, fold paired 95% confidence intervals, corrections, harms, net correct change, fold win/tie/loss, exact McNemar p, and Holm adjusted p for all 17 registered/descriptive comparisons.

| Contrast | ΔACC OOF | ΔAUC_original fold mean | ΔAUC_probability fold mean | Corrections | Harms | Net | Fold W/T/L | McNemar exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| G1_vs_historical_A1 | 0.8361% | 0.9977% | 1.1585% | 7 | 2 | 5 | [2, 8, 0] | 0.179688 | 1 |
| G2_vs_historical_A1 | 1.0033% | 0.9185% | 0.8414% | 8 | 2 | 6 | [2, 8, 0] | 0.109375 | 1 |
| G2_vs_G1 | 0.1672% | -0.0793% | -0.3171% | 4 | 3 | 1 | [1, 9, 0] | 1 | 1 |
| G3_vs_historical_A2 | 0.3344% | 0.5423% | 0.5961% | 4 | 2 | 2 | [1, 9, 0] | 0.6875 | 1 |
| G4_vs_historical_A2 | 0.6689% | 0.7670% | 0.5803% | 6 | 2 | 4 | [2, 8, 0] | 0.289062 | 1 |
| G4_vs_G3 | 0.3344% | 0.2247% | -0.0158% | 2 | 0 | 2 | [1, 9, 0] | 0.5 | 1 |
| G5_vs_historical_A3 | 0.1672% | 0.4055% | 0.5310% | 4 | 3 | 1 | [1, 9, 0] | 1 | 1 |
| G6_vs_historical_A3 | 0.5017% | 0.6302% | 0.4885% | 6 | 3 | 3 | [2, 8, 0] | 0.507812 | 1 |
| G6_vs_G5 | 0.3344% | 0.2247% | -0.0425% | 2 | 0 | 2 | [1, 9, 0] | 0.5 | 1 |
| G5_vs_G3_descriptive | -0.1672% | -0.1475% | -0.0638% | 4 | 5 | -1 | [0, 9, 1] | 1 | 1 |
| G6_vs_G4_descriptive | -0.1672% | -0.1475% | -0.0905% | 5 | 6 | -1 | [0, 9, 1] | 1 | 1 |
| G1_vs_E83.9.2_G2_descriptive | -1.0033% | -0.6672% | 0.4990% | 13 | 19 | -6 | [2, 2, 6] | 0.377086 | 1 |
| G2_vs_E83.9.2_G2_descriptive | -0.8361% | -0.7465% | 0.1819% | 13 | 18 | -5 | [3, 1, 6] | 0.47313 | 1 |
| G3_vs_E83.9.2_G2_descriptive | -0.6689% | -0.2787% | 0.9397% | 13 | 17 | -4 | [3, 1, 6] | 0.584665 | 1 |
| G4_vs_E83.9.2_G2_descriptive | -0.3344% | -0.0540% | 0.9239% | 14 | 16 | -2 | [4, 1, 5] | 0.855536 | 1 |
| G5_vs_E83.9.2_G2_descriptive | -0.8361% | -0.4262% | 0.8759% | 13 | 18 | -5 | [3, 1, 6] | 0.47313 | 1 |
| G6_vs_E83.9.2_G2_descriptive | -0.5017% | -0.2015% | 0.8334% | 14 | 17 | -3 | [4, 1, 5] | 0.7201 | 1 |

## Design and audit outcome

Seven independent formal training tracks ran on PPU-ZW810E with CUDA device 0. Three exact-equivalent positions reused those tracks after matching model initialization, optimizer, RNG, warmup history, training members, JSL scope, residual mask, relation pairs, and spectrum. Fifty positions inherit E83.9.3 checkpoint artifacts by SHA-verified read-only references.

A1 has no JSL or DPSL state in model or optimizer. A2 uses original E83.9.3 legal JSL rows and zero residual on the newly added rows. A3 uses extended legal JSL rows and open residual on newly added rows. The E83.9.3 JSL loss is used. E83.9.4 is historical reference only.

Latest next-step replay restores RNG and gives identical patient-level predictions for all seven independent tracks. Probability, parameter, optimizer, and JSL state bitwise equality are reported separately because restored Adam/AdamW allocations can differ in low bits. Exact details are in `audits/latest_next_step_audit.json`.

## Patient-level mechanism

The target patient CSV records row, zero-based index, RID, class, train membership, JSL eligibility, residual eligibility, historical/native/full prediction, probabilities, residual ratio, correction, harm, and direct Native→Full flips. `audits/mechanism_summary.json` separates historical-to-native joint-training changes from same-checkpoint Native-to-Full JSL changes.

- G1: training effect corrected 7, harmed 2, net 5; direct JSL corrected 0, harmed 0, net 0.
- G2: training effect corrected 8, harmed 2, net 6; direct JSL corrected 0, harmed 0, net 0.
- G3: training effect corrected 4, harmed 2, net 2; direct JSL corrected 0, harmed 0, net 0.
- G4: training effect corrected 6, harmed 2, net 4; direct JSL corrected 0, harmed 0, net 0.
- G5: training effect corrected 4, harmed 3, net 1; direct JSL corrected 0, harmed 0, net 0.
- G6: training effect corrected 6, harmed 3, net 3; direct JSL corrected 0, harmed 0, net 0.

## Required audit files

`source_review.md`, `source_identity.json`, `data_identity.json`, `added_patient_identity.json`, `group_definition.json`, `method_fidelity.json`, `jsl_scope_audit.json`, `residual_mask_audit.json`, `warmup_pairing.json`, `relation_pair_audit.json`, `spectrum_identity.json`, `checkpoint_replay.json`, `latest_next_step_audit.json`, `result_consistency.json`, `log_format_audit.json`, `training_seal.json`, `training_seal_completion.json`, and `final_audit.json` are present in `audits/`.

## Aggregated target-patient and other-test changes

`target_patient_effect_aggregate.csv` reports the same-checkpoint Native-to-Full separation and the historical-to-Native training effect for newly added patients and other patients in changed folds. The direct Native-to-Full correction and harm counts are zero in every formal group. The historical-to-Native counts are the joint-training effect.
