# Experiment 83.9.3 — Three-Group DARG/JSL Ablation

## A. STATUS

**PASS — formal execution complete.** A1, A2, and A3 contain 30/30 new formal training folds. H0 contains 10/10 read-only historical checkpoint replays. Every result carries `TRAIN_TEST_OVERLAP_CONTAMINATED`.

The initial public MICCAI PDF request timed out locally. Archived executable source, local result_Tadpole.txt, and the locked source manifests supplied the executable checks. A subsequent hosted read confirmed the paper and author repository URLs. The requested deep historical GitHub pages remained unavailable through hosted access, so historical executable identity remains based on the local archive and server-side source closure.

## B. GPU及实际目录

- GPU `PPU-ZW810E`, CUDA 12.9, 98,304 MiB, selected data worker count 2 after the 1/2/4/8/10 probe.
- Actual directory `/model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation`. The OSSFS `/data/adodas/SPromptGL-main/experiment` write probe returned EIO, so all new artifacts use `/model/spromptgl/experiment`.
- Environment Python 3.12.3, PyTorch 2.9.0, NumPy 1.26.0, pandas 2.2.3, scikit-learn 1.3.2, SciPy 1.11.3.

## C. 论文和源码核查

- Local repository commit `c7e2edbb8c56bdfc416b708da0ec6d743b0ed7d4`.
- Historical E83.9.2 commit `61116684`, E83.9.1 source commit `fdf09ac`.
- TADPOLE executable DARG closure is `code/common/fidelity_model.py`, `code/common/scmr_runtime.py`, `code/historical_runner.py`. The archived ABIDE source is under `sources/abide_jsl` and was read through `jsl_model.py`, `jsl_runtime.py`, and `history_base/common/spectral.py`.
- Source file identities are in `sources/source_manifest.json`. Formal training seal hashes are in `audits/training_seal_A1.json`, `audits/training_seal_A2.json`, and `audits/training_seal_A3.json`.
- The author log contract was checked against local `result_Tadpole.txt`. The three generated logs preserve field order, spacing, four decimal places, `/450`, Counter lines, and fold boundaries.

## D. 数据与十折身份

- 598 patients, labels NC=0, MCI=1, AD=2 with counts 209/315/74. Six modalities have dimensions 145/148/3/36/24/9 and CAM dimension 240.
- Data SHA256 `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`.
- Split SHA256 `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`.
- `StratifiedKFold(n_splits=10, shuffle=True, random_state=10)`, seed 0, pre-CV RFE, mean imputation, CV-before-StandardScaler, transductive graph, `val_idx == test_idx`, 450 epochs, wait >200, and strict first test-ACC improvement Best selection were retained.
- Per-fold train/test/relation identities and OOF coverage are in `audits/identity_audit.json`. Each A1/A2/A3 fold has identical original train, extended train, test, relation pair, relation target, and overlap identities.

## E. 17名累计重叠患者

The registered additions are all in their corresponding original test fold. The label count is MCI 12 and AD 5.

| Fold | CSV row 1-based | Index 0-based | RID | Label |
|---|---:|---:|---:|---|
| 2 | 340 | 339 | 4419.0 | MCI |
| 2 | 457 | 456 | 4197.0 | MCI |
| 2 | 510 | 509 | 4417.0 | MCI |
| 4 | 270 | 269 | 2373.0 | MCI |
| 4 | 324 | 323 | 4356.0 | MCI |
| 4 | 357 | 356 | 4515.0 | MCI |
| 4 | 558 | 557 | 4949.0 | AD |
| 7 | 255 | 254 | 2225.0 | MCI |
| 7 | 342 | 341 | 4431.0 | MCI |
| 7 | 445 | 444 | 4976.0 | MCI |
| 7 | 449 | 448 | 4281.0 | MCI |
| 7 | 542 | 541 | 4676.0 | AD |
| 7 | 543 | 542 | 4686.0 | AD |
| 10 | 310 | 309 | 4251.0 | MCI |
| 10 | 366 | 365 | 4556.0 | MCI |
| 10 | 559 | 558 | 4959.0 | AD |
| 10 | 574 | 573 | 5054.0 | AD |

H0 fold provenance is in `audits/inheritance_audit.json`. E83.9.2-G2 Fold 2 was the only newly trained historical fold. The other nine H0 folds are verified E83.9.1 inheritances carried by E83.9.2.

## F. 三个实验组定义

| Group | Definition | JSL legal labels | Added CAM residual |
|---|---|---|---|
| A1 | DARG-only | none | none |
| A2 | DARG+JSL overlap isolation | original train members | registered additions forced to zero |
| A3 | DARG+JSL overlap open | extended train members | registered additions eligible under cap 0.08 |
| H0 | E83.9.2-G2 DARG+DPSL | historical DPSL scope | historical |

DARG uses the locked G4 structure, Positive-DCR, signed relation, original graph support, relation BCE, conditional adversarial alignment, Preservation, Paper-ALoss, CAM240, and native three-class classifier. No additional group or tuning family was introduced.

## G. DARG方法保真

A1/A2/A3 use the same DARG backbone, gate scales 0.01, Direct scale 0.02, GRL 0.03, relation BCE 0.05, conditional adversarial 0.01, Preservation 0.01, Paper-ALoss 0.01, cognitive anchor index 4, and target gate probability 0.99 applied in place after epoch 10. A1 has no DPSL/JSL parameters or optimizer state. A2/A3 have no DPSL object or optimizer state. The complete physical parameter audit is PASS.

## H. JSL三分类适配

The archived ABIDE controller widths remain token 32 and controller 24. The TADPOLE adaptation uses CAM240, detached native Top-2 routing, the three class pairs NC-MCI, NC-AD, and MCI-AD, 3-class class-balanced loss, fixed classifier-head Jacobians, the original loss weights, shift cap 0.75, residual cap 0.08, ridge 1e-4, and shared gradient budget 0.001. Binary fixed-tensor regression and TADPOLE Top-2 regression are PASS. Top-2 routing never reads the true label.

## I. JSL谱基一致性

Each fold fits one frozen Original O basis from original train members using 8 PCA directions and 8 disease covariance directions. The basis shape is 240×16, finite, orthonormal within tolerance, and deterministic. A2 and A3 use the same spectrum SHA per fold. A3 does not refit its basis after adding legal JSL labels.

## J. A2/A3监督范围

A2 and A3 differ only in `jsl_legal_membership` and `jsl_added_residual_mask`. Their model, optimizer, RNG, relation pairs, relation targets, spectrum, and JSL parameter initialization match before epoch 11. The label permutation audit confirms that unregistered test labels leave A2/A3 JSL loss unchanged. A3 registered addition labels change the legal loss on folds 2, 4, 7, and 10, with finite nonzero JSL gradients. A2 registered additions have exact zero residual. A3 registered additions remain within 0.08.

## K. Warmup/RNG配对

All ten A2/A3 fold pairs pass shared model, optimizer, RNG, relation, spectrum, JSL initialization, and warmup identity checks. Epochs 1–10 use original members and the historical warmup. Gate reparameterization occurs after epoch 10 in place. JSL initialization runs inside an isolated CPU/CUDA RNG fork.

## L. 正式训练30/30

- A1 10/10 new formal folds.
- A2 10/10 new formal folds.
- A3 10/10 new formal folds.
- Best and Latest checkpoints exist for all 30 folds. H0 Best checkpoints were replayed for all ten folds and never retrained.
- Training seal, source seal, checkpoint identity, and log format audits are PASS.

## M. ACC/AUC完整表

AUC_original is the historical hard one-hot macro OVR definition. AUC_probability uses the probability macro OVR definition. Means and SDs are ten-fold population values.

| Group | Status | ACC mean ± SD | AUC_original mean ± SD | AUC_probability mean ± SD | Correct/598 | NC / MCI / AD correct |
|---|---|---:|---:|---:|---:|---:|
| A1 | NEW_FORMAL_TRAINING | 93.4802% ± 1.8977% | 94.6862% ± 2.4257% | 96.5420% ± 2.5120% | 559/598 | 202 / 291 / 66 |
| A2 | NEW_FORMAL_TRAINING | 94.3136% ± 1.7146% | 95.5301% ± 2.1146% | 97.5451% ± 1.6813% | 564/598 | 203 / 293 / 68 |
| A3 | NEW_FORMAL_TRAINING | 94.3136% ± 1.7146% | 95.5195% ± 2.1389% | 97.5464% ± 1.8363% | 564/598 | 203 / 293 / 68 |
| H0 | REUSED_VERIFIED_HISTORICAL | 95.3107% ± 1.9673% | 96.3511% ± 1.9301% | 97.2015% ± 2.3100% | 570/598 | 201 / 299 / 70 |

## N. A2-A1增量

A2-A1 gives OOF ΔACC 0.8361%, ΔAUC_original fold mean 0.8440%, and ΔAUC_probability fold mean 1.0031%. It has 16 corrections, 11 harms, net +5 correct, and fold win/tie/loss 5/4/1. The paired ACC 95% CI is [-0.1799%, 1.8466%]. McNemar exact p is 0.442068, Holm adjusted p is 1.000000.

## O. A3-A2增量

A3-A2 gives OOF ΔACC 0.0000%, ΔAUC_original fold mean -0.0107%, and ΔAUC_probability fold mean 0.0013%. It has 3 corrections, 3 harms, net 0 correct, and fold win/tie/loss 0/10/0. The paired ACC 95% CI is [0.0000%, 0.0000%]. McNemar exact p is 1.000000 and Holm adjusted p is 1.000000. The registered additions were 17/17 correct in both A2 and A3, and the other 547 patients were 547/547 correct in both. This is the combined effect of expanded JSL supervision and residual eligibility. The design does not separate those two effects causally.

## P. A3-A1及H0历史比较

A3-A1 gives OOF ΔACC 0.8361%, net +5 correct, fold win/tie/loss 5/4/1, and McNemar exact p 0.424356. A3 versus H0 gives ΔACC -1.0033%, ΔAUC_original fold mean -0.8317%, and net −6 correct with fold win/tie/loss 2/2/6. H0 is `REUSED_VERIFIED_HISTORICAL`. H0 comparisons are descriptive because H0 uses DPSL and A2/A3 use JSL under the same contaminated historical protocol.

## Q. Native/Residual-Off/Full机制

| Group | Native→Full corrected / harmed | Spectral-only corrected / harmed | Complement-only corrected / harmed | Max residual ratio | Mean residual ratio | Max shared gradient fraction | Mean margin change | JSL loss epoch 11 → terminal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A2 | 0 / 0 | 0 / 0 | 0 / 0 | 0.079976 | 0.045241 | 0.001000 | 0.268818 | 0.740708 → 0.350703 |
| A3 | 0 / 0 | 0 / 0 | 0 / 0 | 0.079977 | 0.046837 | 0.001000 | 0.282653 | 0.741862 → 0.427932 |

Residual-Off exactly restores Native for every new fold. Full, Spectral-Only, and Complement-Only change CAM/logit probabilities and margins, while no Best test argmax changes in these folds. A2 additions have exact zero residual. A3 addition residual maxima by registered fold are 0.011694, 0.053311, 0.063055, and 0.079121.

A2 top-2 pair counts are `{'0-1': 1816, '0-2': 135, '1-0': 1774, '1-2': 940, '2-0': 40, '2-1': 677}`. A3 top-2 pair counts are `{'0-1': 1943, '0-2': 12, '1-0': 1787, '1-2': 936, '2-0': 60, '2-1': 661}`. The route is native detached Top-2, not label routed.

## R. DARG机制

The fixed Best controls Direct-Off, Disease-Neutral, Cognitive-Graph-Off, and Score-Permuted were run for A1/A2/A3. Original support, signed relation, edge counts, disease/direct deltas, graph messages, logit deltas, and argmax changes are recorded in `audits/mechanism_summary.json`. All control argmax flip totals are zero. The largest mean test logit delta norm among controls is below 0.0001 for each group, while graph edge and message changes remain finite. The cognitive anchor remains modality index 4 with target gate probability 0.99.

## S. Best/Latest及日志审计

Best replay is 30/30 and Latest replay is 30/30. Every group has OOF coverage 598/598 exactly once. H0 Best replay is 10/10 and matches the expected historical summary. Latest one-step replay gives equal patient predictions and probabilities for all 30 folds. Parameter and optimizer state hashes are not bitwise equal across separate restored allocations under the installed Adam runtime, so those fields remain reported as unequal while the patient prediction path passes deterministically. This is recorded in `audits/latest_next_step_audit.json`.

The resume path was checked on A1 Fold 1. An initial check advanced its terminal Latest by one step before the terminal checkpoint guard was added. The fold was rebuilt from the sealed epoch-10 state, its replay metrics stayed identical, and the corrected resume path now returns `ALREADY_COMPLETE` without changing a terminal checkpoint.

## T. 必要结果文件及handoff

- `results/final_report.md`
- `results/group_summary.csv`
- `results/fold_metrics.csv`
- `results/oof_predictions.csv`
- `results/paired_contrasts.csv`
- `audits/source_review.md`
- `audits/preflight.json`
- `audits/method_fidelity.json`
- `audits/warmup_pairing.json`
- `audits/jsl_math_audit.json`
- `audits/jsl_scope_audit.json`
- `audits/checkpoint_replay.json`
- `audits/latest_next_step_audit.json`
- `audits/log_format_audit.json`
- `audits/mechanism_summary.json`
- `audits/final_audit.json`
- `audits/training_seal.json`
- `audits/recovery_audit.json`
- `audits/identity_audit.json`
- `audits/inheritance_audit.json`
- `logs/A1_result_Tadpole.txt`, `logs/A2_result_Tadpole.txt`, `logs/A3_result_Tadpole.txt`

A single chapter titled `Experiment 83.9.3 — Three-Group DARG/JSL Ablation` is appended to `/model/spromptgl/experiment/handoff.md`.

Recovery command for a selected incomplete fold is `cd /model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation && CUDA_VISIBLE_DEVICES=0 python code/run_e8393.py --phase train --resume --groups A1 A2 A3 --folds 1`. A terminal Latest returns `ALREADY_COMPLETE` without mutation. Replay verification uses `CUDA_VISIBLE_DEVICES=0 python code/replay_e8393.py`.

## U. 最终科研结论

1. **A2 exceeds A1 descriptively** with +5 OOF correct and +0.8361 percentage points ACC. The paired ACC interval crosses zero and Holm-adjusted McNemar p is 1.000000, so this run provides a positive candidate signal without paired significance evidence.
2. **A3 does not exceed A2 on ACC**. A3-A2 is tied on 598-patient correctness, with equal registered-addition and outside-addition correctness. The small AUC differences are within paired intervals.
3. **A3 exceeds A1 descriptively** with +5 OOF correct and +0.8361 percentage points ACC, with the same statistical limitation as A2-A1.
4. **A3 does not reach H0** on ACC or AUC_original. H0 remains the higher historical descriptive reference, and its DPSL architecture prevents a single-module causal interpretation.
5. These results concern module ablation and sensitivity under the locked historical protocol. The 17 registered train–test overlaps, `val_idx == test_idx`, pre-CV RFE and scaling, and transductive patient graph prevent interpreting the gains as independent uncontaminated generalization evidence.
