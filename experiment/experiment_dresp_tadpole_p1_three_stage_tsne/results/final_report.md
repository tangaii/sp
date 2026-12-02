# Experiment DReSP-TADPOLE-P1 — Three-Stage Discriminative Representation t-SNE Analysis

## A. STATUS

`COMPLETE_AUDITED`. The run completed 60 feature-stage-fold groups, 40 new t-SNE groups, 10 six-panel fold figures, and 1 summary figure. No training was run. The evaluation remains `TRAIN_TEST_OVERLAP_CONTAMINATED` because the historical DReSP protocol retains 17 train-test overlap patients and uses val_idx == test_idx for checkpoint selection.

## B. 实验目录及环境

- Formal directory `/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne` because the preferred `/data/adodas/SPromptGL-main/experiment` directory returned OSSFS errno 5 during creation.
- Python used PyTorch 2.9.0, scikit-learn 1.3.2, one CUDA device, and the fixed historical C5 t-SNE protocol.

## C. 两模型来源及 checkpoint 核验

- SPromptGL uses E83.4-G1 `G1_E28_E0` Best checkpoints from `/data/adodas/SPromptGL-main/experiment/experiment83_4_tadpole_four_group_complete_evidence`.
- DReSP uses E83.9.2-G2 Best checkpoints from `/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap`. `/model` copies were checked for matching checkpoint SHA where present.
- The model source, runner, configs, historical files, checkpoint paths, and hashes are recorded in `source_manifest.json`.

## D. 数据和十折身份

TADPOLE has 598 patients with NC/MCI/AD counts 209/315/74, input dimension 365, and modality dimensions 145/148/3/36/24/9. Data SHA is `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`. Split SHA is `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`. RID and label order are identical across every saved feature file.

## E. 三阶段特征定义

- CAM240 is the historical model output before the classifier. SPromptGL uses native CAM240. DReSP uses Enhanced CAM240 equal to native CAM240 plus the DPSL residual.
- Classifier Hidden is the actual `OutputLayer.mlp_head` output immediately before the final classifier Linear. Hidden widths were read from each checkpoint and were 40.
- Logits are the actual final classifier raw outputs with shape 598 × 3 in NC/MCI/AD order. Softmax replay and argmax replay agree with the stored formal probabilities and predictions within float storage tolerance.

## F. 历史 CAM240 复用结果

All 20 CAM240 groups reuse the historical unsupervised C5 coordinates after identity checks. The t-SNE coordinate generator did not receive labels.

## G. 新增 40 组 t-SNE 完成情况

The 20 Hidden and 20 Logits groups use StandardScaler, PCA50 for Hidden, direct standardized Logits, and the fixed protocol `perplexity=100`, `early_exaggeration=48`, `learning_rate=200`, `metric=euclidean`, `init=pca`, `random_state=0`, `n_iter=3000`.

## H. 三阶段十折完整指标表

| Stage | Model | Raw Silhouette | Standardized Silhouette | 2D Silhouette | Between/Within | Trustworthiness@15 | Neighborhood overlap@15 | t-SNE KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CAM240 | SPromptGL | 0.5227 ± 0.1237 | 0.5079 ± 0.1285 | 0.4660 ± 0.0739 | 4.6657 ± 0.7750 | 0.9948 ± 0.0050 | 0.7465 ± 0.0900 | NA |
| CAM240 | DReSP | 0.3086 ± 0.1156 | 0.1703 ± 0.0607 | 0.4301 ± 0.1315 | 1.5158 ± 0.2588 | 0.9483 ± 0.0244 | 0.4466 ± 0.1051 | NA |
| Classifier Hidden | SPromptGL | 0.5618 ± 0.1137 | 0.4877 ± 0.0911 | 0.4686 ± 0.0827 | 3.4095 ± 1.0733 | 0.9974 ± 0.0028 | 0.8123 ± 0.0735 | 0.0875 |
| Classifier Hidden | DReSP | 0.7325 ± 0.1075 | 0.6734 ± 0.1283 | 0.6391 ± 0.0965 | 7.2562 ± 2.5776 | 0.9879 ± 0.0069 | 0.6280 ± 0.0958 | 0.1856 |
| Logits | SPromptGL | 0.5619 ± 0.1213 | 0.5784 ± 0.1106 | 0.4833 ± 0.0762 | 6.1647 ± 0.6521 | 0.9975 ± 0.0017 | 0.8455 ± 0.0363 | 0.0849 |
| Logits | DReSP | 0.7438 ± 0.1018 | 0.7419 ± 0.0992 | 0.6532 ± 0.0774 | 8.8244 ± 2.9024 | 0.9970 ± 0.0009 | 0.8193 ± 0.0177 | 0.1221 |

## I. DReSP − SPromptGL 配对结果

| Stage | Metric | Delta mean ± population SD | Wins/Ties/Losses |
|---|---|---:|---:|
| CAM240 | silhouette_raw | -0.2141 ± 0.1787 | 2/0/8 |
| CAM240 | silhouette_standardized | -0.3375 ± 0.1668 | 0/0/10 |
| CAM240 | silhouette_2d | -0.0359 ± 0.1797 | 5/0/5 |
| CAM240 | between_within_ratio | -3.1499 ± 0.8367 | 0/0/10 |
| CAM240 | trustworthiness_15 | -0.0465 ± 0.0231 | 0/0/10 |
| CAM240 | neighborhood_overlap_15 | -0.2999 ± 0.1027 | 0/0/10 |
| Classifier Hidden | silhouette_raw | 0.1707 ± 0.1797 | 8/0/2 |
| Classifier Hidden | silhouette_standardized | 0.1858 ± 0.1765 | 8/0/2 |
| Classifier Hidden | silhouette_2d | 0.1706 ± 0.1329 | 9/0/1 |
| Classifier Hidden | between_within_ratio | 3.8468 ± 2.9162 | 9/0/1 |
| Classifier Hidden | trustworthiness_15 | -0.0095 ± 0.0053 | 0/0/10 |
| Classifier Hidden | neighborhood_overlap_15 | -0.1843 ± 0.0842 | 0/0/10 |
| Logits | silhouette_raw | 0.1819 ± 0.1864 | 8/0/2 |
| Logits | silhouette_standardized | 0.1635 ± 0.1685 | 9/0/1 |
| Logits | silhouette_2d | 0.1698 ± 0.1225 | 9/0/1 |
| Logits | between_within_ratio | 2.6598 ± 3.3018 | 7/0/3 |
| Logits | trustworthiness_15 | -0.0005 ± 0.0018 | 3/0/7 |
| Logits | neighborhood_overlap_15 | -0.0262 ± 0.0403 | 2/0/8 |

## J. Fold 1 及代表性折

Fold 1 has SPromptGL versus DReSP Raw CAM240 Silhouette 0.6122 versus 0.1250, and 2D Silhouette 0.4950 versus 0.1928. This is consistent with the ten-fold CAM240 Raw result, where DReSP loses 8/10 folds. Hidden reverses Fold 1 slightly in 2D, 0.4967 versus 0.5040, while Folds 2–5 and 8–10 show clear DReSP Hidden gains. Fold 6 is a representative exception where DReSP remains lower in Hidden and Logits.

## K. 分类头隐藏特征诊断

DReSP Hidden Raw Silhouette is 0.7325 ± 0.1075 versus SPromptGL 0.5618 ± 0.1137, with DReSP winning 8/10 folds. Standardized Silhouette is 0.6734 versus 0.4877, and Between/Within Ratio is 7.2562 versus 3.4095. The 2D Silhouette is 0.6391 versus 0.4686, with DReSP winning 9/10 folds.

## L. Logits 判别分析

DReSP Logits Raw Silhouette is 0.7438 versus 0.5619, and 2D Silhouette is 0.6532 versus 0.4833. DReSP wins 8/10 Raw and 9/10 2D folds. This is the expected task-supervised output space and does not constitute new independent generalization evidence.

## M. 特征空间与二维空间差异

CAM240 shows the largest gap in original standardized geometry, with DReSP standardized Silhouette 0.1703 versus SPromptGL 0.5079 and Between/Within 1.5158 versus 4.6657. Hidden improves DReSP in both original and 2D spaces. Logits further improves DReSP Silhouette, while its Trustworthiness remains similar to SPromptGL. The CAM240 DReSP 2D Silhouette is only slightly lower on average despite much weaker high-dimensional geometry, demonstrating that a t-SNE picture alone cannot replace original-space metrics.

## N. 图像

Ten fold figures are `results/figures/fold01.png` through `fold10.png`. The ten-fold summary is `results/figures/summary.png`. All are 600 DPI and use fixed NC green, MCI yellow, and AD pink colors.

## O. 独立审计

The final audit is `audits/final_audit.json`. It records PASS for data, split, patient order, source, checkpoint, historical prediction replay, CAM reuse, hidden hook, raw-logit reconstruction, shapes, finite values, label independence, t-SNE parameters, metric recomputation, ten-fold completeness, figure completeness, no training, and final consistency. The maximum hidden-to-raw-logit reconstruction error is 4.77e-05 from float32 cache precision.

## P. 必要结果文件

`protocol.json`, `source_manifest.json`, `code/extract_three_stage.py`, `code/run_three_stage_tsne.py`, `code/audit.py`, `results/fold_metrics.csv`, `results/stage_summary.csv`, `results/paired_contrasts.csv`, `results/final_report.md`, `results/features/`, `results/coordinates/`, `results/figures/`, and `audits/final_audit.json`.

## Q. handoff 更新

A single handoff section named `Experiment DReSP-TADPOLE-P1 — Three-Stage Representation t-SNE Analysis` was appended to `/model/spromptgl/experiment/handoff.md`. The marker appears once.

## R. 最终科研结论

DReSP has higher historical ACC because its discriminative transformation is concentrated after the native CAM representation. Its Enhanced CAM240 remains substantially less class-separated than SPromptGL in the original 240-dimensional space. The true classifier hidden representation then reorganizes that information into a much stronger class geometry, and the final Logits preserve the advantage. The evidence supports a classifier-mediated, task-specific discriminative mechanism rather than globally cleaner disease geometry at CAM240. The conclusion is descriptive under the historical contaminated protocol.

## S. 下一步最值得研究的问题

Repeat this three-stage audit with no train-test overlap, fold-local preprocessing, and validation-only checkpoint selection. Add fixed-classifier and fixed-CAM path interventions to separate the contribution of DARG, DPSL residuals, and the final classifier mapping.
