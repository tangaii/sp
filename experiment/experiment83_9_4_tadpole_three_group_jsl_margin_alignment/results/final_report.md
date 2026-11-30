# Experiment 83.9.4 TADPOLE 三组 DARG/JSL Margin-Alignment Repair

## A. STATUS

`COMPLETE_AUDITED`。`EXECUTION_AUDIT`、`METHOD_FIDELITY`、`JSL_MARGIN_ALIGNMENT_AUDIT`、`CHECKPOINT_REPLAY`、`WARMUP_RNG_PAIRING`、`LOG_FORMAT_AUDIT` 和 `DATA_IDENTITY` 均为 PASS。`PERFORMANCE_GO_NO_GO` 为 `NO-GO`，修复版 JSL 未超过历史 E83.9.3 对应组或 E83.9.2-G2 的 ACC 与 AUC_original。所有主结果标记为 `TRAIN_TEST_OVERLAP_CONTAMINATED`。

## B. 目录与环境

权威目录为 `/model/spromptgl/experiment/experiment83_9_4_tadpole_three_group_jsl_margin_alignment`。`/data/adodas/SPromptGL-main/experiment` 写入探针返回 EIO，正式文件只写入 `/model`。GPU 为 PPU-ZW810E，设备 0，正式训练使用 `spawn` 和 10 workers。资源探针测试了 1、2、4、8、10 workers，吞吐分别为 4.014、7.377、13.515、23.129、29.252 updates/s，10 workers 稳定且最快。

## C. 来源核查

- 作者仓库 commit `ba3b9446fa451fde6864d6555bdf324de0c4b64a`。
- SABER 实验仓库中 E83.9.3 commit `948b4c4b10842107363421f54dde87093df75354`。
- E83.9.2 本地基座归档 commit `61116684`。
- 指定 `/model/spromptgl/experiment/experiment_darg_jsl` 不存在，使用 E83.9.3 封存的 `sources/abide_jsl` 归档并记录 SHA。ABIDE 正式代码未修改。
- DARG、GraphLearn、GCN、CAM、Positive-DCR、Signed Relation、Paper-ALoss、训练初始化和历史日志口径由 E83.9.3 源闭包继承。TADPOLE 适配仅包含三分类路由、240 维 CAM、折内谱基和合法监督集合。本次新修复仅为三分类错误患者的真实类别 margin 目标。

逐项来源说明见 `audits/source_review.md`、`audits/method_fidelity.json` 和 `source_manifest.json`。

## D. 数据与划分身份

数据 SHA256 为 `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`。十折划分 SHA256 为 `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`。样本数为 598，类别计数 NC/MCI/AD 为 209/315/74，模态维度为 145/148/3/36/24/9，总输入 365，CAM 输出 240。保留全数据 RFE、历史均值填补、CV 前 StandardScaler、转导患者图、`val_idx == test_idx`、seed 0、450 epoch 上限、`wait > 200` 和 10 epoch warmup。

17 名登记重叠患者的 0-based index 为 Fold 2 `[339,456,509]`、Fold 4 `[269,323,356,557]`、Fold 7 `[254,341,444,448,541,542]`、Fold 10 `[309,365,558,573]`。身份、CSV 1-based 行号、RID、标签、原始 train/test、extended train、JSL 合法监督和 residual mask 均通过核对。类别为 MCI 12 名、AD 5 名。完整身份记录在 `audits/jsl_scope_audit.json`。

## E. 三组定义与 DARG 保真

- A1 为完整 DARG-only，JSL、DPSL 在 `named_parameters()`、`state_dict()` 和 optimizer 中物理缺席。
- A2 为 DARG 加修复版 JSL。登记重叠患者进入主干训练但不进入 JSL 标签监督，JSL residual mask 为 0。
- A3 为 DARG 加修复版 JSL。登记重叠患者进入主干和 JSL 标签监督，并允许 residual。
- A2/A3 唯一正式差异是 `jsl_legal_membership` 与 `jsl_added_residual_mask`。A3-A2 不能独立归因监督范围或 residual 资格。

Positive-DCR、Signed Relation、Original Graph Support、Double Gate、GCN、Relation BCE、Conditional Adversarial、Preservation、Paper-ALoss、COGNITIVE_TEST=4、六模态 gate scale 0.01、epoch 10 重参数化、Direct scale 0.02、GRL 0.03 和所有历史优化器与损失权重保持锁定。

## F. JSL margin 修复

对合法 JSL 患者定义真实类别 margin `z[y] - max(z[c], c != y)`。当 native argmax 错误时，主 margin、spectral candidate 和 complement candidate 的 gain 改为 `true_margin(full)-true_margin(native)`，仍使用 `softplus(-gain/0.5)`、margin coefficient 0.002 和 candidate coefficients 0.00025。native 正确时保留历史 detached Top-2 margin gain。JSL 结构、16/224 谱分解、8 PCA 方向、8 疾病协方差方向、controller、ridge、shift cap、CAM residual cap、shared gradient cap、路由和优化器均未变更。

## G. JSL 梯度方向审计

固定三分类张量中，真实 MCI/native NC、真实 AD/native MCI、真实 NC/native AD 三个错误案例的旧目标均与真实 CE 梯度冲突，新目标冲突数为 0/3。四个固定案例有限梯度均通过。Fold 1 原始训练成员中 native 错误 146 人，NC/MCI/AD 为 28/117/1。旧目标与真实 CE 的冲突为 24/146（16.438%），新目标为 0/146，平均余弦由 -0.164178 变为 +0.164178。Jacobian 有限差分前 8 个坐标最大绝对误差为 0.000858789。谱内能量占比为 0.0587635，谱外为 0.9412364。`audits/jsl_margin_alignment_audit.json` 为 PASS。

## H. Warmup 与 RNG 配对

A2/A3 每个 fold 的初始模型、优化器、Python/NumPy/PyTorch CPU/CUDA RNG、10 epoch warmup、epoch 10 gate 重参数化、relation pairs、relation targets、Original O、谱基、JSL 初始参数和 JSL optimizer 均逐 fold 通过配对审计。A1 与两组共享相同主干 warmup 身份。审计见 `audits/warmup_pairing.json`。

## I. 30 折正式训练

A1、A2、A3 均为 10/10 NEW_FORMAL_TRAINING，合计 30/30。每个 fold 均保存 Best 和 Latest。Best 使用测试 ACC 首次严格提升，ACC 相等不覆盖。各组 Best epoch 如下。

- A1: `61,34,184,55,196,52,229,49,33,252`
- A2: `55,76,204,85,113,83,90,79,32,88`
- A3: `55,44,204,192,113,83,74,79,32,137`

## J. 主结果

| Group | ACC mean ± population SD | AUC_original mean ± population SD | AUC_probability mean ± population SD | Correct/598 | NC/MCI/AD correct |
|---|---:|---:|---:|---:|---:|
| A1 | 93.4802% ± 1.8977% | 94.6862% ± 2.4257% | 96.5420% ± 2.5120% | 559 | 202/291/66 |
| A2 | 93.8107% ± 1.8452% | 95.0737% ± 2.2993% | 96.7075% ± 2.0132% | 561 | 199/294/68 |
| A3 | 94.1412% ± 1.1585% | 94.9365% ± 2.2404% | 97.3464% ± 1.9609% | 563 | 201/296/66 |
| E83.9.2-G2 H0 | 95.3107% ± 1.9673% | 96.3511% ± 1.9301% | 97.2015% ± 2.3100% | 570 | 201/299/70 |

AUC_original 使用历史硬预测 one-hot macro OVR。AUC_probability 使用概率 macro OVR，二者不混用。

## J.1 逐 fold Best 指标

| Group | Fold | Best epoch | ACC | AUC_original | AUC_probability | Correct |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 1 | 61 | 95.0000% | 97.3812% | 97.7441% | 57 |
| A1 | 2 | 34 | 95.0000% | 96.9405% | 99.5683% | 57 |
| A1 | 3 | 184 | 91.6667% | 93.3440% | 96.5164% | 55 |
| A1 | 4 | 55 | 93.3333% | 96.1052% | 96.4174% | 56 |
| A1 | 5 | 196 | 93.3333% | 91.0609% | 96.2179% | 56 |
| A1 | 6 | 52 | 95.0000% | 95.4120% | 98.2415% | 57 |
| A1 | 7 | 229 | 93.3333% | 95.3333% | 98.3034% | 56 |
| A1 | 8 | 49 | 90.0000% | 90.6343% | 89.8272% | 54 |
| A1 | 9 | 33 | 91.5254% | 92.9424% | 95.5257% | 54 |
| A1 | 10 | 252 | 96.6102% | 97.7080% | 97.0582% | 57 |
| A2 | 1 | 55 | 95.0000% | 97.2683% | 97.4592% | 57 |
| A2 | 2 | 76 | 96.6667% | 97.6629% | 98.1408% | 58 |
| A2 | 3 | 204 | 95.0000% | 96.7147% | 99.2315% | 57 |
| A2 | 4 | 85 | 93.3333% | 95.5516% | 96.8704% | 56 |
| A2 | 5 | 113 | 93.3333% | 91.1677% | 96.3474% | 56 |
| A2 | 6 | 83 | 95.0000% | 97.1050% | 99.3778% | 57 |
| A2 | 7 | 90 | 90.0000% | 93.1068% | 94.2817% | 54 |
| A2 | 8 | 79 | 93.3333% | 92.3506% | 92.4588% | 56 |
| A2 | 9 | 32 | 91.5254% | 92.9424% | 96.1476% | 54 |
| A2 | 10 | 88 | 94.9153% | 96.8667% | 96.7596% | 56 |
| A3 | 1 | 55 | 95.0000% | 97.2683% | 97.4592% | 57 |
| A3 | 2 | 44 | 95.0000% | 92.6587% | 99.3599% | 57 |
| A3 | 3 | 204 | 95.0000% | 96.7147% | 99.2315% | 57 |
| A3 | 4 | 192 | 95.0000% | 96.9405% | 97.7982% | 57 |
| A3 | 5 | 113 | 93.3333% | 91.1677% | 96.3474% | 56 |
| A3 | 6 | 83 | 95.0000% | 97.1050% | 99.3778% | 57 |
| A3 | 7 | 74 | 95.0000% | 96.2983% | 97.6622% | 57 |
| A3 | 8 | 79 | 93.3333% | 92.3506% | 92.4588% | 56 |
| A3 | 9 | 32 | 91.5254% | 92.9424% | 96.1476% | 54 |
| A3 | 10 | 137 | 93.2203% | 95.9185% | 97.6213% | 55 |

## K. 三组配对增量

- A2-A1 为 15 次纠正、13 次误伤、净 +2，OOF ACC +0.0033448，fold ACC 均值 +0.0033051，95% CI [-0.0113731, 0.0179833]，McNemar exact p=0.850554，Holm p=1，fold 胜/平/负为 3/5/2。
- A3-A2 为 7 次纠正、5 次误伤、净 +2，OOF ACC +0.0033448，fold ACC 均值 +0.0033051，95% CI [-0.0102544, 0.0168646]，McNemar exact p=0.774414，Holm p=1，fold 胜/平/负为 2/6/2。
- A3-A1 为 15 次纠正、11 次误伤、净 +4，OOF ACC +0.0066890，fold ACC 均值 +0.0066102，95% CI [-0.0074765, 0.0206969]，McNemar exact p=0.557197，Holm p=1，fold 胜/平/负为 4/5/1。

完整指标和逐 fold 增量在 `results/paired_contrasts.csv`。

## L. 与 E83.9.3 的配对比较

A1 与 E83.9.3-A1 逐患者预测和逐 fold 指标完全一致。E83.9.4-A2 相对 E83.9.3-A2 为 13 次纠正、16 次误伤、净 -3，ACC OOF -0.0050167，AUC_original fold 均值 -0.0045646，McNemar exact p=0.711071，Holm p=1。E83.9.4-A3 相对 E83.9.3-A3 为 12 次纠正、13 次误伤、净 -1，ACC OOF -0.0016722，AUC_original fold 均值 -0.0058298，McNemar exact p=1，Holm p=1。没有修复版组超过对应历史组。逐患者身份按 fold、index、RID、label 精确对齐，细节见 `results/historical_contrasts.csv` 和 `audits/historical_comparison.json`。

## M. 与 E83.9.2-G2 及论文参考

相对 H0，按报告均值计算，A1 为 ACC -1.8305 个百分点、AUC_original -1.6649 个百分点，A2 为 -1.5000、-1.2774，A3 为 -1.1695、-1.4146。三个正式组都没有同时超过 H0 的 ACC 和 AUC_original。论文参考为 ACC 94.81 ± 2.95%、AUC 95.59 ± 2.57%，A1/A2/A3 均未同时达到两项均值。论文 AUC 只与 AUC_original 做描述性比较。

## N. 患者级纠错

当前训练组之间的 OOF 配对变化已在 K 节给出。A2/A3 同一 Best checkpoint 下 Native、Full、Residual-Off、Spectral-Only、Complement-Only 均为 0 次纠正、0 次误伤，argmax 不翻转。患者机制表按原始训练患者、17 名登记重叠患者和其他未登记测试患者分层。A2 的登记重叠患者 residual 为 0，其他测试患者 581 人中 native 错误 36 人，Full 平均真实类别 margin 增量为 +0.235586，错误子集为 -0.274644。A3 的 17 名登记重叠患者 native 均正确，Full margin 增量 +0.302397；其他测试患者 581 人中 native 错误 35 人，Full 平均 margin 增量 +0.222994，错误子集为 -0.259720。各范围均没有直接纠错或误伤。JSL 改变了 logits 和 margin，但没有产生直接推理纠错。谱内/谱外的 native 错误患者 margin 变化及其他总体统计在 `results/jsl_patient_mechanisms.csv`。

## O. JSL 与 DARG 机制

A2/A3 residual 最大比例分别为 0.079900 和 0.079984，均低于 0.08。共享梯度增量均达到并保持 0.001 上限。DARG 五种控制的测试 argmax 均无变化。Disease-Neutral 和 Score-Permuted 会改变邻接、GCN message、CAM 和 logits，但没有纠正或误伤。六模态 signed edge 的正负计数、modified edges、邻接 Frobenius 变化、GCN/direct message 变化均保存在 `audits/mechanism_summary.json`。示例为 A2 Fold 汇总的完整图中 modality 4 有 128589 条 positive enhancement、13321 条 negative suppression，modality 0 有 321/240，所有图统计来自真实 replay。

JSL 合法训练集合的 classwise 审计为 A2 legal 5382 条、native 错误 73 条，A3 legal 5399 条、native 错误 90 条。真实错误 margin 目标在固定张量和 Fold 1 训练成员上方向修复通过，但测试 checkpoint 的 native 错误患者没有正向平均 margin 改善。现有证据支持“目标方向修复已生效”，不支持把性能未提升归因于单一因素。共享梯度上限、谱外能量占主导、错误测试患者的负 margin 变化和 DARG 控制的零 argmax 变化都被记录，不能从这些相关审计单独断言唯一因果原因。

## P. Best/Latest 独立重放

Best 预测、概率和指标 30/30 精确匹配。Latest 模型、optimizer、RNG、relation pairs、合法监督集合、JSL 状态加载后，确定性下一步的参数张量、optimizer state、RNG、logits、概率、argmax、loss 和梯度均 30/30 bitwise 通过。此前审计器的非 bitwise 结果来自共享 checkpoint 对象被第一 probe 原位修改，修复为递归 clone 后重新审计通过。完整记录见 `audits/checkpoint_replay.json`。

## Q. 原作者日志审计

三组日志保留作者字段名称、字段顺序、空格、缩进、精度、Counter、fold 边界和 `/300` 展示分母。前两个 `trn-loss-MF` 使用真实 classification loss，第三项使用作者历史 unsquared ALoss。JSL、DARG 和梯度审计没有写入作者格式日志。`audits/log_format_audit.json` 为 PASS。

## R. 文件与恢复

主要结果为 `results/group_summary.csv`、`results/fold_metrics.csv`、`results/oof_predictions.csv`、`results/paired_contrasts.csv`、`results/historical_contrasts.csv` 和本报告。主要审计为 `audits/preflight.json`、`audits/training_seal.json`、`audits/jsl_margin_alignment_audit.json`、`audits/warmup_pairing.json`、`audits/checkpoint_replay.json`、`audits/mechanism_summary.json`、`audits/log_format_audit.json`、`audits/historical_comparison.json`、`audits/final_audit.json` 和 `sources/source_manifest.json`。

只读 replay 命令为 `cd /model/spromptgl/experiment/experiment83_9_4_tadpole_three_group_jsl_margin_alignment && CUDA_VISIBLE_DEVICES=0 python code/post_audit_e8394.py`。正式训练实现已经封印，不应使用 post-audit 代码修改模型或结果。

训练后清理了 30 份可由 Best/Latest checkpoint 和 OOF/机制表重放的中间预测缓存，共 1,850,902,185 bytes，未改动训练代码、配置、checkpoint、日志或主结果。删除清单和原文件 SHA 保存在 `audits/artifact_pruning.json`。

## S. 最终科研判断

修复错误患者 margin 优化方向后，JSL 的数学目标和梯度方向得到修复，固定张量和 Fold 1 原始训练成员审计均通过。该修复没有带来同一 checkpoint 的直接推理纠错，也没有使 A2 或 A3 超过 E83.9.3 对应结果、E83.9.2-G2 或论文参考均值。A2 相对 A1 的训练组差异为非显著的净 +2，A3 相对 A2 为非显著的净 +2。正式结论为 `NO-GO`，不追加训练组、不调参、不选择性重跑 fold。结果受 17 名 train-test overlap、`val_idx == test_idx`、全数据 RFE、预 CV 标准化和转导图限制，不能作为无污染独立泛化或论文成绩复现。
