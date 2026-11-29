# Experiment 83.9.2 — TADPOLE S02 Fold 2 Cumulative Overlap and DPSL Scope Comparison

## A. STATUS

`COMPLETE_WITH_DISCLOSED_AUDIT_CAVEATS`

四个新训 Fold 2 已完成，36 个继承位置已逐项核验，四组 OOF 均覆盖 598 名患者且每名患者恰好一次。正式结果标记为 `TRAIN_TEST_OVERLAP_CONTAMINATED`。执行、方法保真、Warmup/RNG 配对、checkpoint replay、日志格式和数据身份审计通过。预测 CSV 的训练期自记录 SHA 与正式 CSV SHA 不一致，但患者身份、test membership、概率和指标独立复算一致。请求的 ABIDE 顶层路径未挂载，函数级核验使用归档的字节一致维护副本。E83.9/E83.9.1 Git commit 关联在此运行环境未完成可验证 checkout。

审计状态汇总

| 项目 | 状态 |
|---|---|
| `EXECUTION_AUDIT` | PASS，4/4 新训，36/36 继承核验 |
| `METHOD_FIDELITY` | PASS，源实现已封印，CAM240、DARG、DPSL 配置锁定 |
| `CHECKPOINT_REPLAY` | PASS，Best 4/4、Latest 4/4、Latest 下一步 4/4 |
| `WARMUP_RNG_PAIRING` | PASS，Epoch 1–10 配对，Epoch 10 注入后关系对配对 |
| `DATA_IDENTITY` | PASS，数据和 split SHA 匹配 |
| `LOG_FORMAT_AUDIT` | PASS，作者字段、顺序、空格、`/450` 和精度匹配 |
| `OVERLAP_DISCLOSURE` | PASS，四组全标记训练—测试重叠污染 |

## B. GPU 与正式目录

正式目录为 `/model/spromptgl/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap`。首选 `/data` 写入检查触发 EIO，随后整个正式实验统一使用 `/model`，未清理历史实验，未修改历史 checkpoint。

GPU 为 `PPU-ZW810E`，CUDA 可见设备为 1，显存 `103079215104` bytes。资源探针比较 1、2、4 个 worker 均稳定，1 worker 吞吐最快且满足单 GPU 确定性约束。正式训练使用 `CUDA_VISIBLE_DEVICES=0`、seed 0、每个 worker 一个 group-fold 任务。

## C. 原论文和源码核查

论文和三个仓库均已核查。论文描述了多模态脑疾病图学习、语义 prompt 和关系感知表征，实验包含 598 名 TADPOLE 受试者、六种模态和十折交叉验证。源链接记录在 `audits/source_review.md`。

- 论文：<https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf>
- 作者实现：<https://github.com/wanxixi11/SPromptGL>
- ABIDE 历史实现：<https://github.com/tangaii/SPromptGL>
- TADPOLE 实验仓库：<https://github.com/tangaii/sp>

请求的 ABIDE 文件未出现在当前挂载点

- `history_fold2_3/cumulative.py` 的归档副本 SHA `272af8de693037b0c18e0e47d0e11da151e9477631987bc13ddc66fd0889f428`
- `vendor/history/experiment82_4_6_10_fold8_dual_asd/core.py` 的归档副本 SHA `26a679105737d20e4c528ed0c5118f3a36dd0540f68a204775300e6d0d875dab`

归档实现确认 `setup`、`checked_mask`/`check_mask`、`engine`、原始训练成员追加、原始测试成员保持、DARG 关系重建、4096 个平衡 same/different 关系对、DPSL 合法监督集合、残差屏蔽和 RNG 保持。E83.9 的 `14e9e17` 与 E83.9.1 的 `fdf09ac` 已写入 `protocol.json`，但本运行未宣称 commit checkout 已验证。当前实验实现 SHA 为 `a2cfe2afdeeea8fcddad9a672505cc75fb220e6e4d44cdc5f8f03ac191b7b756`，四组各封印 224 个源文件。

## D. 数据及 split 身份

| 项目 | 核验值 |
|---|---|
| 患者数 | 598 |
| NC/MCI/AD | 209/315/74 |
| 模态维度 | 145/148/3/36/24/9 |
| 总输入维度 | 365 |
| CAM 输出 | 240 |
| data SHA256 | `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc` |
| split SHA256 | `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5` |
| CV | `StratifiedKFold(n_splits=10, shuffle=True, random_state=10)` |
| 历史验证设置 | `val_idx == test_idx` |

保留了全数据 RFE、均值填补、CV 前 StandardScaler、转导患者图、450 epoch、`wait > 200` 和首次严格 test ACC 提升保存 Best。

## E. Fold 2 患者身份

Fold 2 原始训练集为 538 人，原始测试集为 60 人。三名指定患者均在原始 test_idx，均不在原始 train_idx，原始 test_idx 未修改。

| CSV 行号 | 0-based index | RID | 真实标签 | S02 预测 |
|---:|---:|---:|---|---|
| 340 | 339 | 4419 | MCI | NC |
| 457 | 456 | 4197 | MCI | NC |
| 510 | 509 | 4417 | MCI | NC |

## F. 四组定义

| 组 | E83.9.1 继承源 | Fold 2 新增 index | DARG 训练成员 | DPSL 合法成员 | 新增行残差 |
|---|---|---|---:|---:|---|
| G1 | A1 | 339,456,509 | 541 | 538 | 严格为 0 |
| G2 | A2 | 339,456,509 | 541 | 541 | 允许 |
| G3 | B1 | 456,509 | 540 | 538 | 严格为 0 |
| G4 | B2 | 456,509 | 540 | 540 | 允许 |

G1/G2 的 DARG 成员和关系对相同。G3/G4 的 DARG 成员和关系对相同。除 Fold 2 外，G1/G2/G3/G4 分别继承 E83.9.1 A1/A2/B1/B2 的折 1、3、4、5、6、7、8、9、10 正式产物。

## G. S02 初始化

四组均从同一 E83.8.5.2-S02 Fold 2 初始模型、优化器和随机状态开始。初始模型 SHA 为 `527dfa51212b430170ac00239da4bfcd3fd729e6ec6c1a13e187825f8b2437f6`，初始 optimizer SHA 为 `49e71def22a0f209f2174e02b69a2b3d183afcba1d514c7ade9ff86c3c32ea94`，初始 RNG SHA 为 `4626201325cba493c91475dc0580e9a9c1a79a81c56bf8e9eb8b113cdce295d8`。没有从 S02 Best checkpoint 接续训练。

## H. Warmup/RNG 配对

Epoch 1–10 均使用原始 538 名训练成员，逐轮保存 loss、model、optimizer、Python/NumPy/PyTorch CPU/CUDA RNG、关系对和日志。Epoch 10 后模型 SHA 为 `adb6a3685f37f4ba8554dc4762765aeadca743aad96143511a7583deabb5565b`，optimizer SHA 为 `9dbd8b60fc396f08a53417fd83b6980c7864fb4915fe7531148ac59550a79187`，RNG SHA 为 `829f9d296dfdf450cc0a7ac41c1b4726941db3f88b55cf04945dc1e167df9b77`。

注入在 Epoch 10 结束后执行。G1/G2 的 4096 关系对逐元素一致，SHA `381ad22e351801c339b703a17ddde164b49d352cf28be3dbe5b905216db41dcb`。G3/G4 逐元素一致，SHA `6bd0ea7b2b4610460fef5326578699dfb4e38562067283027d0d738fd2babab8`。每组均为 2048 same 和 2048 different。DPSL scope 重建未改变共享主干状态或全局 RNG，训练从 Epoch 11 开始，未逐 epoch 重设 seed。

## I. DARG 扩展训练成员

G1/G2 在 Fold 2 将三名患者追加到 DARG 主干训练，成员数 541。G3/G4 追加 456、509，成员数 540。追加患者参与主干分类训练、DARG 关系训练、Paper-A loss 和原有主干目标。未登记测试患者没有进入训练损失。DARG 梯度 finite 且非零，关系对只来自各组合法扩展训练成员。

## J. DPSL 监督和残差范围

沿用 S02 的 Positive-DCR、双重 Gate、原图支持、signed relation、DARG 对抗和保持损失、MMGPL-12、冻结 RN50 prompt、三分类路由以及 DPSL 谱和残差路径。认知 anchor index 为 4，认知 Gate 目标概率 0.99，其余模态为 0.1，Gate scale 0.01，Direct 0.02，GRL 0.03，Relation BCE 0.05，Conditional Adversarial 0.01，Preservation 0.01，Paper-A loss 0.01，DPSL shared cap 0.001，residual cap 0.08。

G1/G3 仅原始 538 名患者获得 DPSL 专属标签监督，新增患者残差 mask 为 0。G2/G4 扩展 DPSL 合法集合并允许新增患者残差。四组 Fold 2 的实际最大残差比例分别为 G1 `0.0343600`、G2 `0.0111557`、G3 `0.0223658`、G4 `0.0240590`，均低于 0.08。训练审计中的 shared gradient ratio 最大值均低于 0.001。Residual-Off 精确恢复 Native，logit 最大差为 0。

## K. Fold 2 四组正式结果

| 组 | Best epoch | Latest epoch | ACC | AUC_original | AUC_probability | 正确数/60 | Best SHA | Latest SHA |
|---|---:|---:|---:|---:|---:|---:|---|---|
| G1 | 122 | 323 | 0.966667 | 0.981036 | 0.985268 | 58 | `d2d4ef392179135f4838bf504c00c86ca9b246f0c2f9fb0578b87d053abb2c89` | `dde2a7cce169b96e4d810cdbdb99e53dfa41ec55a2846f0c3a4fe24a5814202f` |
| G2 | 96 | 297 | 0.983333 | 0.986111 | 0.999221 | 59 | `f9608f6d2ace70e563f9d0f8455516640ef7e330a1f86f97db7b4e2c17c5a90a` | `8be894e646e4d20cb79f484c5d3144146053eed3c114cccd0a1d05fb83691fe4` |
| G3 | 137 | 338 | 0.966667 | 0.960756 | 0.985646 | 58 | `62fa09fab2efd09f7dae1762a79bc50e1a96c8c0cd43b1b1f7b1286333202ec3` | `45359d5d2050a61162afdbcc70800aacfb5ec63fcdc4099e5d9cd5d9bbccb09c` |
| G4 | 201 | 402 | 0.950000 | 0.971554 | 0.986420 | 57 | `d106875e36f89ff3b3b3b4d735b0909867674b2005f617ca83cd9b80caca4a17` | `031ff6deb19e219f4bc5f8263276ed5c2178df118f8010827d37a421d0f8e5aa` |

## L. 四组十折 ACC/AUC 结果表

均值和标准差为十折 population std。AUC_original 使用历史硬预测 one-hot macro OVR。AUC_probability 为辅助概率 AUC。四组均为训练—测试重叠污染结果。

| 组 | ACC mean ± std | AUC_original mean ± std | AUC_probability mean ± std | 598 人正确 | NC/MCI/AD 正确 |
|---|---|---|---|---:|---|
| G1 | 0.949802 ± 0.016784 | 0.960954 ± 0.018330 | 0.970854 ± 0.022619 | 568 | 200/298/70 |
| G2 | 0.953107 ± 0.019673 | 0.963511 ± 0.019301 | 0.972015 ± 0.023100 | 570 | 201/299/70 |
| G3 | 0.949802 ± 0.016784 | 0.958926 ± 0.017074 | 0.969343 ± 0.023081 | 568 | 200/299/69 |
| G4 | 0.946441 ± 0.022251 | 0.960385 ± 0.019308 | 0.970483 ± 0.022063 | 566 | 202/294/70 |

OOF 预测文件、fold 指标和独立复算文件分别为 `results/oof_predictions.csv`、`results/fold_metrics.csv`、`results/execution_summary.json`。

## M. 对 E83.9.1 增量

| 比较 | ΔACC 十折均值 | ΔAUC_original 十折均值 | 纠正 | 误伤 | 净正确变化 |
|---|---:|---:|---:|---:|---:|
| G1 − E83.9.1-A1 | +0.003333 | +0.001896 | 3 | 1 | +2 |
| G2 − E83.9.1-A2 | +0.005000 | +0.002404 | 4 | 1 | +3 |
| G3 − E83.9.1-B1 | +0.003333 | −0.000132 | 4 | 2 | +2 |
| G4 − E83.9.1-B2 | +0.001667 | +0.000948 | 2 | 1 | +1 |

Fold 2 是唯一新训位置。其余九折为 `INHERITED_VERIFIED_FORMAL`，未重新训练。

历史参照值来自 `results/historical_metrics.csv`。S02 为 ACC `0.934746±0.030327`、AUC_original `0.944340±0.031326`、AUC_probability `0.960281±0.026419`、559/598。E83.9-G1/G2 分别为 ACC `0.944802±0.018386`、`0.946441±0.019596`，AUC_original `0.955968±0.019124`、`0.958572±0.020053`，正确数 565、566。E83.9.1-A1/A2/B1/B2 分别为 ACC `0.946469±0.016410`、`0.948107±0.017600`、`0.946469±0.016410`、`0.944774±0.022545`，AUC_original `0.959057±0.017093`、`0.961108±0.017773`、`0.959057±0.017093`、`0.959437±0.018966`，正确数 566、567、566、565。

## N. G2-G1 及 G4-G3

| 比较 | ΔACC 十折均值 | ΔAUC_original 十折均值 | 纠正 | 误伤 | 净正确变化 |
|---|---:|---:|---:|---:|---:|
| G2 − G1 | +0.003305 | +0.002558 | 8 | 6 | +2 |
| G4 − G3 | −0.003362 | +0.001459 | 6 | 8 | −2 |

G2 在三名新增患者开放 DPSL 标签监督和残差后，完整 OOF 的正确数增加 2。G4 在两名新增患者开放 DPSL 后，ACC 降低但 AUC_original 增加，净正确数降低 2。这是 scope comparison，不能解释为新增残差造成的硬分类翻转。

## O. G1-G3 及 G2-G4

| 比较 | ΔACC 十折均值 | ΔAUC_original 十折均值 | 纠正 | 误伤 | 净正确变化 |
|---|---:|---:|---:|---:|---:|
| G1 − G3 | 0.000000 | +0.002028 | 3 | 3 | 0 |
| G2 − G4 | +0.006667 | +0.003126 | 6 | 2 | +4 |

G1-G3 衡量在 DPSL 隔离条件下额外加入行 340 的影响。G2-G4 衡量在 DPSL 开放条件下额外加入行 340 的影响。交互差异 `(G2-G1)-(G4-G3)` 为 ΔACC `+0.006667`、ΔAUC_original `+0.001098`、纠正差 `+2`、误伤差 `−2`、净正确差 `+4`。

## P. 三名患者逐例变化

硬预测如下。每项 `Native→Full` 均未发生硬分类翻转。

| 行号/index/RID | 真实 | S02 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|---|
| 340/339/4419 | MCI | NC | MCI→MCI | MCI→MCI | MCI→MCI | NC→NC |
| 457/456/4197 | MCI | NC | MCI→MCI | MCI→MCI | MCI→MCI | MCI→MCI |
| 510/509/4417 | MCI | NC | MCI→MCI | MCI→MCI | MCI→MCI | MCI→MCI |

三分类概率按 `NC,MCI,AD` 排列，数值为 `Native→Full`。残差比例和关系对参与次数来自 `results/target_patient_changes.csv`。

| 行号 | 组 | 概率 Native→Full | DARG 成员 | DPSL 标签监督 | CAM240 残差资格 | 实际残差比例 | 关系对次数 |
|---:|---|---|---|---|---|---:|---:|
| 340 | G1 | (0.380163,0.575010,0.044827)→相同 | 是 | 否 | 否 | 0.000000 | 13 |
| 340 | G2 | (0.064819,0.911663,0.023519)→(0.064013,0.912614,0.023373) | 是 | 是 | 是 | 0.003467 | 13 |
| 340 | G3 | (0.364239,0.607931,0.027830)→(0.357430,0.615061,0.027509) | 否 | 否 | 是 | 0.013364 | 0 |
| 340 | G4 | (0.883726,0.089109,0.027166)→(0.892956,0.081084,0.025959) | 否 | 否 | 是 | 0.014816 | 0 |
| 457 | G1 | (0.374536,0.587656,0.037809)→相同 | 是 | 否 | 否 | 0.000000 | 12 |
| 457 | G2 | (0.031580,0.947076,0.021344)→(0.031445,0.947301,0.021254) | 是 | 是 | 是 | 0.002579 | 12 |
| 457 | G3 | (0.024445,0.962481,0.013074)→相同 | 是 | 否 | 否 | 0.000000 | 19 |
| 457 | G4 | (0.034502,0.946332,0.019166)→(0.033220,0.948055,0.018725) | 是 | 是 | 是 | 0.007318 | 19 |
| 510 | G1 | (0.070440,0.903762,0.025798)→相同 | 是 | 否 | 否 | 0.000000 | 24 |
| 510 | G2 | (0.071105,0.903628,0.025267)→(0.070272,0.904626,0.025102) | 是 | 是 | 是 | 0.003349 | 24 |
| 510 | G3 | (0.054710,0.930003,0.015287)→相同 | 是 | 否 | 否 | 0.000000 | 17 |
| 510 | G4 | (0.420013,0.536057,0.043930)→(0.389123,0.568429,0.042448) | 是 | 是 | 是 | 0.020398 | 17 |

三名患者中，行 340 在 G1、G2、G3 被纠正，G4 仍为 NC。行 457 和 510 在四组均被纠正。G3/G4 未把行 340 加入训练，G3 的 MCI 纠正属于联合训练参数变化后的间接变化，G4 没有纠正。新增患者没有造成 Native→Full 的直接硬分类翻转。

## Q. Native/Full 及误伤分析

四个新 Fold 2 的全 60 人 Native→Full argmax flip count 均为 0。G1/G3 的新增患者 Full 与 Native 逐元素一致，残差组件严格为 0。G2/G4 的新增患者有合法残差，残差比例仍低于 0.08，但三名目标患者没有直接 hard flip。

相对 E83.9.1，G1 没有 NC/AD 误伤，G2 有 1 名 NC 误伤，G3 有 1 名 AD 误伤，G4 没有 NC/AD 误伤。训练新增 MCI 患者对其他 NC/AD 的变化仍包含联合主干参数、DARG 关系和 checkpoint 选择的共同作用，不能归因于 DPSL residual 单独纠错。

## R. Best/Latest 审计

`audits/checkpoint_replay.json` 为 PASS。四个 Best 均可重放，概率最大绝对差小于 `3.0e-8`。四个 Latest 均恢复 model 和 optimizer，Latest 下一确定性训练步的 model、optimizer、RNG 哈希逐组一致。`audits/inheritance_audit.json` 记录 144 个继承 artifact，覆盖 36 个 group-fold 位置的 Best、Latest、prediction 和 audit，源目标 SHA 与测试成员身份逐项一致。

训练期 audit 自记录的四个 prediction SHA 与正式 CSV SHA 不同，`audits/prediction_hash_reconciliation.json` 将其标为 `PASS_WITH_STALE_TRAINING_RECORD`。正式 CSV 保留为 canonical artifact，并由患者身份、概率、test membership 和独立指标复算确认。

## S. 原论文训练日志审计

`audits/log_format_audit.json` 为 PASS。`logs/G1_result_Tadpole.txt` 至 `G4_result_Tadpole.txt` 使用真实训练记录，保留三项 `trn-loss-MF`、`trn-auc`、`trn-acc`、`val-auc`、`val-acc`、`Counter`、fold 边界、字段顺序、空格格式、四位精度和真实 `/450` 分母。继承折日志来自 E83.9.1 对应正式记录，Fold 2 日志来自本次逐 epoch 记录。原始 `result_Tadpole.txt` 未被改写。

## T. 结果文件与 handoff

核心结果文件

- `results/final_report.md`
- `results/group_summary.csv`
- `results/fold_metrics.csv`
- `results/oof_predictions.csv`
- `results/target_patient_changes.csv`
- `results/paired_contrasts.csv`
- `audits/preflight.json`
- `audits/method_fidelity.json`
- `audits/warmup_pairing.json`
- `audits/dpsl_scope_audit.json`
- `audits/checkpoint_replay.json`
- `audits/inheritance_audit.json`
- `audits/log_format_audit.json`
- `audits/postrun_integrity.json`

已向 `/model/spromptgl/experiment/handoff.md` 追加唯一章节 `Experiment 83.9.2 — TADPOLE S02 Fold 2 Cumulative Overlap`，内容包含正式路径、GPU/worker、四组定义、4 个新训 Fold 2、36 个继承核验、指标、患者变化、Native/Full、DARG/DPSL 机制、重叠披露、Best/Latest、日志审计、科研判断和恢复命令。

恢复命令，仅用于中断或失败后从真实 Latest 继续

```bash
cd /model/spromptgl/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap
CUDA_VISIBLE_DEVICES=0 python code/run_e8385.py --groups G1 G2 G3 G4 --folds 2 --workers 1
```

## U. 最终科研结论

在训练—测试重叠污染条件下，G2 相对 G1 的 DPSL 开放监督使十折 ACC 和 AUC_original 上升，G4 相对 G3 的对应开放监督使 ACC 下降但 AUC_original 略升。交互差异为正，但不能外推为无偏泛化收益。三名指定 MCI 中，G1/G2/G3 均纠正三人，G4 纠正两人。行 340 在 G3 的纠正是未加入训练患者的间接模型变化，G4 仍错误。四组均没有目标患者的 Native→Full 直接硬分类翻转，额外 DPSL 监督的作用主要通过联合训练后的参数、关系和 checkpoint 轨迹体现。

这些结果是 E83.9.2 的正式累计敏感性分析，不能作为无污染论文复现成绩。历史 S02、E83.9 和 E83.9.1 结果仍应作为独立的历史参考，所有四组结果均保留 `TRAIN_TEST_OVERLAP_CONTAMINATED` 标签。
