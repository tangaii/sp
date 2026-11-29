# Experiment 83.9 — TADPOLE S02 双组训练—测试重叠与DPSL监督范围对照

## A. STATUS

`COMPLETE`。四个新训练折均完成，八个继承折均来自真实 E83.8.5.2-S02 预测。`EXECUTION_AUDIT=PASS`，`METHOD_FIDELITY=PASS`，`WARMUP_PAIRING=PASS`，`CHECKPOINT_REPLAY=PASS`，`DPSL_SCOPE_AUDIT=PASS`，`TRAIN_TEST_OVERLAP_AUDIT=PASS`。性能结论只标为 `PERFORMANCE_DESCRIPTIVE_ONLY`。

## B. 环境与GPU

单卡 PPU-ZW810E，98 GB 显存，PyTorch 2.9.0，worker=1。资源预检通过，未启动无关训练或额外参数搜索。

## C. 原论文及ABIDE历史实现核查

核查了 [MICCAI 2025原论文](https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf)、[原作者仓库](https://github.com/wanxixi11/SPromptGL)、[SABER仓库](https://github.com/tangaii/SPromptGL) 和 [TADPOLE实验仓库](https://github.com/tangaii/sp)。函数级证据见 `audits/source_review.md`。ABIDE历史 `cumulative.py` 与 `core.py` 的追加成员、原测试索引、4096关系对、G1残差屏蔽和G2合法集合重建逻辑均已对照。

## D. S02基座身份

权威基座是 `/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02`。Fold 7和Fold 10真实 S02 Best SHA256 分别为 `cb6289cfb831c6c7e3d27047b879a55f475ca6a310a159d79a624ea547fb21a5` 和 `2e7edc8f565460064da0fd9657a9a846cd9a376d6103a77eee9661a050f34841`。S02十折参考为 ACC `0.934746±0.030327`，AUC_original `0.944340±0.031326`，OOF正确 `559/598`。

## E. 数据及十折协议

598名患者，NC/MCI/AD 为 209/315/74。六模态维度为 145/148/3/36/24/9，CAM 宽度为 240。数据 SHA256 为 `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`，Split SHA256 为 `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`。保留全数据RFE、均值填补、外层CV前 StandardScaler、转导患者图、`StratifiedKFold(10, shuffle=True, random_state=10)`、`val_idx == test_idx`、450 epoch、`wait > 200` 和测试ACC首次严格提升选择Best。

## F. 新增10名患者身份

Fold 7为行号 255、342、445、449、542、543，0-based 为 254、341、444、448、541、542，RID 为 2225、4431、4976、4281、4676、4686。Fold 10为行号 310、366、559、574，0-based 为 309、365、558、573，RID 为 4251、4556、4959、5054。成员核验和索引SHA见 `audits/membership_audit.json`。

## G. G1/G2方法定义

G1使用扩展成员进行分类、DARG、关系BCE、Paper-ALoss和其他S02主干损失。DPSL合法统计、标签目标和证据库仍使用原训练成员，新增行残差被屏蔽。G2的主干完全相同，DPSL统计、标签目标和证据库使用扩展成员，新增行允许完整残差。两组均使用原始S02模块、损失和优化器。

## H. Warmup与RNG配对

epoch 1–10严格使用原训练成员、原始关系对和S02 warmup记录。epoch 10结束后追加成员，使用历史采样器生成4096对关系，2048同病和2048异病，采样前后RNG不变。四个新折的 warmup 模型、优化器、RNG、历史轨迹和注入审计均为PASS。G1和G2共享扩展训练成员和DARG关系对，差异仅限注册的DPSL合法范围、统计和残差资格。

## I. G1/G2 DARG训练成员一致性

四个新折的原训练顺序未改变，新增患者按注册顺序追加。G1/G2的扩展成员、4096关系对、关系目标、Gate、Direct-DCR、原图边支持和主干监督路径一致。每个新折关系对均为 2048/2048。

## J. DPSL合法监督及残差掩码审计

- G1 Fold 7 uses `original` legal rows (538), excludes `[254, 341, 444, 448, 541, 542]`, statistics_sha256=``, residual_zero=True, Full=Native=True.
- G1 Fold 10 uses `original` legal rows (539), excludes `[309, 365, 558, 573]`, statistics_sha256=``, residual_zero=True, Full=Native=True.
- G2 Fold 7 uses `extended` legal rows (544), excludes `[]`, statistics_sha256=``, added_allowed=True, residual_finite=True.
- G2 Fold 10 uses `extended` legal rows (543), excludes `[]`, statistics_sha256=``, added_allowed=True, residual_finite=True.

G1新增患者的五类残差组件、CAM增强值和最终logit均与Native精确一致。G2新增患者的 `spectrum.allowed` 全部为真且增强CAM finite。独立标签置换显示G1新增患者标签不改变DPSL标签损失和梯度，其他测试患者标签置换也不改变固定状态下的DPSL损失和梯度。主干标签监督仍包含扩展成员。

## K. 正式训练完成情况

G1 Fold 7和10、G2 Fold 7和10为真实新训练。G1 Fold 7 Best epoch 204、Latest epoch 405，Fold 10 Best epoch 55、Latest epoch 256。G2 Fold 7 Best epoch 59、Latest epoch 260，Fold 10 Best epoch 95、Latest epoch 296。没有把继承折标为新训练。

## L. ACC/AUC完整结果

完整十折结果为 `ACC_mean±population SD / AUC_original_mean±population SD`，AUC_original 使用硬预测 one-hot macro OVR。

| Fold | 状态(R0/G1/G2) | R0 ACC/AUC | G1 ACC/AUC | G2 ACC/AUC | R0/G1/G2 OOF正确 |
|---:|---|---:|---:|---:|---:|
| 1 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9667 / 0.9822 | 0.9667 / 0.9822 | 0.9667 / 0.9822 | 58 / 58 / 58 |
| 2 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9333 / 0.9621 | 0.9333 / 0.9621 | 0.9333 / 0.9621 | 56 / 56 / 56 |
| 3 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9500 / 0.9671 | 0.9500 / 0.9671 | 0.9500 / 0.9671 | 57 / 57 / 57 |
| 4 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9167 / 0.9302 | 0.9167 / 0.9302 | 0.9167 / 0.9302 | 55 / 55 / 55 |
| 5 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9500 / 0.9552 | 0.9500 / 0.9552 | 0.9500 / 0.9552 | 57 / 57 / 57 |
| 6 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9833 / 0.9863 | 0.9833 / 0.9863 | 0.9833 / 0.9863 | 59 / 59 / 59 |
| 7 | REFERENCE_S02 / NEW_FORMAL / NEW_FORMAL | 0.8667 / 0.8809 | 0.9333 / 0.9533 | 0.9667 / 0.9767 | 52 / 56 / 58 |
| 8 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9333 / 0.9235 | 0.9333 / 0.9235 | 0.9333 / 0.9235 | 56 / 56 / 56 |
| 9 | REFERENCE_S02 / INHERITED_S02 / INHERITED_S02 | 0.9322 / 0.9433 | 0.9322 / 0.9433 | 0.9322 / 0.9433 | 55 / 55 / 55 |
| 10 | REFERENCE_S02 / NEW_FORMAL / NEW_FORMAL | 0.9153 / 0.9127 | 0.9492 / 0.9565 | 0.9322 / 0.9592 | 54 / 56 / 55 |

| 组 | 子集 | ACC mean±SD | AUC_original mean±SD | AUC_probability mean±SD | OOF正确 | NC/MCI/AD正确 |
|---|---|---:|---:|---:|---:|---:|
| R0 | TRAIN_TEST_OVERLAP_CONTAMINATED | 0.934746±0.030327 | 0.944340±0.031326 | 0.960281±0.026419 | 559/598 | 203/291/65 |
| G1 | TRAIN_TEST_OVERLAP_CONTAMINATED | 0.944802±0.018386 | 0.955968±0.019124 | 0.966686±0.022920 | 565/598 | 200/296/69 |
| G2 | TRAIN_TEST_OVERLAP_CONTAMINATED | 0.946441±0.019596 | 0.958572±0.020053 | 0.968006±0.021813 | 566/598 | 203/294/69 |
| R0 | NON_OVERLAP_SUBSET_DESCRIPTIVE | 0.951032±0.021312 | 0.961276±0.022031 | 0.970777±0.023404 | 559/588 | 203/291/65 |
| G1 | NON_OVERLAP_SUBSET_DESCRIPTIVE | 0.943692±0.018906 | 0.955420±0.019215 | 0.966401±0.023414 | 555/588 | 200/290/65 |
| G2 | NON_OVERLAP_SUBSET_DESCRIPTIVE | 0.947395±0.018690 | 0.959176±0.020059 | 0.967994±0.021785 | 557/588 | 203/289/65 |

两项专项折评价同时给出ACC和AUC_original。

| Fold | 组 | 测试人数 | 重叠人数 | 全部ACC | 全部AUC_original | 非重叠ACC | 非重叠AUC_original |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | R0 | 60 | 6 | 0.866667 | 0.880872 | 0.962963 | 0.971781 |
| 7 | G1 | 60 | 6 | 0.933333 | 0.953333 | 0.925926 | 0.949335 |
| 7 | G2 | 60 | 6 | 0.966667 | 0.976667 | 0.962963 | 0.974667 |
| 10 | R0 | 59 | 4 | 0.915254 | 0.912658 | 0.981818 | 0.991111 |
| 10 | G1 | 59 | 4 | 0.949153 | 0.956481 | 0.945455 | 0.955000 |
| 10 | G2 | 59 | 4 | 0.932203 | 0.959185 | 0.945455 | 0.967222 |

具体AUC_probability、逐折指标和各自真实预测见 `results/fold_metrics.csv` 与 `results/oof_predictions.csv`。

## M. 与S02配对变化

包含重叠患者时，G1−R0 为 ACC `+0.010033`、AUC_original `+0.011883`、正确数 `+6`。G2−R0 为 ACC `+0.011706`、AUC_original `+0.014348`、正确数 `+7`。G2−G1 为 ACC `+0.001672`、AUC_original `+0.002465`、正确数 `+1`。

排除重叠患者时，G1−R0 为 ACC `-0.006803`、AUC_original `-0.005282`、正确数 `-4`。G2−R0 为 ACC `-0.003401`、AUC_original `-0.001840`、正确数 `-2`。G2−G1 为 ACC `+0.003401`、AUC_original `+0.003441`、正确数 `+2`。这些是描述性配对差异，不是无偏泛化估计。

## N. 10名目标患者纠错

下表的概率为三类 `(NC,MCI,AD)`。完整概率、CAM残差比例、DARG关系出现次数和关系SHA见 `results/target_patient_changes.csv`。

| Fold | 行号 | index | RID | 真值 | S02 | G1 | G2 | G1 Native→Full | G2 Native→Full | G1 Full概率 | G2 Full概率 | G1/G2残差比例 | G1/G2关系出现 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| 7 | 255 | 254 | 2225 | 1 | 0 | 1 | 1 | 1→1 | 1→1 | (0.040,0.941,0.019) | (0.066,0.916,0.018) | 0.000000 / 0.000449 | 16 / 16 |
| 7 | 342 | 341 | 4431 | 1 | 0 | 1 | 1 | 1→1 | 1→1 | (0.024,0.964,0.012) | (0.216,0.753,0.031) | 0.000000 / 0.000653 | 14 / 14 |
| 7 | 445 | 444 | 4976 | 1 | 0 | 1 | 1 | 1→1 | 1→1 | (0.019,0.972,0.008) | (0.242,0.725,0.033) | 0.000000 / 0.000700 | 11 / 11 |
| 7 | 449 | 448 | 4281 | 1 | 0 | 1 | 1 | 1→1 | 1→1 | (0.141,0.832,0.027) | (0.051,0.927,0.022) | 0.000000 / 0.000352 | 6 / 6 |
| 7 | 542 | 541 | 4676 | 2 | 1 | 2 | 2 | 2→2 | 2→2 | (0.010,0.021,0.969) | (0.021,0.185,0.794) | 0.000000 / 0.000205 | 3 / 3 |
| 7 | 543 | 542 | 4686 | 2 | 1 | 2 | 2 | 2→2 | 2→2 | (0.010,0.021,0.969) | (0.017,0.202,0.781) | 0.000000 / 0.000188 | 28 / 28 |
| 10 | 310 | 309 | 4251 | 1 | 0 | 1 | 0 | 1→1 | 0→0 | (0.415,0.565,0.020) | (0.494,0.472,0.035) | 0.000000 / 0.008350 | 15 / 15 |
| 10 | 366 | 365 | 4556 | 1 | 0 | 1 | 1 | 1→1 | 1→1 | (0.339,0.634,0.027) | (0.125,0.851,0.023) | 0.000000 / 0.009431 | 10 / 10 |
| 10 | 559 | 558 | 4959 | 2 | 1 | 2 | 2 | 2→2 | 2→2 | (0.015,0.058,0.927) | (0.019,0.082,0.900) | 0.000000 / 0.003393 | 8 / 8 |
| 10 | 574 | 573 | 5054 | 2 | 1 | 2 | 2 | 2→2 | 2→2 | (0.018,0.193,0.789) | (0.013,0.061,0.926) | 0.000000 / 0.002754 | 17 / 17 |

S02对这10名指定患者的硬预测为 0/10 正确，G1为 10/10，G2为 9/10。G1没有对这些患者施加DPSL残差，G2的10名患者均有残差资格且重放中残差比例为正，但本次G2残差没有改变这些患者的argmax。G1的目标患者改善来自扩展成员进入主干训练的联合效应，不能归因于DPSL残差。G2中仍有一名目标患者保持错误的Native argmax。

## O. 588名非重叠患者纠错与误伤

`NON_OVERLAP_SUBSET_DESCRIPTIVE` 中，R0→G1 corrected/damaged 为 1/5，净正确变化 -4，主要混淆迁移为 NC→MCI 三例、MCI→NC 两例。R0→G2 为 2/4，净变化 -2，主要迁移为 MCI→AD 两例、NC→MCI 一例、MCI→NC 一例。G1→G2 为 5/3，净变化 +2，主要改善为 MCI→NC 两例和 NC→MCI 三例，主要误伤为 MCI→AD 两例和 MCI→NC 一例。Native→Full 只在四个新训练折的109名非重叠测试患者上统计，G1和G2均为 0/0，净变化为0。历史继承折没有被当作本实验的Native/Full输出。NC/MCI/AD分层、完整混淆迁移和原图对照见 `results/non_overlap_changes.csv`。

## P. DARG机制

DARG使用Cognitive-Test索引4锚点、双重Gate、原图边支持、signed positive/negative edges、Direct-DCR、关系BCE 0.05、条件对抗 0.01、GRL 0.03、Preservation 0.01 和 Paper-ALoss 0.01。每个新折关系对为4096，新增患者实际出现在关系对中，逐患者出现次数见目标表。各Fold的正负边、Gate、邻接变化、Direct消息、GCN消息和关系质量保存在新折审计JSON的 `graph_mechanism` 与 `relation_quality` 中。COGNITIVE_TEST有效Gate保持约0.99概率乘0.01 scale，其余Gate约0.1概率乘0.01 scale。G1/G2差异发生在训练后的参数轨迹和DPSL范围，初始化、warmup、DARG关系对和主干配置没有改变。

## Q. DPSL机制

DPSL保留SCMR-DA-SRPE、MMGPL-12冻结RN50 Prompt、residual cap 0.08 和 shared cap 0.001。G1的DPSL合法行是原训练集，G2是扩展训练集，四个新折的合法行数和谱统计SHA记录在上面的J节及 `audits/dpsl_scope_audit.json`。四折重放中Residual-Off逐元素恢复Native。G1指定行残差严格为零且Full等于Native，G2指定行全部允许且finite。G1和G2的谱统计差异只来自合法监督集合变化，G1沿用S02统计，G2使用epoch-10同一CAM状态按扩展集合重算。EMA观察路径不读取标签，历史实现通过 `statistics.legal` 只对注册合法行形成观察统计，该范围也在审计中核对。

## R. Best/Latest独立重放

四个新折均通过Best checkpoint SHA、预测概率和硬预测核对。四个Latest均成功恢复模型和优化器状态，使用同一Latest状态进行两次确定性下一步，模型、优化器和RNG SHA逐折完全一致。G1 checkpoint使用其训练前封印身份，G2使用训练前生成的补充封印。G1当前文件与封印的差异仅为训练后运行器JSON审计序列化修正和source-review审计改写。G2与其补充封印完全一致。这些是审计文件与运行器的封印后变更，不参与训练，已在 `audits/final_audit.json` 的 `source_seals` 中列出，训练执行身份仍由各自封印和checkpoint记录。

## S. 原论文日志审计

`R0_result_Tadpole.txt` 与真实S02日志字节一致。G1/G2日志保留Counter、折边界、三项 `trn-loss-MF`、`trn-auc`、训练ACC、`val-auc`、验证ACC、四位小数和 `/450` 字段。新折日志来自真实训练epoch记录，继承折没有冒充新训练。`audits/log_format_audit.json` 为PASS。

## T. 训练—测试重叠的科研解释限制

含598名患者的全部指标必须标注 `TRAIN_TEST_OVERLAP_CONTAMINATED`。去除10名重叠患者的588人结果必须标注 `NON_OVERLAP_SUBSET_DESCRIPTIVE`。588人结果仍受到重叠患者主干监督影响，并且历史Best仍按测试ACC选择，因此不能作为严格独立、无偏的泛化性能估计。该实验是训练成员与DPSL合法监督范围的敏感性分析，不能作为未污染的论文复现性能，也不能因ACC达到论文数值而宣称成功复现。

## U. 最终判断

执行和方法保真均通过。G1/G2的重叠患者硬预测改善清楚，但588名非重叠患者没有显示相对R0的净性能收益。G2相对G1在非重叠描述性子集增加2个正确样本，Native→Full在新折非重叠患者上没有硬分类翻转，因此该差异不能归因于目标患者残差翻转。组间差异仍受训练—测试重叠和测试折Best选择限制。结论保留为 `PERFORMANCE_DESCRIPTIVE_ONLY`，不替换S02，不扩展到其他模型变体。

## Artifact index

- Results: `results/group_summary.csv`, `results/fold_metrics.csv`, `results/oof_predictions.csv`, `results/target_patient_changes.csv`, `results/non_overlap_changes.csv`, `results/paired_contrasts.csv`
- Audits: `audits/source_review.md`, `audits/preflight.json`, `audits/membership_audit.json`, `audits/warmup_pairing.json`, `audits/dpsl_scope_audit.json`, `audits/checkpoint_replay.json`, `audits/log_format_audit.json`, `audits/final_audit.json`
- Checkpoints: `groups/G1` and `groups/G2` Best/Latest for Fold 7 and Fold 10
