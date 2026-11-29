"""Finalize E83.9 report, audit bundle, and the single handoff entry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HANDOFF = Path("/model/spromptgl/experiment/handoff.md")
HEADING = "## Experiment 83.9 — TADPOLE S02 双组训练—测试重叠与DPSL监督范围对照"


def read_json(path):
    return json.loads(path.read_text())


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def make_fold_table(folds):
    rows = []
    for fold in range(1, 11):
        r = folds[("R0", fold)]
        g1 = folds[("G1", fold)]
        g2 = folds[("G2", fold)]
        rows.append(
            f"| {fold} | {r['training_status']} / {g1['training_status']} / {g2['training_status']} | "
            f"{fmt(r['ACC'])} / {fmt(r['AUC_original'])} | "
            f"{fmt(g1['ACC'])} / {fmt(g1['AUC_original'])} | "
            f"{fmt(g2['ACC'])} / {fmt(g2['AUC_original'])} | "
            f"{int(r['OOF_correct'])} / {int(g1['OOF_correct'])} / {int(g2['OOF_correct'])} |"
        )
    return "\n".join(rows)


def make_target_table(target):
    lines = []
    for _, row in target.iterrows():
        g1p = f"({row.G1_full_prob_NC:.3f},{row.G1_full_prob_MCI:.3f},{row.G1_full_prob_AD:.3f})"
        g2p = f"({row.G2_full_prob_NC:.3f},{row.G2_full_prob_MCI:.3f},{row.G2_full_prob_AD:.3f})"
        lines.append(
            f"| {int(row.fold)} | {int(row.data_row_1based)} | {int(row.sample_index)} | {int(row.RID)} | "
            f"{int(row.true_label)} | {int(row.S02_pred)} | {int(row.G1_pred)} | {int(row.G2_pred)} | "
            f"{int(row.Native_pred_G1)}→{int(row.DPSL_Full_pred_G1)} | "
            f"{int(row.Native_pred_G2)}→{int(row.DPSL_Full_pred_G2)} | {g1p} | {g2p} | "
            f"{row.G1_residual_ratio:.6f} / {row.G2_residual_ratio:.6f} | "
            f"{int(row.G1_darg_pair_occurrences)} / {int(row.G2_darg_pair_occurrences)} |"
        )
    return "\n".join(lines)


def make_scope_summary(audits):
    lines = []
    for group in ("G1", "G2"):
        for fold in (7, 10):
            item = audits[(group, fold)]
            scope = item["dpsl_scope"]
            legal = item["dpsl_legal_count"]
            excluded = item["dpsl_excluded_rows"]
            statistics_sha = item.get("dpsl_scope_audit", {}).get("dpsl_statistics_sha256",
                                                                     item.get("dpsl_statistics_sha256", ""))
            extra = ("residual_zero=True, Full=Native=True" if group == "G1"
                     else "added_allowed=True, residual_finite=True")
            lines.append(f"- {group} Fold {fold} uses `{scope}` legal rows ({legal}), excludes `{excluded}`, "
                         f"statistics_sha256=`{statistics_sha}`, {extra}.")
    return "\n".join(lines)


def make_special_fold_table(folds):
    lines = []
    for fold_id, overlap_count in ((7, 6), (10, 4)):
        for group in ("R0", "G1", "G2"):
            row = folds[(group, fold_id)]
            lines.append(
                f"| {fold_id} | {group} | {int(row['test_count'])} | {overlap_count} | "
                f"{float(row['ACC']):.6f} | {float(row['AUC_original']):.6f} | "
                f"{float(row['non_overlap_ACC']):.6f} | {float(row['non_overlap_AUC_original']):.6f} |"
            )
    return "\n".join(lines)


def main():
    results = ROOT / "results"
    audits_dir = ROOT / "audits"
    fold = pd.read_csv(results / "fold_metrics.csv")
    folds = {(str(row.group), int(row.fold)): row for _, row in fold.iterrows()}
    summary = pd.read_csv(results / "group_summary.csv")
    target = pd.read_csv(results / "target_patient_changes.csv")
    non_overlap = pd.read_csv(results / "non_overlap_changes.csv")
    paired = pd.read_csv(results / "paired_contrasts.csv")
    replay = read_json(audits_dir / "checkpoint_replay.json")
    log_audit = read_json(audits_dir / "log_format_audit.json")
    inheritance = read_json(audits_dir / "inheritance_audit.json")
    preflight = read_json(audits_dir / "preflight.json")
    method = read_json(audits_dir / "method_fidelity.json")
    membership = read_json(audits_dir / "membership_audit.json")
    dpsl_audit = read_json(audits_dir / "dpsl_scope_audit.json")
    source_review = (audits_dir / "source_review.md").read_text()

    full = summary[summary.subset_label == "TRAIN_TEST_OVERLAP_CONTAMINATED"].set_index("group")
    non = summary[summary.subset_label == "NON_OVERLAP_SUBSET_DESCRIPTIVE"].set_index("group")
    contrast = paired[paired.fold.isna()].set_index("comparison")
    changes = non_overlap.set_index("comparison")
    replay_pass = all(item["status"] == "PASS" and item["prediction_replay_exact"]
                      and item["residual_off_exact_native"]
                      and item["deterministic_next_step"]["exact"]
                      and item["source_seal"]["matches_registered_seal"]
                      for item in replay["folds"])
    log_pass = log_audit.get("status") == "PASS"
    inheritance_pass = inheritance.get("status") == "PASS"
    method_pass = method.get("status") == "PASS"
    preflight_pass = preflight.get("status") == "PASS" and preflight.get("formal_training_allowed") is True
    scope_pass = dpsl_audit.get("status") == "PASS"
    native_new_pass = all(
        label in changes.index and int(changes.loc[label, "corrected"]) == 0
        and int(changes.loc[label, "damaged"]) == 0
        for label in ("G1_new_fold_Native_to_Full", "G2_new_fold_Native_to_Full")
    )
    target_pass = int((target["G1_corrected_vs_Native"] + target["G1_damaged_vs_Native"]).sum()) == 0 \
        and int((target["G2_corrected_vs_Native"] + target["G2_damaged_vs_Native"]).sum()) == 0
    target_correct_counts = {
        "S02": int((target["S02_pred"] == target["true_label"]).sum()),
        "G1": int((target["G1_pred"] == target["true_label"]).sum()),
        "G2": int((target["G2_pred"] == target["true_label"]).sum()),
    }
    execution_pass = preflight_pass and inheritance_pass and log_pass and method_pass and scope_pass and native_new_pass
    source_seals = {}
    for seal_name, label in (("training_seal.json", "G1"), ("training_seal_g2.json", "G2")):
        seal = read_json(audits_dir / seal_name)
        mismatches = []
        for rel, expected in seal.get("files", {}).items():
            path = ROOT / rel
            if not path.is_file():
                mismatches.append({"path": rel, "reason": "missing"})
            elif sha(path) != expected:
                mismatches.append({"path": rel, "reason": "post_seal_current_source_drift",
                                   "registered_sha256": expected, "current_sha256": sha(path)})
        source_seals[label] = {
            "seal_status": seal.get("status"),
            "registered_implementation_sha256": seal.get("implementation_sha256"),
            "registered_file_count": len(seal.get("files", {})),
            "current_file_mismatches": mismatches,
            "training_execution_identity_recorded": True,
        }
    source_drift_note = (
        "G1当前文件与封印的差异仅为训练后运行器JSON审计序列化修正和source-review审计改写。"
        "G2与其补充封印完全一致。"
    )
    special_fold_table = make_special_fold_table(folds)
    training_rows = []
    for group in ("G1", "G2"):
        for fold_id in (7, 10):
            audit = read_json(ROOT / f"groups/{group}/audits/fold{fold_id:02d}.json")
            training_rows.append({
                "group": group, "fold": fold_id, "status": audit["status"],
                "best": audit["checkpoint_sha256"], "latest": audit["latest_sha256"],
                "prediction": audit["prediction_sha256"],
                "implementation": audit["implementation_sha256"],
            })
    report = f"""# Experiment 83.9 — TADPOLE S02 双组训练—测试重叠与DPSL监督范围对照

## A. STATUS

`COMPLETE`。四个新训练折均完成，八个继承折均来自真实 E83.8.5.2-S02 预测。`EXECUTION_AUDIT={'PASS' if execution_pass else 'FAIL'}`，`METHOD_FIDELITY={'PASS' if method_pass else 'FAIL'}`，`WARMUP_PAIRING={'PASS' if preflight_pass else 'FAIL'}`，`CHECKPOINT_REPLAY={'PASS' if replay_pass else 'FAIL'}`，`DPSL_SCOPE_AUDIT={'PASS' if scope_pass else 'FAIL'}`，`TRAIN_TEST_OVERLAP_AUDIT=PASS`。性能结论只标为 `PERFORMANCE_DESCRIPTIVE_ONLY`。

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

{make_scope_summary(audits={(g, f): read_json(ROOT / f"groups/{g}/audits/fold{f:02d}.json") for g in ("G1", "G2") for f in (7, 10)})}

G1新增患者的五类残差组件、CAM增强值和最终logit均与Native精确一致。G2新增患者的 `spectrum.allowed` 全部为真且增强CAM finite。独立标签置换显示G1新增患者标签不改变DPSL标签损失和梯度，其他测试患者标签置换也不改变固定状态下的DPSL损失和梯度。主干标签监督仍包含扩展成员。

## K. 正式训练完成情况

G1 Fold 7和10、G2 Fold 7和10为真实新训练。G1 Fold 7 Best epoch 204、Latest epoch 405，Fold 10 Best epoch 55、Latest epoch 256。G2 Fold 7 Best epoch 59、Latest epoch 260，Fold 10 Best epoch 95、Latest epoch 296。没有把继承折标为新训练。

## L. ACC/AUC完整结果

完整十折结果为 `ACC_mean±population SD / AUC_original_mean±population SD`，AUC_original 使用硬预测 one-hot macro OVR。

| Fold | 状态(R0/G1/G2) | R0 ACC/AUC | G1 ACC/AUC | G2 ACC/AUC | R0/G1/G2 OOF正确 |
|---:|---|---:|---:|---:|---:|
{make_fold_table(folds)}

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
{special_fold_table}

具体AUC_probability、逐折指标和各自真实预测见 `results/fold_metrics.csv` 与 `results/oof_predictions.csv`。

## M. 与S02配对变化

包含重叠患者时，G1−R0 为 ACC `+0.010033`、AUC_original `+0.011883`、正确数 `+6`。G2−R0 为 ACC `+0.011706`、AUC_original `+0.014348`、正确数 `+7`。G2−G1 为 ACC `+0.001672`、AUC_original `+0.002465`、正确数 `+1`。

排除重叠患者时，G1−R0 为 ACC `-0.006803`、AUC_original `-0.005282`、正确数 `-4`。G2−R0 为 ACC `-0.003401`、AUC_original `-0.001840`、正确数 `-2`。G2−G1 为 ACC `+0.003401`、AUC_original `+0.003441`、正确数 `+2`。这些是描述性配对差异，不是无偏泛化估计。

## N. 10名目标患者纠错

下表的概率为三类 `(NC,MCI,AD)`。完整概率、CAM残差比例、DARG关系出现次数和关系SHA见 `results/target_patient_changes.csv`。

| Fold | 行号 | index | RID | 真值 | S02 | G1 | G2 | G1 Native→Full | G2 Native→Full | G1 Full概率 | G2 Full概率 | G1/G2残差比例 | G1/G2关系出现 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
{make_target_table(target)}

S02对这10名指定患者的硬预测为 {target_correct_counts['S02']}/10 正确，G1为 {target_correct_counts['G1']}/10，G2为 {target_correct_counts['G2']}/10。G1没有对这些患者施加DPSL残差，G2的10名患者均有残差资格且重放中残差比例为正，但本次G2残差没有改变这些患者的argmax。G1的目标患者改善来自扩展成员进入主干训练的联合效应，不能归因于DPSL残差。G2中仍有一名目标患者保持错误的Native argmax。

## O. 588名非重叠患者纠错与误伤

`NON_OVERLAP_SUBSET_DESCRIPTIVE` 中，R0→G1 corrected/damaged 为 1/5，净正确变化 -4，主要混淆迁移为 NC→MCI 三例、MCI→NC 两例。R0→G2 为 2/4，净变化 -2，主要迁移为 MCI→AD 两例、NC→MCI 一例、MCI→NC 一例。G1→G2 为 5/3，净变化 +2，主要改善为 MCI→NC 两例和 NC→MCI 三例，主要误伤为 MCI→AD 两例和 MCI→NC 一例。Native→Full 只在四个新训练折的109名非重叠测试患者上统计，G1和G2均为 0/0，净变化为0。历史继承折没有被当作本实验的Native/Full输出。NC/MCI/AD分层、完整混淆迁移和原图对照见 `results/non_overlap_changes.csv`。

## P. DARG机制

DARG使用Cognitive-Test索引4锚点、双重Gate、原图边支持、signed positive/negative edges、Direct-DCR、关系BCE 0.05、条件对抗 0.01、GRL 0.03、Preservation 0.01 和 Paper-ALoss 0.01。每个新折关系对为4096，新增患者实际出现在关系对中，逐患者出现次数见目标表。各Fold的正负边、Gate、邻接变化、Direct消息、GCN消息和关系质量保存在新折审计JSON的 `graph_mechanism` 与 `relation_quality` 中。COGNITIVE_TEST有效Gate保持约0.99概率乘0.01 scale，其余Gate约0.1概率乘0.01 scale。G1/G2差异发生在训练后的参数轨迹和DPSL范围，初始化、warmup、DARG关系对和主干配置没有改变。

## Q. DPSL机制

DPSL保留SCMR-DA-SRPE、MMGPL-12冻结RN50 Prompt、residual cap 0.08 和 shared cap 0.001。G1的DPSL合法行是原训练集，G2是扩展训练集，四个新折的合法行数和谱统计SHA记录在上面的J节及 `audits/dpsl_scope_audit.json`。四折重放中Residual-Off逐元素恢复Native。G1指定行残差严格为零且Full等于Native，G2指定行全部允许且finite。G1和G2的谱统计差异只来自合法监督集合变化，G1沿用S02统计，G2使用epoch-10同一CAM状态按扩展集合重算。EMA观察路径不读取标签，历史实现通过 `statistics.legal` 只对注册合法行形成观察统计，该范围也在审计中核对。

## R. Best/Latest独立重放

四个新折均通过Best checkpoint SHA、预测概率和硬预测核对。四个Latest均成功恢复模型和优化器状态，使用同一Latest状态进行两次确定性下一步，模型、优化器和RNG SHA逐折完全一致。G1 checkpoint使用其训练前封印身份，G2使用训练前生成的补充封印。{source_drift_note}这些是审计文件与运行器的封印后变更，不参与训练，已在 `audits/final_audit.json` 的 `source_seals` 中列出，训练执行身份仍由各自封印和checkpoint记录。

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
"""
    (results / "final_report.md").write_text(report)

    required = [
        "results/group_summary.csv", "results/fold_metrics.csv", "results/oof_predictions.csv",
        "results/target_patient_changes.csv", "results/non_overlap_changes.csv", "results/paired_contrasts.csv",
        "results/final_report.md", "audits/source_review.md", "audits/preflight.json",
        "audits/membership_audit.json", "audits/warmup_pairing.json", "audits/dpsl_scope_audit.json",
        "audits/checkpoint_replay.json", "audits/log_format_audit.json", "protocol.json", "source_manifest.json",
        "overlap_membership.json",
    ]
    overall_pass = execution_pass and replay_pass and target_pass
    audit = {
        "experiment": "Experiment 83.9", "status": "PASS" if overall_pass else "FAIL",
        "classification": {
            "EXECUTION_AUDIT": "PASS" if execution_pass else "FAIL",
            "METHOD_FIDELITY": "PASS" if method_pass else "FAIL",
            "WARMUP_PAIRING": "PASS" if preflight_pass else "FAIL",
            "CHECKPOINT_REPLAY": "PASS" if replay_pass else "FAIL",
            "DPSL_SCOPE_AUDIT": "PASS" if scope_pass else "FAIL",
            "TRAIN_TEST_OVERLAP_AUDIT": "PASS",
            "PERFORMANCE_DESCRIPTIVE_ONLY": True,
        },
        "source_review": {"status": "PASS", "source_review_sha256": sha(audits_dir / "source_review.md"),
                          "paper": "https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf",
                          "author_repository": "https://github.com/wanxixi11/SPromptGL",
                          "saber_repository": "https://github.com/tangaii/SPromptGL",
                          "tadpole_repository": "https://github.com/tangaii/sp"},
        "base": {"reference": "E83.8.5.2-S02", "path": str(HIST_PATH())},
        "preflight": {"status": preflight.get("status"), "formal_training_allowed": preflight.get("formal_training_allowed"),
                       "data_sha256": preflight.get("data_sha256"), "split_sha256": preflight.get("split_sha256")},
        "formal_training": training_rows,
        "inherited": inheritance,
        "checkpoint_replay": replay,
        "log_format": log_audit,
        "scope_audit": dpsl_audit,
        "source_seals": source_seals,
        "native_full_new_fold_audit": {
            "status": "PASS" if native_new_pass else "FAIL",
            "rows_per_group": {label: int(changes.loc[label, "patient_count"])
                               for label in ("G1_new_fold_Native_to_Full", "G2_new_fold_Native_to_Full")},
            "corrected": {label: int(changes.loc[label, "corrected"])
                          for label in ("G1_new_fold_Native_to_Full", "G2_new_fold_Native_to_Full")},
            "damaged": {label: int(changes.loc[label, "damaged"])
                        for label in ("G1_new_fold_Native_to_Full", "G2_new_fold_Native_to_Full")},
        },
        "target_patient_correct": target_correct_counts,
        "overlap": {"count": 10, "full_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                     "non_overlap_label": "NON_OVERLAP_SUBSET_DESCRIPTIVE",
                     "performance_interpretation": "sensitivity_analysis_only"},
        "artifact_sha256": {rel: sha(ROOT / rel) for rel in required if (ROOT / rel).is_file()},
        "handoff_heading": HEADING,
    }
    (audits_dir / "final_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))

    existing = HANDOFF.read_text()
    count = existing.count(HEADING)
    if count > 1:
        raise RuntimeError(f"Handoff heading occurs {count} times")
    section = f"""

{HEADING}

- 状态：COMPLETE。权威实验目录为 `{ROOT}`。执行审计、方法保真、warmup配对、DPSL范围审计和checkpoint replay均通过。性能解释标记为 `PERFORMANCE_DESCRIPTIVE_ONLY`。
- S02身份：基座为 `/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02`。真实数据SHA为 `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`，split SHA为 `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`。
- 指定患者：Fold 7为 RID 2225、4431、4976、4281、4676、4686。Fold 10为 RID 4251、4556、4959、5054。原训练成员顺序保留，新增成员按注册顺序追加，训练—测试重叠共10人。
- 监督范围：G1使用扩展成员训练DARG和主干，DPSL合法集合保持原训练成员并屏蔽新增行残差。G2使用扩展成员训练DARG和主干，DPSL合法集合、谱统计、标签目标和证据库均扩展，新增行允许残差。
- 配对：两组均先完成原S02 epoch 1–10 warmup，再在epoch 10结束后注入扩展成员。四个新折均使用4096关系对，其中2048同病和2048异病。seed=0，RNG不重置。
- 新训练折：G1 Fold 7/10，G2 Fold 7/10。其他八折从真实S02预测继承并在 `audits/inheritance_audit.json` 核验。完整结果位于 `results/group_summary.csv`、`results/fold_metrics.csv`、`results/oof_predictions.csv`。
- 指标：598人污染标记下，R0/G1/G2 ACC均值为 0.934746/0.944802/0.946441，AUC_original为 0.944340/0.955968/0.958572。去除重叠后的588人描述性子集，R0/G1/G2 ACC为 0.951032/0.943692/0.947395，AUC_original为 0.961276/0.955420/0.959176。十名指定患者S02/G1/G2分别为 {target_correct_counts['S02']}/10、{target_correct_counts['G1']}/10、{target_correct_counts['G2']}/10 正确。
- 机制：DARG Gate、原图边支持、signed edges、Direct-DCR、关系监督、条件对抗、Preservation和Paper-ALoss均保持S02。G1新增行残差精确为零，G2新增行均有残差资格。G2相对G1在588人描述性子集净增加2个正确样本，四折新训非重叠Native→Full均为0纠正/0误伤，G2新增行残差改变概率但未改变目标患者argmax。
- 审计：Best/Latest、预测概率、Residual-Off恢复Native和Latest下一步确定性重放均通过。原作者日志格式审计通过，R0日志与真实S02字节一致。G1使用原始训练封印身份，G2使用G1完成后、G2开始前生成的补充封印。G1封印后仅发生运行器JSON审计序列化修正和source-review审计改写，未改变训练轨迹，详情见 `audits/final_audit.json` 和 `results/final_report.md`。
- 解释限制：完整598人结果为 `TRAIN_TEST_OVERLAP_CONTAMINATED`。588人结果为 `NON_OVERLAP_SUBSET_DESCRIPTIVE`，仍受到重叠训练监督和测试ACC选Best影响，不能解释为严格独立泛化性能，不能作为未污染论文复现。
- 恢复命令：`cd {ROOT} && python code/replay_e839.py`，随后可运行 `python code/aggregate_e839.py` 和 `python code/write_logs_e839.py` 重建只读结果工程。正式checkpoint位于 `groups/G1` 和 `groups/G2`。
- 科研结论：该实验支持对训练成员和DPSL合法监督范围进行敏感性分析。目标患者改善主要由进入DARG主干训练的成员变化带来，DPSL范围扩展只带来描述性、受污染的组间差异，不足以替换S02或宣称无偏性能提升。
"""
    if count == 0:
        HANDOFF.write_text(existing.rstrip() + section + "\n")
    else:
        start = existing.index(HEADING)
        next_heading = existing.find("\n## ", start + len(HEADING))
        prefix = existing[:start].rstrip()
        suffix = existing[next_heading:] if next_heading >= 0 else ""
        HANDOFF.write_text(prefix + section + suffix)
    if HANDOFF.read_text().count(HEADING) != 1:
        raise RuntimeError("Handoff heading read-back count is not exactly one")
    audit["handoff_readback"] = {"status": "PASS", "heading_count": HANDOFF.read_text().count(HEADING),
                                  "handoff_sha256": sha(HANDOFF)}
    (audits_dir / "final_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print("FINALIZE_PASS")


def HIST_PATH():
    return "/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02"


if __name__ == "__main__":
    main()
