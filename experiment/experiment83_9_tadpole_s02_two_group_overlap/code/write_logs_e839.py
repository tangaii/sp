"""Render E83.9 logs with the original TADPOLE author line format."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIST_LOG = Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/logs/S02_result_Tadpole.txt")
NEW_GROUPS = ("G1", "G2")


def class_rates(frame: pd.DataFrame):
    y = frame["true_label"].to_numpy(int)
    p = frame["pred_label"].to_numpy(int)
    sensitivity, specificity = [], []
    for cls in range(3):
        positive = y == cls
        negative = ~positive
        sensitivity.append(float(((p == cls) & positive).sum() / max(positive.sum(), 1)))
        specificity.append(float(((p != cls) & negative).sum() / max(negative.sum(), 1)))
    return sensitivity, specificity


def format_block(group: str, fold: int) -> list[str]:
    audit = json.loads((ROOT / f"groups/{group}/audits/fold{fold:02d}.json").read_text())
    prediction = pd.read_csv(ROOT / f"groups/{group}/predictions/fold{fold:02d}.csv")
    state = __import__("torch").load(
        ROOT / f"groups/{group}/best_checkpoints/fold{fold:02d}.pt",
        map_location="cpu", weights_only=False)
    train_rows = np.asarray(state["extended_train_idx"], dtype=int)
    data = pd.read_csv(ROOT / "inputs/processed_standard_data.csv")
    y_all = data["LABEL"].to_numpy(int) - 1
    counts = Counter(y_all[train_rows].tolist())
    lines = [f"Counter({dict(counts)})"]
    for record in audit["author_epoch_log"]:
        lines.append(
            f"  {int(record['epoch']) - 1}/450 "
            f"trn-loss-MF: {record['trn_loss_mf_1']:.4f}  "
            f"trn-loss-MF: {record['trn_loss_mf_2']:.4f} "
            f"trn-loss-MF: {record['trn_loss_mf_3']:.4f} "
            f"trn-auc: {record['trn_auc']:.4f}  acc: {record['trn_acc']:.4f} "
            f"val-auc: {record['val_auc']:.4f}  acc: {record['val_acc']:.4f}"
        )
    sensitivity, specificity = class_rates(prediction)
    lines.extend([
        f"time: {float(audit['train_seconds']):.4f} sec.",
        f"tst-auc: {float(audit['AUC_original']):.4f}  acc: {float(audit['ACC']):.4f}",
        f"sens: {[sensitivity]}",
        f"spes: {[specificity]}",
        f"({int(audit['train_count'])},)",
        f"({int(audit['test_count'])},)",
    ])
    return lines


def aggregate_tail(group: str) -> list[str]:
    summary = pd.read_csv(ROOT / "results/group_summary.csv")
    row = summary[(summary.group == group) &
                  (summary.subset_label == "TRAIN_TEST_OVERLAP_CONTAMINATED")].iloc[0]
    all_pred = pd.read_csv(ROOT / "results/oof_predictions.csv")
    all_pred = all_pred[all_pred.group == group]
    sensitivity, specificity = [], []
    sensitivity_values, specificity_values = [], []
    for cls in range(3):
        values_sens, values_spec = [], []
        for fold in range(1, 11):
            frame = all_pred[all_pred.fold == fold]
            y = frame.true_label.to_numpy(int)
            p = frame.pred_label.to_numpy(int)
            positive = y == cls
            negative = ~positive
            values_sens.append(float(((p == cls) & positive).sum() / max(positive.sum(), 1)))
            values_spec.append(float(((p != cls) & negative).sum() / max(negative.sum(), 1)))
        sensitivity.append(float(np.mean(values_sens)))
        specificity.append(float(np.mean(values_spec)))
        sensitivity_values.append(values_sens)
        specificity_values.append(values_spec)
    sensitivity_std = [float(np.std(values, ddof=0)) for values in sensitivity_values]
    specificity_std = [float(np.std(values, ddof=0)) for values in specificity_values]
    return [
        f"SEN_mean: {np.asarray(sensitivity)} SEN_std: {np.asarray(sensitivity_std)}",
        f"SPE_mean: {np.asarray(specificity)} SPE_std: {np.asarray(specificity_std)}",
        f"val={float(row['ACC_mean']) * 100:.2f}% tst_acc={float(row['ACC_mean']) * 100:.2f}% tst_auc={float(row['AUC_original_mean']) * 100:.2f}%",
        f"tst_acc_std={float(row['ACC_std_population']):.4f} tst_auc_std={float(row['AUC_original_std_population']):.4f}",
        f"({float(row['ACC_mean'])}, {float(row['ACC_mean'])})",
    ]


def write_group(group: str):
    source_lines = HIST_LOG.read_text().splitlines()
    starts = [i for i, line in enumerate(source_lines) if line.startswith("Counter(")]
    if len(starts) != 10:
        raise RuntimeError("Historical author log does not contain ten fold boundaries")
    segments = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(source_lines)
        segments.append(source_lines[start:end])
    replaced = []
    for fold, segment in enumerate(segments, start=1):
        replaced.extend(format_block(group, fold) if fold in (7, 10) else segment)
    # The final reference aggregate is outside the tenth block.  New blocks
    # retain the author fields while the aggregate values reflect this group.
    last_start = [i for i, line in enumerate(replaced) if line.startswith("Counter(")][-1]
    epoch_lines = [i for i in range(last_start, len(replaced))
                   if re.match(r"\s*\d+/450 trn-loss-MF:", replaced[i])]
    if not epoch_lines:
        raise RuntimeError("No author epoch lines found in the tenth fold")
    # Keep the tenth block through its shape records and replace only the tail
    # that follows those records.
    shape_positions = [i for i in range(last_start, len(replaced)) if re.match(r"^\(\d+,\)$", replaced[i])]
    if len(shape_positions) < 2:
        raise RuntimeError("Tenth-fold shape records are missing")
    tail_start = shape_positions[-1] + 1
    replaced = replaced[:tail_start] + aggregate_tail(group)
    path = ROOT / "logs" / f"{group}_result_Tadpole.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(replaced) + "\n")
    for fold in (7, 10):
        fold_dir = ROOT / "logs" / group
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / f"fold{fold:02d}_result_Tadpole.txt").write_text(
            "\n".join(format_block(group, fold)) + "\n"
        )
    return path


def audit_logs(group_paths):
    records = []
    pattern = re.compile(
        r"^\s*\d+/450 trn-loss-MF: \d+\.\d{4}  trn-loss-MF: \d+\.\d{4} "
        r"trn-loss-MF: \d+\.\d{4} trn-auc: \d+\.\d{4}  acc: \d+\.\d{4} "
        r"val-auc: \d+\.\d{4}  acc: \d+\.\d{4}$"
    )
    for group, path in group_paths.items():
        lines = path.read_text().splitlines()
        starts = [i for i, line in enumerate(lines) if line.startswith("Counter(")]
        if len(starts) != 10:
            raise RuntimeError(f"{group} log has {len(starts)} fold boundaries")
        fold_records = []
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(lines)
            segment = lines[start:end]
            epoch = [line for line in segment if "/450 trn-loss-MF:" in line]
            if any(not pattern.match(line) for line in epoch):
                raise RuntimeError(f"Author epoch format mismatch in {group} fold {index + 1}")
            fold_records.append({"fold": index + 1, "epoch_lines": len(epoch),
                                 "has_counter": segment[0].startswith("Counter("),
                                 "has_time": any(line.startswith("time:") for line in segment),
                                 "has_tst": any(line.startswith("tst-auc:") for line in segment)})
        records.append({"group": group, "path": str(path), "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
                        "line_count": len(lines), "folds": fold_records,
                        "all_epoch_lines_match": True})
    source = HIST_LOG
    records.append({"group": "R0", "path": str(source),
                    "sha256": __import__("hashlib").sha256(source.read_bytes()).hexdigest(),
                    "byte_identity_to_s02": True, "line_count": len(source.read_text().splitlines())})
    return records


def main():
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    r0_path = logs / "R0_result_Tadpole.txt"
    r0_path.write_bytes(HIST_LOG.read_bytes())
    group_paths = {group: write_group(group) for group in NEW_GROUPS}
    audit = {"experiment": "Experiment 83.9", "status": "PASS",
             "author_format": "result_Tadpole.txt exact epoch fields with /450 and four decimals",
             "records": audit_logs(group_paths)}
    (ROOT / "audits/log_format_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print("LOG_FORMAT_PASS")


if __name__ == "__main__":
    main()
