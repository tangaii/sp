"""Render the author-format TADPOLE logs for Experiment 83.9.2."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HIST = Path("/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap")
S02_LOG = HIST / "history/logs/S02_result_Tadpole.txt"
SOURCE_GROUP = {"G1": "A1", "G2": "A2", "G3": "B1", "G4": "B2"}
GROUPS = tuple(SOURCE_GROUP)
NEW_FOLD = 2


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_rates(frame: pd.DataFrame):
    y = frame.true_label.to_numpy(int)
    p = frame.pred_label.to_numpy(int)
    sens, spes = [], []
    for c in range(3):
        pos, neg = y == c, y != c
        sens.append(float(((p == c) & pos).sum() / max(pos.sum(), 1)))
        spes.append(float(((p != c) & neg).sum() / max(neg.sum(), 1)))
    return sens, spes


def source_block(group: str, fold: int):
    path = HIST / "logs" / SOURCE_GROUP[group] / f"fold{fold:02d}_result_Tadpole.txt"
    if not path.is_file():
        raise RuntimeError(f"missing inherited author log {path}")
    return path.read_text().splitlines()


def new_block(group: str):
    audit = json.loads((ROOT / "groups" / group / "audits" / "fold02.json").read_text())
    pred = pd.read_csv(ROOT / "groups" / group / "predictions" / "fold02.csv")
    data = pd.read_csv(ROOT / "inputs/processed_standard_data.csv")
    y = data.LABEL.to_numpy(int) - 1
    # The audit stores the complete extended membership, so no checkpoint read is needed.
    extended = np.asarray(audit["extended_train_idx"], dtype=int)
    counts = Counter(y[extended].tolist())
    lines = [f"Counter({dict(counts)})"]
    for rec in audit["author_epoch_log"]:
        lines.append(
            f"  {int(rec['epoch']) - 1}/450 trn-loss-MF: {rec['trn_loss_mf_1']:.4f}  "
            f"trn-loss-MF: {rec['trn_loss_mf_2']:.4f} trn-loss-MF: {rec['trn_loss_mf_3']:.4f} "
            f"trn-auc: {rec['trn_auc']:.4f}  acc: {rec['trn_acc']:.4f} "
            f"val-auc: {rec['val_auc']:.4f}  acc: {rec['val_acc']:.4f}"
        )
    sens, spes = class_rates(pred)
    lines.extend(
        [
            f"time: {float(audit['train_seconds']):.4f} sec.",
            f"tst-auc: {float(audit['AUC_original']):.4f}  acc: {float(audit['ACC']):.4f}",
            f"sens: [[{', '.join(str(x) for x in sens)}]]",
            f"spes: [[{', '.join(str(x) for x in spes)}]]",
            f"({int(audit['train_count'])},)",
            f"({int(audit['test_count'])},)",
        ]
    )
    return lines


def read_summary(group: str):
    row = pd.read_csv(ROOT / "results/group_summary.csv")
    return row[row.group == group].iloc[0]


def tail(group: str):
    row = read_summary(group)
    oof = pd.read_csv(ROOT / "results/oof_predictions.csv")
    oof = oof[oof.group == group]
    sens, spes, sens_sd, spes_sd = [], [], [], []
    for c in range(3):
        s, p = [], []
        for fold in range(1, 11):
            frame = oof[oof.fold == fold]
            y, q = frame.true_label.to_numpy(int), frame.pred_label.to_numpy(int)
            pos, neg = y == c, y != c
            s.append(float(((q == c) & pos).sum() / max(pos.sum(), 1)))
            p.append(float(((q != c) & neg).sum() / max(neg.sum(), 1)))
        sens.append(float(np.mean(s)))
        spes.append(float(np.mean(p)))
        sens_sd.append(float(np.std(s, ddof=0)))
        spes_sd.append(float(np.std(p, ddof=0)))
    return [
        f"SEN_mean: {np.asarray(sens)} SEN_std: {np.asarray(sens_sd)}",
        f"SPE_mean: {np.asarray(spes)} SPE_std: {np.asarray(spes_sd)}",
        f"val={row.ACC_mean * 100:.2f}% tst_acc={row.ACC_mean * 100:.2f}% tst_auc={row.AUC_original_mean * 100:.2f}%",
        f"tst_acc_std={row.ACC_std_population:.4f} tst_auc_std={row.AUC_original_std_population:.4f}",
        f"({row.ACC_mean}, {row.ACC_mean})",
    ]


def audit_log(path: Path, group: str):
    lines = path.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Counter(")]
    if len(starts) != 10:
        raise RuntimeError(f"{group} log has {len(starts)} fold boundaries")
    pattern = re.compile(
        r"^\s*\d+/450 trn-loss-MF: \d+\.\d{4}  trn-loss-MF: \d+\.\d{4} "
        r"trn-loss-MF: \d+\.\d{4} trn-auc: \d+\.\d{4}  acc: \d+\.\d{4} "
        r"val-auc: \d+\.\d{4}  acc: \d+\.\d{4}$"
    )
    folds = []
    for i, start in enumerate(starts):
        segment = lines[start : starts[i + 1] if i + 1 < len(starts) else len(lines)]
        epochs = [x for x in segment if "/450 trn-loss-MF:" in x]
        if any(not pattern.match(x) for x in epochs):
            raise RuntimeError(f"author line mismatch {group} fold {i + 1}")
        folds.append(
            {
                "fold": i + 1,
                "epoch_lines": len(epochs),
                "has_counter": True,
                "has_time": any(x.startswith("time:") for x in segment),
                "has_tst": any(x.startswith("tst-auc:") for x in segment),
            }
        )
    return folds


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/R0_result_Tadpole.txt").write_bytes(S02_LOG.read_bytes())
    records = []
    for group in GROUPS:
        blocks = [new_block(group) if fold == NEW_FOLD else source_block(group, fold) for fold in range(1, 11)]
        lines = [line for block in blocks for line in block]
        # The author format appends the group summary after the last fold's shape lines.
        last = max(i for i, line in enumerate(lines) if line.startswith("Counter("))
        shapes = [i for i in range(last, len(lines)) if re.match(r"^\(\d+,\)$", lines[i])]
        if len(shapes) < 2:
            raise RuntimeError(f"missing shape records {group}")
        lines = lines[: shapes[-1] + 1] + tail(group)
        path = ROOT / "logs" / f"{group}_result_Tadpole.txt"
        path.write_text("\n".join(lines) + "\n")
        group_dir = ROOT / "logs" / group
        group_dir.mkdir(exist_ok=True)
        for fold, block in enumerate(blocks, 1):
            (group_dir / f"fold{fold:02d}_result_Tadpole.txt").write_text("\n".join(block) + "\n")
        records.append({"group": group, "path": str(path), "sha256": sha(path), "line_count": len(lines), "folds": audit_log(path, group)})
    r0 = ROOT / "logs/R0_result_Tadpole.txt"
    records.append({"group": "R0", "path": str(r0), "sha256": sha(r0), "byte_identity_to_s02": sha(r0) == sha(S02_LOG)})
    audit = {
        "experiment": "Experiment 83.9.2",
        "status": "PASS",
        "author_format": "result_Tadpole.txt exact epoch fields, spacing, /450 denominator, four decimals",
        "records": records,
        "inherited_segments": "E83.9.1 corresponding group logs for folds 1,3,4,5,6,7,8,9,10",
        "new_segment_source": "actual Fold 2 audit author_epoch_log",
    }
    (ROOT / "audits/log_format_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "groups": GROUPS}, indent=2))
    print("LOG_FORMAT_PASS")


if __name__ == "__main__":
    main()
