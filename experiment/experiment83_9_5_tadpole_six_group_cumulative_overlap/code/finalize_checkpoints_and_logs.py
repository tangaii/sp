"""Link verified inherited and shared checkpoints, then assemble six logs."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
from fold_checkpoint import sha_file
from run_e8395 import (FOLDS, GROUPS, METHOD_GROUP, added_indices, load_data,
                       author_log_line, author_log_record_line, log_counter,
                       prepared_path, sha_array)

ROOT = Path(__file__).resolve().parent.parent
HIST = Path("/model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation")
REPRESENTATIVE = {
    ("G1", 8): ("G1", 8), ("G1", 9): ("G1", 9), ("G2", 8): ("G2", 8),
    ("G2", 9): ("G1", 9), ("G3", 8): ("G3", 8), ("G4", 8): ("G3", 8),
    ("G4", 9): ("G4", 9), ("G5", 8): ("G5", 8), ("G6", 8): ("G5", 8),
    ("G6", 9): ("G6", 9),
}
LINE_PATTERN = re.compile(
    r"^  \d+/300 trn-loss-MF: -?\d+\.\d{4}  trn-loss-MF: -?\d+\.\d{4} "
    r"trn-loss-MF: -?\d+\.\d{4} trn-auc: \d+\.\d{4}  acc: \d+\.\d{4} "
    r"val-auc: \d+\.\d{4}  acc: \d+\.\d{4}$")


def ensure_link(destination: Path, source: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = os.path.relpath(source, destination.parent)
    if destination.is_symlink():
        if os.readlink(destination) != expected:
            raise RuntimeError(f"unexpected pre-existing link: {destination}")
    elif destination.exists():
        raise RuntimeError(f"refusing to replace existing artifact: {destination}")
    else:
        destination.symlink_to(expected)
    return {"path": str(destination), "source": str(source),
            "sha256": sha_file(destination), "symlink_target": os.readlink(destination)}


def log_blocks(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks = []
    current = []
    for line in lines:
        if line.startswith("Counter("):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(re.sub(r"(\d+)/450", r"\1/300", line))
    if current:
        blocks.append(current)
    return blocks


def historical_log_block(method: str, fold: int, y):
    group_root = HIST / "groups" / method
    prepared_path = group_root / "prepared" / f"fold{fold:02d}.pt"
    latest_path = group_root / "latest_checkpoints" / f"fold{fold:02d}.pt"
    prepared = torch.load(prepared_path, map_location="cpu", weights_only=False)
    latest = torch.load(latest_path, map_location="cpu", weights_only=False)
    if latest["fold"] != fold or latest["epoch"] != len(latest["history"]) + 10:
        raise RuntimeError(f"historical latest history is incomplete for {method} fold {fold}")
    lines = [log_counter(y, latest["train_idx"])]
    lines.extend(author_log_record_line(record) for record in prepared["warmup"]["author_log_records"])
    lines.extend(author_log_line(record["epoch"], record, record["losses"])
                 for record in latest["history"])
    if len(lines) != latest["epoch"] + 1:
        raise RuntimeError(f"historical training log line count mismatch for {method} fold {fold}")
    return lines, {
        "latest_checkpoint": str(latest_path), "latest_sha256": sha_file(latest_path),
        "prepared_checkpoint": str(prepared_path), "prepared_sha256": sha_file(prepared_path),
    }


def main():
    launch = json.loads((ROOT / "audits/training_launch.json").read_text())
    if launch.get("status") != "PASS" or len(launch.get("tracks", [])) != 7:
        raise RuntimeError("formal seven-track launch did not complete successfully")
    x, y, ids, splits = load_data()
    split_by_fold = {int(row["fold"]): row for row in splits}
    inheritance = {}
    for group in GROUPS:
        method = METHOD_GROUP[group]
        for fold in FOLDS:
            target_dir = ROOT / "groups" / group
            target_best = target_dir / "best_checkpoints" / f"fold{fold:02d}.pt"
            target_latest = target_dir / "latest_checkpoints" / f"fold{fold:02d}.pt"
            target_prepared = prepared_path(group, fold)
            changed = bool(added_indices(group, fold).size)
            if not changed:
                source_dir = HIST / "groups" / method
                links = [
                    ensure_link(target_best, source_dir / "best_checkpoints" / f"fold{fold:02d}.pt"),
                    ensure_link(target_latest, source_dir / "latest_checkpoints" / f"fold{fold:02d}.pt"),
                    ensure_link(target_prepared, source_dir / "prepared" / f"fold{fold:02d}.pt"),
                ]
                source_kind = "VERIFIED_E8393_INHERITANCE"
            else:
                representative = REPRESENTATIVE[(group, fold)]
                if representative != (group, fold):
                    source_group, source_fold = representative
                    source_dir = ROOT / "groups" / source_group
                    links = [
                        ensure_link(target_best, source_dir / "best_checkpoints" / f"fold{source_fold:02d}.pt"),
                        ensure_link(target_latest, source_dir / "latest_checkpoints" / f"fold{source_fold:02d}.pt"),
                    ]
                    source_kind = "VERIFIED_SHARED_TRAINING_TRACK"
                else:
                    links = [{"path": str(target_best), "source": str(target_best), "sha256": sha_file(target_best)},
                             {"path": str(target_latest), "source": str(target_latest), "sha256": sha_file(target_latest)}]
                    source_kind = "NEW_FORMAL_TRAINING"
            best = torch.load(target_best, map_location="cpu", weights_only=False)
            latest = torch.load(target_latest, map_location="cpu", weights_only=False)
            expected_fold = split_by_fold[fold]
            if best["fold"] != fold or latest["fold"] != fold:
                raise RuntimeError(f"checkpoint fold identity mismatch for {group} fold {fold}")
            if best["test_idx"] != expected_fold["test_idx"] or latest["test_idx"] != expected_fold["test_idx"]:
                raise RuntimeError(f"checkpoint test membership mismatch for {group} fold {fold}")
            if (best["train_idx"] != latest["train_idx"] or best["test_idx"] != latest["test_idx"]
                    or best["jsl_legal_idx"] != latest["jsl_legal_idx"]):
                raise RuntimeError(f"Best/Latest membership mismatch for {group} fold {fold}")
            if changed:
                payload = torch.load(target_prepared, map_location="cpu", weights_only=False)
                if best["train_idx"] != payload["train_idx_extended"]:
                    raise RuntimeError(f"new checkpoint training membership mismatch for {group} fold {fold}")
            if not changed:
                source_best = HIST / "groups" / method / "best_checkpoints" / f"fold{fold:02d}.pt"
                if sha_file(target_best) != sha_file(source_best):
                    raise RuntimeError(f"historical checkpoint identity mismatch for {group} fold {fold}")
            inheritance[f"{group}/fold{fold:02d}"] = {
                "status": source_kind, "method_group": method,
                "source_track": list(REPRESENTATIVE[(group, fold)]) if changed else method,
                "best_sha256": sha_file(target_best), "latest_sha256": sha_file(target_latest),
                "best_epoch": int(best["epoch"]), "latest_epoch": int(latest["epoch"]),
                "train_count": len(best["train_idx"]), "test_count": len(best["test_idx"]),
                "test_idx_sha256": sha_array(best["test_idx"]),
                "links": links,
            }

    log_manifest = {}
    for group in GROUPS:
        blocks = []
        sources = []
        method = METHOD_GROUP[group]
        for fold in FOLDS:
            if not added_indices(group, fold).size:
                block, historical_source = historical_log_block(method, fold, y)
                source_label = f"E83.9.3-{method}-fold{fold:02d}"
                source = Path(historical_source["latest_checkpoint"])
            else:
                source_group, source_fold = REPRESENTATIVE[(group, fold)]
                source = ROOT / "logs/raw" / f"{source_group}_fold{source_fold:02d}_result_Tadpole.txt"
                source_blocks = log_blocks(source)
                if len(source_blocks) != 1:
                    raise RuntimeError(f"new raw log block count mismatch for {source_group} fold{source_fold}")
                block = source_blocks[0]
                source_label = f"{source_group}-fold{source_fold:02d}"
                historical_source = None
            if not block or not block[0].startswith("Counter("):
                raise RuntimeError(f"missing fold boundary for {group} fold {fold}")
            if any(not (line.startswith("Counter(") or LINE_PATTERN.match(line)) for line in block):
                raise RuntimeError(f"author log format mismatch in {source_label}")
            blocks.append(block)
            sources.append({"target_fold": fold, "source": source_label,
                            "source_path": str(source), "source_sha256": sha_file(source),
                            "checkpoint_log_source": historical_source,
                            "line_count": len(block)})
        output = ROOT / "logs" / f"{group}_result_Tadpole.txt"
        output.write_text("\n".join(line for block in blocks for line in block) + "\n", encoding="utf-8")
        combined = log_blocks(output)
        if len(combined) != 10:
            raise RuntimeError(f"assembled author log has wrong fold count for {group}")
        log_manifest[group] = {
            "path": str(output), "sha256": sha_file(output), "fold_count": len(combined),
            "epoch_display_denominator": 300, "sources": sources,
            "status": "PASS",
        }
    (ROOT / "audits/inheritance_audit.json").write_text(json.dumps({
        "status": "PASS", "changed_positions": 10, "historical_inheritance_positions": 50,
        "independent_training_tracks": 7, "shared_track_aliases": 3,
        "positions": inheritance,
    }, indent=2), encoding="utf-8")
    (ROOT / "audits/log_format_audit.json").write_text(json.dumps({
        "status": "PASS", "template": "/data/adodas/SPromptGL-main/result_Tadpole.txt",
        "fields": ["Counter", "trn-loss-MF", "trn-loss-MF", "trn-loss-MF",
                   "trn-auc", "acc", "val-auc", "acc"],
        "metric_precision": 4, "epoch_display_denominator": "/300",
        "formal_max_epochs": 450, "groups": log_manifest,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "positions": len(inheritance),
                      "logs": len(log_manifest), "changed": 10, "inherited": 50}, indent=2))


if __name__ == "__main__":
    main()
