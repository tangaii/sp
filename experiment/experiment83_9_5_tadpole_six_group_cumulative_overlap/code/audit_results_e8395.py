"""Full post-training consistency and scope audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / "common"))
sys.path.insert(0, str(CODE))
from fold_checkpoint import sha_file
from run_e8395 import (FOLDS, GROUPS, METHOD_GROUP, added_indices, fold_indices,
                       legal_rows, load_data, prepared_path)

HIST = Path("/model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation")


def main():
    x, y, ids, splits = load_data()
    split_by_fold = {int(item["fold"]): item for item in splits}
    oof = pd.read_csv(ROOT / "results/oof_predictions.csv")
    folds = pd.read_csv(ROOT / "results/fold_metrics.csv")
    summary = pd.read_csv(ROOT / "results/group_summary.csv")
    targets = pd.read_csv(ROOT / "results/target_patient_changes.csv")
    coverage = {}
    for group in GROUPS:
        part = oof[oof.group == group]
        expected_indices = sorted(range(len(y)))
        actual_indices = sorted(part.index_0based.astype(int).tolist())
        exact = len(part) == 598 and part.index_0based.nunique() == 598 and actual_indices == expected_indices
        if not exact:
            raise RuntimeError(f"OOF coverage mismatch for {group}")
        coverage[group] = {"rows": int(len(part)), "unique_indices": int(part.index_0based.nunique()),
                           "exactly_once": True, "status": "PASS"}

    scope = {}
    inheritance = {}
    changed = 0
    inherited = 0
    for group in GROUPS:
        method = METHOD_GROUP[group]
        for fold in FOLDS:
            record = split_by_fold[fold]
            original = np.asarray(record["train_idx"], dtype=np.int64)
            test = np.asarray(record["test_idx"], dtype=np.int64)
            added = added_indices(group, fold)
            path = prepared_path(group, fold)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            checkpoint = torch.load(ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt",
                                    map_location="cpu", weights_only=False)
            expected_extended = np.concatenate([original, added])
            target_legal = legal_rows(group, original, expected_extended)
            if added.size:
                changed += 1
                if payload["train_idx_extended"] != expected_extended.tolist():
                    raise RuntimeError(f"extended membership mismatch {group} fold {fold}")
                if checkpoint["train_idx"] != expected_extended.tolist():
                    raise RuntimeError(f"checkpoint membership mismatch {group} fold {fold}")
            else:
                inherited += 1
                historical = torch.load(HIST / f"groups/{method}/prepared/fold{fold:02d}.pt",
                                        map_location="cpu", weights_only=False)
                if sha_file(ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt") != \
                        sha_file(HIST / f"groups/{method}/best_checkpoints/fold{fold:02d}.pt"):
                    raise RuntimeError(f"inherited checkpoint hash mismatch {group} fold {fold}")
                if payload["test_idx"] != historical["test_idx"]:
                    raise RuntimeError(f"inherited test membership mismatch {group} fold {fold}")
            scope[f"{group}/fold{fold:02d}"] = {
                "method_group": method, "added_idx": added.tolist(),
                "added_count": int(len(added)), "new_train_count": int(len(expected_extended)),
                "expected_legal_count": int(len(target_legal)),
                "prepared_legal_count": int(len(payload["jsl_legal_idx"])),
                "jsl_state_present": payload["jsl"] is not None,
                "dpsl_state_present": any("dpsl" in key.lower() for key in payload["model"]),
                "checkpoint_status": "NEW_FORMAL" if added.size else "VERIFIED_HISTORICAL_INHERITANCE",
                "status": "PASS",
            }
    if changed != 10 or inherited != 50:
        raise RuntimeError(f"position count mismatch changed={changed}, inherited={inherited}")

    target_counts = {}
    for group in GROUPS:
        part = targets[targets.group == group]
        if len(part) != 6:
            raise RuntimeError(f"target patient row count mismatch for {group}")
        target_counts[group] = {
            "rows": int(len(part)),
            "newly_added_rows": int(part.new_training_eligible.sum()),
            "newly_added_rows_jsl_supervised": int((part.new_training_eligible & part.jsl_supervision_eligible).sum()),
            "newly_added_rows_jsl_residual_allowed": int((part.new_training_eligible & part.jsl_residual_eligible).sum()),
            "jsl_supervised_rows": int(part.jsl_supervision_eligible.sum()),
            "jsl_residual_allowed_rows": int(part.jsl_residual_eligible.sum()),
            "native_to_full_flips": int(part.native_to_full_flip.sum()),
            "status": "PASS",
        }
    if len(summary) != 6 or set(summary.group) != set(GROUPS):
        raise RuntimeError("group summary does not contain exactly six formal groups")
    summary_consistency = {}
    for group in GROUPS:
        part = oof[oof.group == group]
        correct = int((part.full_prediction == part.label).sum())
        recorded = int(summary[summary.group == group].iloc[0].correct_598)
        if correct != recorded:
            raise RuntimeError(f"summary/OOF correct count mismatch for {group}")
        summary_consistency[group] = {"oof_correct": correct, "summary_correct": recorded, "status": "PASS"}
    logs = json.loads((ROOT / "audits/log_format_audit.json").read_text())
    if logs["status"] != "PASS" or len(logs["groups"]) != 6:
        raise RuntimeError("log audit is incomplete")
    latest = json.loads((ROOT / "audits/latest_next_step_audit.json").read_text())
    if latest.get("status") != "PASS_PREDICTION_REPLAY":
        raise RuntimeError("latest next-step audit is not PASS_PREDICTION_REPLAY")
    relation = json.loads((ROOT / "audits/relation_pair_audit.json").read_text())
    if relation.get("status") != "PASS" or len(relation["tracks"]) != 10:
        raise RuntimeError("relation audit incomplete")
    spectrum = json.loads((ROOT / "audits/spectrum_identity.json").read_text())
    if spectrum.get("status") != "PASS" or len(spectrum["tracks"]) != 10:
        raise RuntimeError("spectrum audit incomplete")

    final = json.loads((ROOT / "audits/final_audit.json").read_text())
    final["latest_next_step"] = "PASS_PREDICTION_REPLAY"
    final["latest_next_step_runtime_note"] = latest["runtime_note"]
    final["latest_next_step_probability_bitwise"] = {
        key: {"probability_equal_bitwise": value["probability_equal_bitwise"],
              "max_abs_difference": value["probability_max_abs_difference"]}
        for key, value in latest["tracks"].items()
    }
    final["result_consistency"] = "PASS"
    final["full_oof_coverage"] = coverage
    (ROOT / "audits/final_audit.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (ROOT / "audits/result_consistency.json").write_text(json.dumps({
        "status": "PASS", "oof_coverage": coverage, "summary_consistency": summary_consistency,
        "target_patient_counts": target_counts, "changed_positions": changed,
        "historical_inheritance_positions": inherited, "logs": logs,
        "latest_next_step": latest["status"], "relation_tracks": len(relation["tracks"]),
        "spectrum_tracks": len(spectrum["tracks"]), "data_sha256": sha_file(ROOT / "inputs/processed_standard_data.csv"),
        "split_sha256": sha_file(ROOT / "inputs/split_indices.json"),
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "changed": changed, "inherited": inherited,
                      "oof": coverage, "targets": target_counts}, indent=2))


if __name__ == "__main__":
    main()
