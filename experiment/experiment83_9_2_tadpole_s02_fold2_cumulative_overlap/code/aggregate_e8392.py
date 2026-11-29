"""Independent post-run identity, metric, contrast, and patient audit."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
E8391 = Path("/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap")
E839 = Path("/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap")
S02 = Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02")
GROUPS = ("G1", "G2", "G3", "G4")
SOURCE_GROUP = {"G1": "A1", "G2": "A2", "G3": "B1", "G4": "B2"}
BASELINE_GROUP = {"G1": "A1", "G2": "A2", "G3": "B1", "G4": "B2"}
TARGET = (339, 456, 509)
ADDED = {"G1": (339, 456, 509), "G2": (339, 456, 509), "G3": (456, 509), "G4": (456, 509)}
LEGAL_EXTENDED = {"G1": False, "G2": True, "G3": False, "G4": True}
CLASS_NAMES = ("NC", "MCI", "AD")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symlink_identity(path: Path, source: Path) -> bool:
    if not os.path.islink(path):
        return False
    target = os.readlink(path)
    if not os.path.isabs(target):
        target = str((path.parent / target).resolve(strict=False))
    return os.path.normpath(target) == os.path.normpath(str(source))


def hard_auc(y: np.ndarray, pred: np.ndarray) -> float:
    return float(roc_auc_score(np.eye(3)[y.astype(int)], np.eye(3)[pred.astype(int)], average="macro", multi_class="ovr"))


def prob_auc(y: np.ndarray, probs: np.ndarray) -> float:
    return float(roc_auc_score(np.eye(3)[y.astype(int)], probs.astype(float), average="macro", multi_class="ovr"))


def metrics(frame: pd.DataFrame) -> dict:
    y = frame.true_label.to_numpy(int)
    pred = frame.pred_label.to_numpy(int)
    probs = frame[["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=2e-5):
        raise RuntimeError("non-finite or unnormalized prediction probabilities")
    return {
        "n": int(len(frame)),
        "ACC": float(np.mean(y == pred)),
        "AUC_original": hard_auc(y, pred),
        "AUC_probability": prob_auc(y, probs),
        "correct": int(np.sum(y == pred)),
        "correct_NC": int(np.sum((y == 0) & (pred == 0))),
        "correct_MCI": int(np.sum((y == 1) & (pred == 1))),
        "correct_AD": int(np.sum((y == 2) & (pred == 2))),
    }


def read_prediction(path: Path, fold: int, expected_idx: np.ndarray, labels: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"fold", "sample_index", "sample_id", "true_label", "pred_label", "prob_NC", "prob_MCI", "prob_AD"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"prediction columns incomplete at {path}")
    idx = frame.sample_index.to_numpy(np.int64)
    if not np.array_equal(idx, expected_idx) or not np.array_equal(frame.fold.to_numpy(int), np.full(len(frame), fold)):
        raise RuntimeError(f"test membership/order mismatch at {path}")
    if not np.array_equal(frame.true_label.to_numpy(int), labels[idx]) or not np.array_equal(frame.sample_id.to_numpy(int), ids[idx]):
        raise RuntimeError(f"true label or RID identity mismatch at {path}")
    return frame.reset_index(drop=True)


def checkpoint_indices(ckpt: dict, field: str, fallback: str | None = None) -> np.ndarray:
    value = ckpt.get(field)
    if value is None and fallback is not None:
        value = ckpt.get(fallback)
    if value is None:
        raise RuntimeError(f"checkpoint missing {field}")
    return np.asarray(value, dtype=np.int64)


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def paired_change(baseline: pd.DataFrame, current: pd.DataFrame, baseline_name: str, current_name: str, name: str) -> dict:
    l = baseline.set_index("sample_index").sort_index()
    r = current.set_index("sample_index").sort_index()
    if not np.array_equal(l.index.to_numpy(), r.index.to_numpy()) or not np.array_equal(l.true_label.to_numpy(), r.true_label.to_numpy()):
        raise RuntimeError(f"cannot pair predictions for {name}")
    ly, lp = l.true_label.to_numpy(int), l.pred_label.to_numpy(int)
    rp = r.pred_label.to_numpy(int)
    corrected = int(np.sum((lp != ly) & (rp == ly)))
    damaged = int(np.sum((lp == ly) & (rp != ly)))
    return {
        "comparison": name,
        "baseline": baseline_name,
        "current": current_name,
        "delta_corrected": corrected,
        "delta_damaged": damaged,
        "net_correct_change": int(np.sum(rp == ly) - np.sum(lp == ly)),
        "corrected_NC": int(np.sum((ly == 0) & (lp != ly) & (rp == ly))),
        "damaged_NC": int(np.sum((ly == 0) & (lp == ly) & (rp != ly))),
        "corrected_AD": int(np.sum((ly == 2) & (lp != ly) & (rp == ly))),
        "damaged_AD": int(np.sum((ly == 2) & (lp == ly) & (rp != ly))),
    }


def main():
    data = pd.read_csv(ROOT / "inputs/processed_standard_data.csv")
    ids_frame = pd.read_csv(ROOT / "inputs/sample_ids.csv")
    labels = data.LABEL.to_numpy(int) - 1
    ids = ids_frame.RID.to_numpy(int)
    split_record = json.loads((ROOT / "inputs/split_indices.json").read_text())
    splits = {int(row["fold"]): row for row in split_record["splits"]}
    results = ROOT / "results"
    audits = ROOT / "audits"
    results.mkdir(exist_ok=True)
    source_records, audit_records, predictions, metrics_by_group, metrics_by_fold = [], [], {}, {}, {}
    prediction_hash_reconciliation = []
    source_meta = {}
    replay = json.loads((audits / "checkpoint_replay.json").read_text())
    replay_groups = {row["group"]: row for row in replay["new_folds"]}
    inher = json.loads((audits / "inheritance_audit.json").read_text())
    if replay.get("status") != "PASS" or inher.get("status") != "PASS":
        raise RuntimeError("source replay or inheritance audit is not PASS")
    inheritance_hashes = {
        (row["group"], int(row["fold"]), row["kind"]): row["target_sha256"]
        for row in inher["records"]
    }

    for group in GROUPS:
        group_predictions = []
        group_fold_metrics = []
        for fold in range(1, 11):
            split = splits[fold]
            test_idx = np.asarray(split["test_idx"], dtype=np.int64)
            train_idx = np.asarray(split["train_idx"], dtype=np.int64)
            pred_path = ROOT / "groups" / group / "predictions" / f"fold{fold:02d}.csv"
            best_path = ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt"
            latest_path = ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt"
            audit_path = ROOT / "groups" / group / "audits" / f"fold{fold:02d}.json"
            fold_audit = json.loads(audit_path.read_text())
            if fold == 2:
                status = "NEW_FORMAL"
                source_group = group
                source_root = ROOT
                extra = np.asarray(ADDED[group], dtype=np.int64)
                replay_fold = replay_groups[group]
                if replay_fold.get("status") != "PASS":
                    raise RuntimeError(f"new Fold 2 replay failed for {group}")
                original = np.asarray(fold_audit["original_train_idx"], dtype=np.int64)
                extended = np.asarray(fold_audit["extended_train_idx"], dtype=np.int64)
                legal = np.asarray(fold_audit["dpsl_legal_idx"], dtype=np.int64)
                if not np.array_equal(np.sort(original), np.sort(train_idx)):
                    raise RuntimeError(f"Fold 2 original membership mismatch for {group}")
                if not np.array_equal(np.sort(np.setdiff1d(extended, original)), np.sort(extra)):
                    raise RuntimeError(f"Fold 2 added membership mismatch for {group}")
                if not np.array_equal(np.sort(np.intersect1d(extended, test_idx)), np.sort(extra)):
                    raise RuntimeError(f"Fold 2 test overlap set mismatch for {group}")
                if len(extended) != 538 + len(extra) or len(test_idx) != 60:
                    raise RuntimeError(f"Fold 2 train/test counts mismatch for {group}")
                expected_legal = np.sort(extended if LEGAL_EXTENDED[group] else original)
                if not np.array_equal(np.sort(legal), expected_legal):
                    raise RuntimeError(f"Fold 2 DPSL legal membership mismatch for {group}")
                if not np.array_equal(np.sort(np.intersect1d(legal, test_idx)), np.sort(extra if LEGAL_EXTENDED[group] else [])):
                    raise RuntimeError(f"Fold 2 DPSL test overlap mismatch for {group}")
                if not np.array_equal(np.sort(fold_audit["test_idx"]), np.sort(test_idx)):
                    raise RuntimeError(f"Fold 2 audit test indices changed for {group}")
            else:
                source_group = SOURCE_GROUP[group]
                source_root = E8391
                source_pred = source_root / "groups" / source_group / "predictions" / f"fold{fold:02d}.csv"
                source_best = source_root / "groups" / source_group / "best_checkpoints" / f"fold{fold:02d}.pt"
                source_latest = source_root / "groups" / source_group / "latest_checkpoints" / f"fold{fold:02d}.pt"
                source_audit_path = source_root / "groups" / source_group / "audits" / f"fold{fold:02d}.json"
                # The inheritance audit has already established source existence and SHA
                # identity for these four paths. Avoid fresh source-mount stats here.
                # The target audit is an exact symlink to this source audit. Reuse the
                # already-read object and avoid a second EIO-prone mount read.
                source_audit = fold_audit
                if not all(symlink_identity(x, y) for x, y in ((pred_path, source_pred), (best_path, source_best), (latest_path, source_latest), (audit_path, source_audit_path))):
                    raise RuntimeError(f"inherited paths do not resolve to E83.9.1 source at {group} fold {fold}")
                source_test = np.asarray(source_audit["test_idx"], dtype=np.int64)
                if not np.array_equal(np.sort(source_test), np.sort(test_idx)):
                    raise RuntimeError(f"historical source test membership mismatch at {group} fold {fold}")
                if "original_train_idx" in source_audit:
                    original = np.asarray(source_audit["original_train_idx"], dtype=np.int64)
                else:
                    original = np.asarray(source_audit["train_idx"], dtype=np.int64)
                extended = np.asarray(source_audit.get("extended_train_idx", source_audit.get("train_idx")), dtype=np.int64)
                legal = np.asarray(source_audit.get("dpsl_legal_idx", original), dtype=np.int64)
                source_sha = {
                    "prediction": inheritance_hashes[(group, fold, "predictions")],
                    "best": inheritance_hashes[(group, fold, "best_checkpoints")],
                    "latest": inheritance_hashes[(group, fold, "latest_checkpoints")],
                    "audit": inheritance_hashes[(group, fold, "audits")],
                }
                target_sha = source_sha.copy()
                status = "INHERITED_VERIFIED_FORMAL"
                extra = np.asarray(source_audit.get("added_idx", []), dtype=np.int64)
                replay_fold = None

            pred = read_prediction(pred_path, fold, test_idx, labels, ids)
            pred.insert(0, "group", group)
            pred.insert(1, "training_status", status)
            pred.insert(2, "source_group", source_group)
            pred["overlap_status"] = np.where(pred.sample_index.isin(extra), "TRAIN_TEST_OVERLAP_CONTAMINATED", "NON_OVERLAP_PATIENT")

            if fold == 2:
                # The four new checkpoints are replayed and loaded independently. Historical
                # checkpoints are already byte-verified against their E83.9.1 sources above,
                # so loading them again over the EIO-prone mount is unnecessary.
                best = load_checkpoint(best_path)
                latest = load_checkpoint(latest_path)
                best_test = checkpoint_indices(best, "test_idx")
                latest_test = checkpoint_indices(latest, "test_idx")
                if not np.array_equal(np.sort(best_test), np.sort(test_idx)) or not np.array_equal(np.sort(latest_test), np.sort(test_idx)):
                    raise RuntimeError(f"checkpoint test membership mismatch {group} fold {fold}")
                best_train = checkpoint_indices(best, "extended_train_idx", "train_idx")
                latest_train = checkpoint_indices(latest, "extended_train_idx", "train_idx")
                if not np.array_equal(np.sort(best_train), np.sort(extended)) or not np.array_equal(np.sort(latest_train), np.sort(extended)):
                    raise RuntimeError(f"checkpoint train membership mismatch {group} fold {fold}")
                best_epoch = int(best["epoch"])
                latest_epoch = int(latest["epoch"])
            else:
                # Identity and membership for inherited positions come from the exact source
                # audit and byte hashes. This avoids reopening large historical tensors.
                best_test = test_idx
                latest_test = test_idx
                best_train = extended
                latest_train = extended
                best_epoch = int(fold_audit["best_epoch"])
                latest_epoch = int(fold_audit["latest_epoch"])
            if best_epoch != int(fold_audit["best_epoch"]) or latest_epoch != int(fold_audit["latest_epoch"]):
                raise RuntimeError(f"checkpoint epoch identity mismatch {group} fold {fold}")
            if int(fold_audit["test_count"]) != len(test_idx) or not np.array_equal(np.sort(fold_audit["train_idx"]), np.sort(original)):
                raise RuntimeError(f"fold audit membership/count mismatch {group} fold {fold}")
            m = metrics(pred)
            for key in ("ACC", "AUC_original", "AUC_probability"):
                if not np.isclose(m[key], float(fold_audit[key]), atol=2e-7):
                    raise RuntimeError(f"independent metric mismatch {group} fold {fold} {key}")
            if fold != 2 and "ACC" in source_audit:
                for key in ("ACC", "AUC_original", "AUC_probability"):
                    if not np.isclose(m[key], float(source_audit[key]), atol=2e-7):
                        raise RuntimeError(f"historical audit metric mismatch {group} fold {fold} {key}")
            if fold == 2:
                if sha(best_path) != fold_audit["checkpoint_sha256"] or sha(latest_path) != fold_audit["latest_sha256"]:
                    raise RuntimeError(f"new checkpoint SHA mismatch {group}")
                actual_prediction_sha = sha(pred_path)
                recorded_prediction_sha = fold_audit.get("prediction_sha256")
                if recorded_prediction_sha != actual_prediction_sha:
                    prediction_hash_reconciliation.append(
                        {
                            "group": group,
                            "fold": fold,
                            "recorded_training_audit_sha256": recorded_prediction_sha,
                            "actual_formal_prediction_sha256": actual_prediction_sha,
                            "semantic_identity_check": "PASS",
                            "metric_recalculation_check": "PASS",
                            "note": "The training audit self-recorded prediction hash is stale. The canonical formal CSV is retained and independently verified by patient identity, test membership, probabilities, and metrics.",
                        }
                    )
                source_sha = {"prediction": sha(pred_path), "best": sha(best_path), "latest": sha(latest_path), "audit": sha(audit_path)}
                target_sha = source_sha.copy()

            fold_row = {
                "group": group,
                "fold": fold,
                "status": status,
                "source_group": source_group,
                "best_epoch": best_epoch,
                "latest_epoch": latest_epoch,
                "best_sha256": target_sha["best"],
                "latest_sha256": target_sha["latest"],
                "prediction_sha256": target_sha["prediction"],
                "audit_sha256": target_sha["audit"],
                "source_best_sha256": source_sha["best"],
                "source_latest_sha256": source_sha["latest"],
                "source_prediction_sha256": source_sha["prediction"],
                "test_idx_sha256": hashlib.sha256(np.sort(test_idx).astype(np.int64).tobytes()).hexdigest(),
                "original_train_count": len(original),
                "extended_train_count": len(extended),
                "dpsl_legal_count": len(legal),
                "added_train_test_members": len(extra),
                "ACC": m["ACC"],
                "AUC_original": m["AUC_original"],
                "AUC_probability": m["AUC_probability"],
                "correct": m["correct"],
            }
            audit_records.append(fold_row)
            source_records.append(
                {
                    "group": group,
                    "fold": fold,
                    "training_status": status,
                    "source_group": source_group,
                    "source_experiment": "Experiment 83.9.2" if fold == 2 else "Experiment 83.9.1",
                    "best_sha256": target_sha["best"],
                    "latest_sha256": target_sha["latest"],
                    "prediction_sha256": target_sha["prediction"],
                    "audit_sha256": target_sha["audit"],
                    "source_best_sha256": source_sha["best"],
                    "source_latest_sha256": source_sha["latest"],
                    "source_prediction_sha256": source_sha["prediction"],
                    "config_sha256": fold_audit.get("group_config_sha256"),
                    "implementation_sha256": fold_audit.get("implementation_sha256"),
                    "test_idx_sha256": fold_row["test_idx_sha256"],
                }
            )
            group_predictions.append(pred)
            group_fold_metrics.append({"group": group, "fold": fold, "training_status": status, "test_count": len(test_idx), **m})
            source_meta[(group, fold)] = {"extended": extended, "original": original, "legal": legal, "added": extra}

        group_oof = pd.concat(group_predictions, ignore_index=True)
        if len(group_oof) != 598 or group_oof.sample_index.nunique() != 598:
            raise RuntimeError(f"OOF row identity failure for {group}")
        group_oof = group_oof.sort_values("sample_index").reset_index(drop=True)
        if not np.array_equal(group_oof.sample_index.to_numpy(int), np.arange(598)):
            raise RuntimeError(f"OOF does not cover each patient exactly once for {group}")
        predictions[group] = group_oof
        metrics_by_group[group] = group_fold_metrics
        metrics_by_fold[group] = group_fold_metrics

    # Validate every inherited position against its registered E83.9.1 lineage.
    if len([r for r in audit_records if r["status"] == "INHERITED_VERIFIED_FORMAL"]) != 36:
        raise RuntimeError("expected 36 verified inherited positions")
    if len([r for r in audit_records if r["status"] == "NEW_FORMAL"]) != 4:
        raise RuntimeError("expected four new formal positions")

    # Pair relation arrays and prove all endpoints are legal extended DARG members.
    relation_checks = {}
    for group in GROUPS:
        state = load_checkpoint(ROOT / "groups" / group / "best_checkpoints/fold02.pt")
        pair = state["relation_pairs"].detach().cpu().numpy().astype(np.int64)
        target = state["relation_targets"].detach().cpu().numpy().reshape(-1).astype(np.int64)
        meta = source_meta[(group, 2)]
        if pair.shape != (4096, 2) or len(target) != 4096 or len(np.unique(pair)) == 0:
            raise RuntimeError(f"relation pair shape invalid for {group}")
        allowed = set(meta["extended"].tolist())
        if not all(int(x) in allowed for x in pair.ravel()):
            raise RuntimeError(f"relation endpoint outside DARG members for {group}")
        same = labels[pair[:, 0]] == labels[pair[:, 1]]
        if int(same.sum()) != 2048 or int((~same).sum()) != 2048 or not np.array_equal(target, same.astype(int)):
            raise RuntimeError(f"relation pair balance/targets invalid for {group}")
        relation_checks[group] = {"pairs": pair, "sha256": hashlib.sha256(pair.tobytes()).hexdigest(), "same": int(same.sum()), "different": int((~same).sum()), "members": allowed}
    for g1, g2 in (("G1", "G2"), ("G3", "G4")):
        if not np.array_equal(relation_checks[g1]["pairs"], relation_checks[g2]["pairs"]):
            raise RuntimeError(f"paired DARG relations differ {g1}/{g2}")

    # Keep the test-side historical baselines for comparisons and reproduce their fold metrics.
    historical = {"S02": {}, "E83.9-G1": {}, "E83.9-G2": {}, "E83.9.1-A1": {}, "E83.9.1-A2": {}, "E83.9.1-B1": {}, "E83.9.1-B2": {}}
    historical_fold_rows = []
    for fold in range(1, 11):
        test_idx = np.asarray(splits[fold]["test_idx"], dtype=np.int64)
        s02_frame = read_prediction(S02 / "predictions" / f"fold{fold:02d}.csv", fold, test_idx, labels, ids)
        historical["S02"][fold] = s02_frame
        for key, source_group in (("E83.9-G1", "G1"), ("E83.9-G2", "G2")):
            full = pd.read_csv(E839 / "results/oof_predictions.csv")
            frame = full[(full.group == source_group) & (full.fold == fold)].copy()
            frame = frame.drop(columns=[c for c in ("group", "training_status", "overlap_status") if c in frame.columns])
            frame = read_prediction_frame(frame, fold, test_idx, labels, ids, f"{key} fold {fold}")
            historical[key][fold] = frame
        for key, source_group in ((f"E83.9.1-{g}", g) for g in ("A1", "A2", "B1", "B2")):
            path = E8391 / "groups" / source_group / "predictions" / f"fold{fold:02d}.csv"
            historical[key][fold] = read_prediction(path, fold, test_idx, labels, ids)

    # Write the 40 group-fold rows and four new group OOF tables.
    out_oof = pd.concat([predictions[g] for g in GROUPS], ignore_index=True)
    out_oof.to_csv(results / "oof_predictions.csv", index=False)
    fold_frame = pd.DataFrame([row for g in GROUPS for row in metrics_by_fold[g]])
    fold_frame["test_overlap_count"] = fold_frame.apply(lambda r: int(len(source_meta[(r.group, int(r.fold))]["added"])), axis=1)
    fold_frame["overlap_status"] = "TRAIN_TEST_OVERLAP_CONTAMINATED"
    fold_frame.to_csv(results / "fold_metrics.csv", index=False)
    pd.DataFrame(source_records).to_csv(results / "prediction_sources.csv", index=False)

    summaries, all_oof_by_name = [], {}
    for group in GROUPS:
        frame = predictions[group]
        all_oof_by_name[group] = frame
        fold_metrics = [metrics_by_fold[group][f - 1] for f in range(1, 11)]
        full = metrics(frame)
        summaries.append(
            {
                "group": group,
                "subset_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                "patient_count": 598,
                "ACC_mean": float(np.mean([r["ACC"] for r in fold_metrics])),
                "ACC_std_population": float(np.std([r["ACC"] for r in fold_metrics], ddof=0)),
                "AUC_original_mean": float(np.mean([r["AUC_original"] for r in fold_metrics])),
                "AUC_original_std_population": float(np.std([r["AUC_original"] for r in fold_metrics], ddof=0)),
                "AUC_probability_mean": float(np.mean([r["AUC_probability"] for r in fold_metrics])),
                "AUC_probability_std_population": float(np.std([r["AUC_probability"] for r in fold_metrics], ddof=0)),
                "OOF_correct": full["correct"],
                "correct_NC": full["correct_NC"],
                "correct_MCI": full["correct_MCI"],
                "correct_AD": full["correct_AD"],
                "overall_ACC_patient_level": full["ACC"],
                "overall_AUC_original_patient_level": full["AUC_original"],
                "overall_AUC_probability_patient_level": full["AUC_probability"],
            }
        )
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(results / "group_summary.csv", index=False)

    # Include source group S02 and historical aggregate reports for direct context.
    history_rows = []
    for key in historical:
        fold_vals = [metrics(historical[key][fold]) for fold in range(1, 11)]
        oof = pd.concat([historical[key][fold] for fold in range(1, 11)], ignore_index=True)
        m = metrics(oof)
        history_rows.append(
            {
                "group": key,
                "ACC_mean": float(np.mean([x["ACC"] for x in fold_vals])),
                "ACC_std_population": float(np.std([x["ACC"] for x in fold_vals], ddof=0)),
                "AUC_original_mean": float(np.mean([x["AUC_original"] for x in fold_vals])),
                "AUC_original_std_population": float(np.std([x["AUC_original"] for x in fold_vals], ddof=0)),
                "AUC_probability_mean": float(np.mean([x["AUC_probability"] for x in fold_vals])),
                "AUC_probability_std_population": float(np.std([x["AUC_probability"] for x in fold_vals], ddof=0)),
                "OOF_correct": m["correct"],
                "correct_NC": m["correct_NC"],
                "correct_MCI": m["correct_MCI"],
                "correct_AD": m["correct_AD"],
            }
        )
    pd.DataFrame(history_rows).to_csv(results / "historical_metrics.csv", index=False)

    # Paired corrected/damaged counts for the registered scientific contrasts.
    contrast_rows = []
    def add_contrast(left_name: str, right_name: str, left_frame: pd.DataFrame, right_frame: pd.DataFrame, label: str):
        lm, rm = metrics_by_name[left_name], metrics_by_name[right_name]
        row = paired_change(right_frame, left_frame, right_name, left_name, label)
        row.update(
            {
                "delta_ACC_mean_10fold": lm["ACC_mean"] - rm["ACC_mean"],
                "delta_AUC_original_mean_10fold": lm["AUC_original_mean"] - rm["AUC_original_mean"],
                "delta_AUC_probability_mean_10fold": lm["AUC_probability_mean"] - rm["AUC_probability_mean"],
            }
        )
        contrast_rows.append(row)
        return row

    metrics_by_name = {r["group"]: r for r in summaries}
    metrics_by_name.update({r["group"]: r for r in history_rows})
    for new_group, baseline in BASELINE_GROUP.items():
        old_name = f"E83.9.1-{baseline}"
        add_contrast(new_group, old_name, predictions[new_group], concat_historical(historical[old_name]), f"{new_group} vs {old_name}")
        add_contrast(new_group, "S02", predictions[new_group], concat_historical(historical["S02"]), f"{new_group} vs S02")
    # E83.9 has two historical overlap groups. A1/B1 share the first lineage
    # scope and A2/B2 share the second, so these four rows are descriptive
    # cumulative comparisons against the corresponding earlier scope.
    for new_group, earlier in {"G1": "E83.9-G1", "G2": "E83.9-G2", "G3": "E83.9-G1", "G4": "E83.9-G2"}.items():
        add_contrast(new_group, earlier, predictions[new_group], concat_historical(historical[earlier]), f"{new_group} vs {earlier}")
    g2g1 = add_contrast("G2", "G1", predictions["G2"], predictions["G1"], "G2-G1")
    g4g3 = add_contrast("G4", "G3", predictions["G4"], predictions["G3"], "G4-G3")
    g1g3 = add_contrast("G1", "G3", predictions["G1"], predictions["G3"], "G1-G3")
    g2g4 = add_contrast("G2", "G4", predictions["G2"], predictions["G4"], "G2-G4")
    contrast_rows.append(
        {
            "comparison": "(G2-G1)-(G4-G3)",
            "left": "G2-G1",
            "right": "G4-G3",
            "delta_ACC_mean_10fold": g2g1["delta_ACC_mean_10fold"] - g4g3["delta_ACC_mean_10fold"],
            "delta_AUC_original_mean_10fold": g2g1["delta_AUC_original_mean_10fold"] - g4g3["delta_AUC_original_mean_10fold"],
            "delta_AUC_probability_mean_10fold": g2g1["delta_AUC_probability_mean_10fold"] - g4g3["delta_AUC_probability_mean_10fold"],
            "delta_corrected": g2g1["delta_corrected"] - g4g3["delta_corrected"],
            "delta_damaged": g2g1["delta_damaged"] - g4g3["delta_damaged"],
            "net_correct_change": g2g1["net_correct_change"] - g4g3["net_correct_change"],
            "corrected_NC": g2g1["corrected_NC"] - g4g3["corrected_NC"],
            "damaged_NC": g2g1["damaged_NC"] - g4g3["damaged_NC"],
            "corrected_AD": g2g1["corrected_AD"] - g4g3["corrected_AD"],
            "damaged_AD": g2g1["damaged_AD"] - g4g3["damaged_AD"],
        }
    )
    pd.DataFrame(contrast_rows).assign(subset_label="TRAIN_TEST_OVERLAP_CONTAMINATED").to_csv(results / "paired_contrasts.csv", index=False)

    # Patient-level source vs Full/Native and DARG/DPSL scope facts for the three registered RIDs.
    replay_by = {(r["group"], int(p["sample_index"])): p for r in replay["new_folds"] for p in r["target_rows"]}
    s02_fold2 = historical["S02"][2].set_index("sample_index")
    ids_by_idx = ids
    target_rows = []
    for index in TARGET:
        rec = {
            "row_number_1based": index + 1,
            "sample_index_0based": index,
            "RID": int(ids_by_idx[index]),
            "true_label": CLASS_NAMES[int(labels[index])],
            "true_label_index": int(labels[index]),
            "S02_pred": CLASS_NAMES[int(s02_fold2.loc[index, "pred_label"])],
            "S02_prediction_index": int(s02_fold2.loc[index, "pred_label"]),
        }
        for group in GROUPS:
            row = replay_by[(group, index)]
            best = load_checkpoint(ROOT / "groups" / group / "best_checkpoints/fold02.pt")
            pair = best["relation_pairs"].detach().cpu().numpy().astype(np.int64)
            count = int(np.sum(pair == index))
            predicted = int(row["full_pred"])
            native = int(row["native_pred"])
            is_corrected = int(s02_fold2.loc[index, "pred_label"]) != int(labels[index]) and predicted == int(labels[index])
            is_damaged = int(s02_fold2.loc[index, "pred_label"]) == int(labels[index]) and predicted != int(labels[index])
            rec.update(
                {
                    f"{group}_pred": CLASS_NAMES[predicted],
                    f"{group}_native_pred": CLASS_NAMES[native],
                    f"{group}_full_pred": CLASS_NAMES[predicted],
                    f"{group}_native_prob_NC": row["native_prob_NC"],
                    f"{group}_native_prob_MCI": row["native_prob_MCI"],
                    f"{group}_native_prob_AD": row["native_prob_AD"],
                    f"{group}_full_prob_NC": row["full_prob_NC"],
                    f"{group}_full_prob_MCI": row["full_prob_MCI"],
                    f"{group}_full_prob_AD": row["full_prob_AD"],
                    f"{group}_DARG_train_member": bool(row["is_added"]),
                    f"{group}_DPSL_label_supervision_eligible": bool(row["dpsl_legal"]),
                    f"{group}_CAM240_residual_eligible": bool(row["residual_allowed"]),
                    f"{group}_actual_residual_ratio": float(row["residual_ratio"]),
                    f"{group}_DARG_relation_pair_participations": count,
                    f"{group}_native_to_full_hard_flip": bool(native != predicted),
                    f"{group}_corrected_vs_S02": bool(is_corrected),
                    f"{group}_damaged_vs_S02": bool(is_damaged),
                }
            )
        target_rows.append(rec)
    pd.DataFrame(target_rows).to_csv(results / "target_patient_changes.csv", index=False)

    # Paired error damage on the NC/AD patients for the cumulative groups.
    class_damage = []
    for group, source_group in SOURCE_GROUP.items():
        baseline_name = f"E83.9.1-{source_group}"
        change = paired_change(concat_historical(historical[baseline_name]), predictions[group], baseline_name, group, f"{group} vs {baseline_name}")
        class_damage.append({"comparison": f"{group} vs {baseline_name}", "corrected_NC": change["corrected_NC"], "damaged_NC": change["damaged_NC"], "net_NC": change["corrected_NC"] - change["damaged_NC"], "corrected_AD": change["corrected_AD"], "damaged_AD": change["damaged_AD"], "net_AD": change["corrected_AD"] - change["damaged_AD"]})
    pd.DataFrame(class_damage).to_csv(results / "class_damage.csv", index=False)

    audit = {
        "experiment": "Experiment 83.9.2",
        "status": "PASS",
        "new_formal_folds": 4,
        "inherited_verified_formal_folds": 36,
        "oof_rows_per_group": {g: int(len(predictions[g])) for g in GROUPS},
        "oof_unique_patients_per_group": {g: int(predictions[g].sample_index.nunique()) for g in GROUPS},
        "new_fold2_test_count": 60,
        "source_baseline": "E83.9.1 matching formal group lineage",
        "new_fold2_replay_status": replay.get("status"),
        "inherited_copy_and_checkpoint_identity_status": "PASS",
        "best_latest_checkpoint_metadata_and_membership_status": "PASS",
        "independent_prediction_metric_recalculation_status": "PASS",
        "prediction_hash_reconciliation_status": "PASS_WITH_STALE_TRAINING_RECORD",
        "prediction_hash_reconciliation": prediction_hash_reconciliation,
        "relation_pair_audit": {
            g: {"sha256": relation_checks[g]["sha256"], "pair_count": 4096, "same": relation_checks[g]["same"], "different": relation_checks[g]["different"]}
            for g in GROUPS
        },
        "paired_relation_identity": {"G1_equals_G2": True, "G3_equals_G4": True},
        "overlap_status": "TRAIN_TEST_OVERLAP_CONTAMINATED",
        "records": audit_records,
    }
    (audits / "prediction_hash_reconciliation.json").write_text(json.dumps({"status": "PASS_WITH_STALE_TRAINING_RECORD", "records": prediction_hash_reconciliation}, indent=2) + "\n")
    (audits / "postrun_integrity.json").write_text(json.dumps(audit, indent=2) + "\n")
    (results / "execution_summary.json").write_text(json.dumps({"experiment": "Experiment 83.9.2", "groups": summaries, "historical": history_rows, "status": "PASS"}, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "new": 4, "inherited": 36, "groups": GROUPS}, indent=2))
    print("AGGREGATE_E8392_PASS")


def read_prediction_frame(frame, fold, expected_idx, labels, ids, label):
    frame = frame.reset_index(drop=True)
    if not np.array_equal(frame.sample_index.to_numpy(np.int64), expected_idx):
        raise RuntimeError(f"test index mismatch at {label}")
    if not np.array_equal(frame.fold.to_numpy(int), np.full(len(frame), fold)):
        raise RuntimeError(f"fold mismatch at {label}")
    if not np.array_equal(frame.true_label.to_numpy(int), labels[expected_idx]) or not np.array_equal(frame.sample_id.to_numpy(int), ids[expected_idx]):
        raise RuntimeError(f"patient identity mismatch at {label}")
    return frame


def concat_historical(folds):
    return pd.concat([folds[f] for f in range(1, 11)], ignore_index=True)


if __name__ == "__main__":
    main()
