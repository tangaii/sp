"""Build the complete E83.9 OOF tables from four new folds and true S02 inheritance."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
HIST = Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial")
HIST_GROUP = HIST / "groups" / "S02"
FORMAL_FOLDS = {7, 10}
INHERITED_FOLDS = {1, 2, 3, 4, 5, 6, 8, 9}
OVERLAP_ROWS = np.asarray([254, 341, 444, 448, 541, 542, 309, 365, 558, 573], dtype=np.int64)
GROUPS = ("R0", "G1", "G2")


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hard_auc(y_true: np.ndarray, pred: np.ndarray) -> float:
    one_true = np.eye(3, dtype=np.float64)[np.asarray(y_true, dtype=np.int64)]
    one_pred = np.eye(3, dtype=np.float64)[np.asarray(pred, dtype=np.int64)]
    return float(roc_auc_score(one_true, one_pred, average="macro", multi_class="ovr"))


def probability_auc(y_true: np.ndarray, probability: np.ndarray) -> float:
    one_true = np.eye(3, dtype=np.float64)[np.asarray(y_true, dtype=np.int64)]
    return float(roc_auc_score(one_true, np.asarray(probability, dtype=np.float64),
                               average="macro", multi_class="ovr"))


def metrics(frame: pd.DataFrame, mask=None) -> dict:
    if mask is None:
        selected = frame
    else:
        selected = frame.loc[np.asarray(mask, dtype=bool)]
    y = selected["true_label"].to_numpy(np.int64)
    pred = selected["pred_label"].to_numpy(np.int64)
    prob = selected[["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
    return {
        "n": int(len(selected)),
        "ACC": float(np.mean(y == pred)),
        "AUC_original": hard_auc(y, pred),
        "AUC_probability": probability_auc(y, prob),
        "OOF_correct": int(np.sum(y == pred)),
        "correct_NC": int(np.sum((y == 0) & (pred == 0))),
        "correct_MCI": int(np.sum((y == 1) & (pred == 1))),
        "correct_AD": int(np.sum((y == 2) & (pred == 2))),
    }


def read_prediction(path: Path, fold: int, split_test: np.ndarray) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"fold", "sample_index", "sample_id", "true_label", "pred_label",
                "prob_NC", "prob_MCI", "prob_AD", "native_pred_label",
                "native_prob_NC", "native_prob_MCI", "native_prob_AD"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"Prediction schema is incomplete: {path}")
    rows = frame["sample_index"].to_numpy(np.int64)
    if len(rows) != len(np.unique(rows)) or not np.array_equal(rows, split_test):
        raise RuntimeError(f"Prediction rows differ from the registered test order: {path}")
    if not np.all(frame["fold"].to_numpy(np.int64) == int(fold)):
        raise RuntimeError(f"Prediction fold identity differs: {path}")
    return frame.reset_index(drop=True)


def load_inputs():
    data = pd.read_csv(ROOT / "inputs/processed_standard_data.csv")
    ids = pd.read_csv(ROOT / "inputs/sample_ids.csv")
    y = data["LABEL"].to_numpy(np.int64) - 1
    splits = json.loads((ROOT / "inputs/split_indices.json").read_text())["splits"]
    split_map = {int(item["fold"]): item for item in splits}
    return y, ids, split_map


def build_prediction_tables(y: np.ndarray, ids: pd.DataFrame, split_map: dict):
    tables = {group: {} for group in GROUPS}
    source_records = []
    for group in GROUPS:
        for fold in range(1, 11):
            split_test = np.asarray(split_map[fold]["test_idx"], dtype=np.int64)
            source_group = "formal_new" if group in {"G1", "G2"} and fold in FORMAL_FOLDS else "S02_reference"
            source_path = (ROOT / "groups" / group / "predictions" / f"fold{fold:02d}.csv"
                           if source_group == "formal_new" else
                           HIST_GROUP / "predictions" / f"fold{fold:02d}.csv")
            frame = read_prediction(source_path, fold, split_test)
            if not np.array_equal(frame["true_label"].to_numpy(np.int64), y[split_test]):
                raise RuntimeError(f"Prediction labels differ from the locked data: {source_path}")
            frame.insert(0, "group", group)
            frame.insert(1, "training_status", "NEW_FORMAL" if source_group == "formal_new"
                         else ("REFERENCE_S02" if group == "R0" else "INHERITED_S02"))
            frame["overlap_status"] = np.where(
                frame["sample_index"].isin(OVERLAP_ROWS),
                "TRAIN_TEST_OVERLAP_CONTAMINATED", "NON_OVERLAP_SUBSET_DESCRIPTIVE")
            tables[group][fold] = frame
            source_records.append({
                "group": group, "fold": int(fold), "status": frame.iloc[0]["training_status"],
                "path": str(source_path), "sha256": sha_file(source_path),
                "row_count": int(len(frame)), "test_indices_sha256": hashlib.sha256(
                    split_test.astype(np.int64).tobytes()).hexdigest(),
            })
    return tables, source_records


def make_fold_rows(tables: dict, y: np.ndarray, split_map: dict):
    rows = []
    overlap_mask = np.isin(np.arange(len(y)), OVERLAP_ROWS)
    for group in GROUPS:
        for fold in range(1, 11):
            frame = tables[group][fold]
            full = metrics(frame)
            nonoverlap = metrics(frame, ~frame["sample_index"].isin(OVERLAP_ROWS))
            row = {
                "group": group, "fold": int(fold),
                "training_status": str(frame.iloc[0]["training_status"]),
                "test_count": int(len(frame)), "test_overlap_count": int(
                    frame["sample_index"].isin(OVERLAP_ROWS).sum()),
                "ACC": full["ACC"], "AUC_original": full["AUC_original"],
                "AUC_probability": full["AUC_probability"],
                "OOF_correct": full["OOF_correct"],
                "correct_NC": full["correct_NC"], "correct_MCI": full["correct_MCI"],
                "correct_AD": full["correct_AD"],
                "non_overlap_n": nonoverlap["n"],
                "non_overlap_ACC": nonoverlap["ACC"],
                "non_overlap_AUC_original": nonoverlap["AUC_original"],
                "non_overlap_AUC_probability": nonoverlap["AUC_probability"],
                "non_overlap_correct": nonoverlap["OOF_correct"],
            }
            rows.append(row)
    return rows


def group_summary(tables: dict):
    rows = []
    overlap_mask = np.isin(np.arange(598), OVERLAP_ROWS)
    for group in GROUPS:
        all_frame = pd.concat([tables[group][fold] for fold in range(1, 11)], ignore_index=True)
        if len(all_frame) != 598 or len(np.unique(all_frame["sample_index"])) != 598:
            raise RuntimeError(f"OOF assembly is not one-to-one for {group}")
        for subset_label, subset in (
            ("TRAIN_TEST_OVERLAP_CONTAMINATED", all_frame),
            ("NON_OVERLAP_SUBSET_DESCRIPTIVE", all_frame.loc[~all_frame["sample_index"].isin(OVERLAP_ROWS)]),
        ):
            fold_values = []
            for fold in range(1, 11):
                fold_frame = tables[group][fold]
                if subset_label == "NON_OVERLAP_SUBSET_DESCRIPTIVE":
                    fold_frame = fold_frame.loc[~fold_frame["sample_index"].isin(OVERLAP_ROWS)]
                fold_values.append(metrics(fold_frame))
            overall = metrics(subset)
            rows.append({
                "group": group, "subset_label": subset_label,
                "patient_count": overall["n"],
                "ACC_mean": float(np.mean([v["ACC"] for v in fold_values])),
                "ACC_std_population": float(np.std([v["ACC"] for v in fold_values], ddof=0)),
                "AUC_original_mean": float(np.mean([v["AUC_original"] for v in fold_values])),
                "AUC_original_std_population": float(np.std([v["AUC_original"] for v in fold_values], ddof=0)),
                "AUC_probability_mean": float(np.mean([v["AUC_probability"] for v in fold_values])),
                "AUC_probability_std_population": float(np.std([v["AUC_probability"] for v in fold_values], ddof=0)),
                "OOF_correct": overall["OOF_correct"],
                "correct_NC": overall["correct_NC"], "correct_MCI": overall["correct_MCI"],
                "correct_AD": overall["correct_AD"],
                "overall_ACC_patient_level": overall["ACC"],
                "overall_AUC_original_patient_level": overall["AUC_original"],
                "overall_AUC_probability_patient_level": overall["AUC_probability"],
            })
    return rows


def paired_contrasts(tables: dict):
    rows = []
    comparisons = (("G1", "R0", "G1-R0"), ("G2", "R0", "G2-R0"),
                   ("G2", "G1", "G2-G1"))
    for left, right, label in comparisons:
        for subset_label in ("TRAIN_TEST_OVERLAP_CONTAMINATED", "NON_OVERLAP_SUBSET_DESCRIPTIVE"):
            left_all = pd.concat([tables[left][fold] for fold in range(1, 11)], ignore_index=True)
            right_all = pd.concat([tables[right][fold] for fold in range(1, 11)], ignore_index=True)
            left_all = left_all.set_index("sample_index").sort_index()
            right_all = right_all.set_index("sample_index").sort_index()
            if subset_label == "NON_OVERLAP_SUBSET_DESCRIPTIVE":
                keep = ~left_all.index.isin(OVERLAP_ROWS)
            else:
                keep = np.ones(len(left_all), dtype=bool)
            l = left_all.loc[keep].reset_index()
            r = right_all.loc[keep].reset_index()
            lm, rm = metrics(l), metrics(r)
            rows.append({
                "comparison": label, "subset_label": subset_label,
                "patient_count": lm["n"],
                "ACC_left": lm["ACC"], "ACC_right": rm["ACC"], "ACC_delta": lm["ACC"] - rm["ACC"],
                "AUC_original_left": lm["AUC_original"], "AUC_original_right": rm["AUC_original"],
                "AUC_original_delta": lm["AUC_original"] - rm["AUC_original"],
                "AUC_probability_left": lm["AUC_probability"], "AUC_probability_right": rm["AUC_probability"],
                "AUC_probability_delta": lm["AUC_probability"] - rm["AUC_probability"],
                "correct_left": lm["OOF_correct"], "correct_right": rm["OOF_correct"],
                "correct_delta": lm["OOF_correct"] - rm["OOF_correct"],
            })
            for fold in range(1, 11):
                l_fold = tables[left][fold].copy()
                r_fold = tables[right][fold].copy()
                if subset_label == "NON_OVERLAP_SUBSET_DESCRIPTIVE":
                    keep_fold = ~l_fold["sample_index"].isin(OVERLAP_ROWS)
                    l_fold, r_fold = l_fold.loc[keep_fold], r_fold.loc[keep_fold]
                lm, rm = metrics(l_fold), metrics(r_fold)
                rows.append({
                    "comparison": label, "subset_label": subset_label, "fold": int(fold),
                    "patient_count": lm["n"], "ACC_left": lm["ACC"], "ACC_right": rm["ACC"],
                    "ACC_delta": lm["ACC"] - rm["ACC"],
                    "AUC_original_left": lm["AUC_original"], "AUC_original_right": rm["AUC_original"],
                    "AUC_original_delta": lm["AUC_original"] - rm["AUC_original"],
                    "AUC_probability_left": lm["AUC_probability"], "AUC_probability_right": rm["AUC_probability"],
                    "AUC_probability_delta": lm["AUC_probability"] - rm["AUC_probability"],
                    "correct_left": lm["OOF_correct"], "correct_right": rm["OOF_correct"],
                    "correct_delta": lm["OOF_correct"] - rm["OOF_correct"],
                })
    return rows


def target_table(tables: dict, audits: dict, ids: pd.DataFrame, y: np.ndarray):
    replay_rows = {(r["group"], r["fold"], r["sample_index"]): r
                   for fold_report in audits["folds"] for r in fold_report["target_rows"]}
    records = []
    for fold, rows in ((7, [254, 341, 444, 448, 541, 542]),
                       (10, [309, 365, 558, 573])):
        for sample_index in rows:
            row = int(sample_index)
            r0 = tables["R0"][fold].set_index("sample_index").loc[row]
            g1 = tables["G1"][fold].set_index("sample_index").loc[row]
            g2 = tables["G2"][fold].set_index("sample_index").loc[row]
            a1 = replay_rows[("G1", fold, row)]
            a2 = replay_rows[("G2", fold, row)]
            audit1 = json.loads((ROOT / "groups/G1/audits" / f"fold{fold:02d}.json").read_text())
            audit2 = json.loads((ROOT / "groups/G2/audits" / f"fold{fold:02d}.json").read_text())
            pair1 = load_pair_info("G1", fold)
            pair2 = load_pair_info("G2", fold)
            records.append({
                "fold": int(fold), "data_row_1based": row + 1, "sample_index": row,
                "RID": int(ids.iloc[row]["RID"]), "true_label": int(y[row]),
                "S02_pred": int(r0["pred_label"]), "G1_pred": int(g1["pred_label"]),
                "G2_pred": int(g2["pred_label"]),
                "Native_pred_G1": int(a1["native_pred"]), "DPSL_Full_pred_G1": int(a1["full_pred"]),
                "Native_pred_G2": int(a2["native_pred"]), "DPSL_Full_pred_G2": int(a2["full_pred"]),
                "S02_prob_NC": float(r0["prob_NC"]), "S02_prob_MCI": float(r0["prob_MCI"]),
                "S02_prob_AD": float(r0["prob_AD"]),
                "G1_native_prob_NC": a1["native_prob_NC"], "G1_native_prob_MCI": a1["native_prob_MCI"],
                "G1_native_prob_AD": a1["native_prob_AD"], "G1_full_prob_NC": a1["full_prob_NC"],
                "G1_full_prob_MCI": a1["full_prob_MCI"], "G1_full_prob_AD": a1["full_prob_AD"],
                "G2_native_prob_NC": a2["native_prob_NC"], "G2_native_prob_MCI": a2["native_prob_MCI"],
                "G2_native_prob_AD": a2["native_prob_AD"], "G2_full_prob_NC": a2["full_prob_NC"],
                "G2_full_prob_MCI": a2["full_prob_MCI"], "G2_full_prob_AD": a2["full_prob_AD"],
                "G1_corrected_vs_Native": int(a1["native_pred"] != y[row] and a1["full_pred"] == y[row]),
                "G1_damaged_vs_Native": int(a1["native_pred"] == y[row] and a1["full_pred"] != y[row]),
                "G2_corrected_vs_Native": int(a2["native_pred"] != y[row] and a2["full_pred"] == y[row]),
                "G2_damaged_vs_Native": int(a2["native_pred"] == y[row] and a2["full_pred"] != y[row]),
                "G1_residual_ratio": a1["residual_ratio"], "G2_residual_ratio": a2["residual_ratio"],
                "G1_residual_l2": a1["residual_l2"], "G2_residual_l2": a2["residual_l2"],
                "G1_residual_allowed": a1["allowed"], "G2_residual_allowed": a2["allowed"],
                "G1_darg_pair_occurrences": pair1["target_occurrences"].get(str(row), 0),
                "G1_darg_same_occurrences": pair1["target_same_occurrences"].get(str(row), 0),
                "G1_darg_different_occurrences": pair1["target_different_occurrences"].get(str(row), 0),
                "G2_darg_pair_occurrences": pair2["target_occurrences"].get(str(row), 0),
                "G2_darg_same_occurrences": pair2["target_same_occurrences"].get(str(row), 0),
                "G2_darg_different_occurrences": pair2["target_different_occurrences"].get(str(row), 0),
                "G1_relation_pairs_sha256": audit1["relation_pairs_sha256"],
                "G2_relation_pairs_sha256": audit2["relation_pairs_sha256"],
                "G1_darg_same_pairs": audit1["same_pairs"], "G1_darg_different_pairs": audit1["different_pairs"],
                "G2_darg_same_pairs": audit2["same_pairs"], "G2_darg_different_pairs": audit2["different_pairs"],
                "G1_darg_direct_scale": audit1["darg_direct_scale"], "G2_darg_direct_scale": audit2["darg_direct_scale"],
                "G1_darg_grl_scale": audit1["darg_grl_scale"], "G2_darg_grl_scale": audit2["darg_grl_scale"],
                "G1_paper_aloss_coefficient": audit1["supervision_coefficient"],
                "G2_paper_aloss_coefficient": audit2["supervision_coefficient"],
            })
    return records


def audits_by_fold(replay: dict, group: str, fold: int):
    for item in replay["folds"]:
        if item["group"] == group and int(item["fold"]) == int(fold):
            return item
    raise KeyError((group, fold))


def load_pair_info(group: str, fold: int):
    state = __import__("torch").load(ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt",
                                  map_location="cpu", weights_only=False)
    pair = state["relation_pairs"].detach().cpu().numpy().astype(np.int64)
    same = state["relation_targets"].detach().cpu().numpy().astype(np.int64)
    occurrences = {}
    same_occurrences = {}
    different_occurrences = {}
    for row in np.unique(pair):
        mask = (pair == row).any(axis=1)
        occurrences[str(int(row))] = int(mask.sum())
        same_occurrences[str(int(row))] = int((mask & (same == 1)).sum())
        different_occurrences[str(int(row))] = int((mask & (same == 0)).sum())
    return {"target_occurrences": occurrences, "target_same_occurrences": same_occurrences,
            "target_different_occurrences": different_occurrences}


def non_overlap_changes(tables: dict):
    all_tables = {group: pd.concat([tables[group][fold] for fold in range(1, 11)], ignore_index=True)
                  .set_index("sample_index").sort_index() for group in GROUPS}
    rows = []
    keep = ~all_tables["R0"].index.isin(OVERLAP_ROWS)
    comparisons = (("R0", "G1", "R0_to_G1"), ("R0", "G2", "R0_to_G2"),
                   ("G1", "G2", "G1_to_G2"))
    for left, right, label in comparisons:
        left_pred = all_tables[left].loc[keep, "pred_label"].to_numpy(np.int64)
        right_pred = all_tables[right].loc[keep, "pred_label"].to_numpy(np.int64)
        y = all_tables["R0"].loc[keep, "true_label"].to_numpy(np.int64)
        corrected = (left_pred != y) & (right_pred == y)
        damaged = (left_pred == y) & (right_pred != y)
        row = {
            "comparison": label, "subset_label": "NON_OVERLAP_SUBSET_DESCRIPTIVE",
            "patient_count": int(len(y)), "left_correct": int((left_pred == y).sum()),
            "right_correct": int((right_pred == y).sum()), "corrected": int(corrected.sum()),
            "damaged": int(damaged.sum()), "net_correct_change": int((right_pred == y).sum() - (left_pred == y).sum()),
        }
        for cls, name in enumerate(("NC", "MCI", "AD")):
            row[f"{name}_left_correct"] = int(((y == cls) & (left_pred == y)).sum())
            row[f"{name}_right_correct"] = int(((y == cls) & (right_pred == y)).sum())
            row[f"{name}_corrected"] = int(((y == cls) & corrected).sum())
            row[f"{name}_damaged"] = int(((y == cls) & damaged).sum())
            for predicted, predicted_name in enumerate(("NC", "MCI", "AD")):
                row[f"{name}_true_left_pred_{predicted_name}"] = int(
                    ((y == cls) & (left_pred == predicted)).sum())
                row[f"{name}_true_right_pred_{predicted_name}"] = int(
                    ((y == cls) & (right_pred == predicted)).sum())
        rows.append(row)

    # Native/Full outputs exist only for the four newly trained folds. Inherited
    # S02 rows carry historical native predictions and must not be mixed into
    # this experiment's residual-effect analysis.
    for group in ("G1", "G2"):
        new_rows = pd.concat([tables[group][fold] for fold in (7, 10)], ignore_index=True)
        new_rows = new_rows.loc[~new_rows["sample_index"].isin(OVERLAP_ROWS)]
        native_pred = new_rows["native_pred_label"].to_numpy(np.int64)
        full_pred = new_rows["pred_label"].to_numpy(np.int64)
        y = new_rows["true_label"].to_numpy(np.int64)
        corrected = (native_pred != y) & (full_pred == y)
        damaged = (native_pred == y) & (full_pred != y)
        row = {
            "comparison": f"{group}_new_fold_Native_to_Full",
            "subset_label": "NON_OVERLAP_SUBSET_DESCRIPTIVE",
            "patient_count": int(len(y)), "left_correct": int((native_pred == y).sum()),
            "right_correct": int((full_pred == y).sum()), "corrected": int(corrected.sum()),
            "damaged": int(damaged.sum()),
            "net_correct_change": int((full_pred == y).sum() - (native_pred == y).sum()),
        }
        for cls, name in enumerate(("NC", "MCI", "AD")):
            row[f"{name}_left_correct"] = int(((y == cls) & (native_pred == y)).sum())
            row[f"{name}_right_correct"] = int(((y == cls) & (full_pred == y)).sum())
            row[f"{name}_corrected"] = int(((y == cls) & corrected).sum())
            row[f"{name}_damaged"] = int(((y == cls) & damaged).sum())
            for predicted, predicted_name in enumerate(("NC", "MCI", "AD")):
                row[f"{name}_true_left_pred_{predicted_name}"] = int(
                    ((y == cls) & (native_pred == predicted)).sum())
                row[f"{name}_true_right_pred_{predicted_name}"] = int(
                    ((y == cls) & (full_pred == predicted)).sum())
        rows.append(row)
    return rows


def main():
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    y, ids, split_map = load_inputs()
    tables, source_records = build_prediction_tables(y, ids, split_map)
    fold_rows = make_fold_rows(tables, y, split_map)
    summary_rows = group_summary(tables)
    replay = json.loads((ROOT / "audits/checkpoint_replay.json").read_text())
    target_rows = target_table(tables, replay, ids, y)
    paired_rows = paired_contrasts(tables)
    non_overlap_rows = non_overlap_changes(tables)
    pd.DataFrame(pd.concat([tables[group][fold] for group in GROUPS for fold in range(1, 11)],
                           ignore_index=True)).to_csv(out / "oof_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "group_summary.csv", index=False)
    pd.DataFrame(target_rows).to_csv(out / "target_patient_changes.csv", index=False)
    pd.DataFrame(non_overlap_rows).to_csv(out / "non_overlap_changes.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "paired_contrasts.csv", index=False)
    (ROOT / "audits/inheritance_audit.json").write_text(json.dumps({
        "experiment": "Experiment 83.9", "status": "PASS",
        "historical_root": str(HIST), "historical_group": "S02",
        "records": source_records,
        "formal_new_folds": {"G1": [7, 10], "G2": [7, 10]},
        "inherited_folds": {"G1": sorted(INHERITED_FOLDS), "G2": sorted(INHERITED_FOLDS)},
    }, indent=2, allow_nan=False))
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("AGGREGATION_PASS")


if __name__ == "__main__":
    main()
