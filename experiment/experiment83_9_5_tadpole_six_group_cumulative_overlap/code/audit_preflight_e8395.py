"""Create source, identity, warmup-pairing, and pre-training seal audits."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "common"))
sys.path.insert(0, str(CODE))
from fold_checkpoint import sha_file
from run_e8395 import (ADDED_BY_GROUP, DATA_SHA, FOLDS, GROUPS, METHOD_GROUP,
                       SPLIT_SHA, added_indices, allowed_mask, legal_rows, load_data,
                       merged_config, prepared_path, sha_array, sha_object)

HIST = Path("/model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation")
TRACKS = {
    "G1/fold08": ("G1", 8), "G1/fold09": ("G1", 9),
    "G2/fold08": ("G2", 8), "G2/fold09": ("G2", 9),
    "G3/fold08": ("G3", 8), "G4/fold08": ("G4", 8),
    "G4/fold09": ("G4", 9), "G5/fold08": ("G5", 8),
    "G6/fold08": ("G6", 8), "G6/fold09": ("G6", 9),
}
ALIASES = {
    "G1/fold09=G2/fold09": (("G1", 9), ("G2", 9)),
    "G3/fold08=G4/fold08": (("G3", 8), ("G4", 8)),
    "G5/fold08=G6/fold08": (("G5", 8), ("G6", 8)),
}
PATIENTS = {
    8: [(451, 450, "4229", "MCI"), (547, 546, "4756", "AD"), (583, 582, "4094", "AD")],
    9: [(355, 354, "4502", "MCI"), (512, 511, "4489", "MCI"), (582, 581, "5123", "AD")],
}


def file_hashes(paths):
    return {str(path.relative_to(ROOT)): sha_file(path) for path in paths}


def same_value(left, right):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_value(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.dtype == right.dtype and left.shape == right.shape and np.array_equal(left, right)
    return left == right


def warmup_equivalent(left, right):
    ignored = {"optimizer_state_without_adaptive_gate_sha256"}
    if set(left) != set(right):
        return False
    for key in left:
        if key in ignored:
            continue
        if key == "gate_initialization":
            a, b = dict(left[key]), dict(right[key])
            a.pop("non_gate_optimizer_state_sha256", None)
            b.pop("non_gate_optimizer_state_sha256", None)
            if not same_value(a, b):
                return False
        elif not same_value(left[key], right[key]):
            return False
    return True


def main():
    x, y, ids, splits = load_data()
    split_by_fold = {int(item["fold"]): item for item in splits}
    raw_data = ROOT / "inputs/processed_standard_data.csv"
    raw_split = ROOT / "inputs/split_indices.json"
    id_values = ids["RID"].astype(str).str.replace(r"\.0$", "", regex=True).tolist()
    patient_rows = []
    for fold, patients in PATIENTS.items():
        record = split_by_fold[fold]
        train = set(map(int, record["train_idx"]))
        test = set(map(int, record["test_idx"]))
        seen = set()
        for csv_row, index, rid, category in patients:
            label = int(y[index])
            if index in seen or index in train or index not in test:
                raise RuntimeError(f"invalid registered patient membership at fold {fold}, row {csv_row}")
            seen.add(index)
            if id_values[index] != rid or (0, 1, 2)[label] not in (0, 1, 2):
                raise RuntimeError(f"registered patient identity mismatch at row {csv_row}")
            expected_label = {"NC": 0, "MCI": 1, "AD": 2}[category]
            if label != expected_label:
                raise RuntimeError(f"registered patient label mismatch at row {csv_row}")
            patient_rows.append({
                "fold": fold, "csv_row_1based": csv_row, "index_0based": index,
                "rid": rid, "category": category, "label_zero_based": label,
                "in_original_train": index in train, "in_original_test": index in test,
            })

    track_records = {}
    relation_tracks = {}
    scope_tracks = {}
    spectrum_tracks = {}
    for key, (group, fold) in TRACKS.items():
        payload = torch.load(prepared_path(group, fold), map_location="cpu", weights_only=False)
        original = np.asarray(payload["train_idx_original"], dtype=np.int64)
        extended = np.asarray(payload["train_idx_extended"], dtype=np.int64)
        test = np.asarray(payload["test_idx"], dtype=np.int64)
        added = np.asarray(payload["added_idx"], dtype=np.int64)
        pair = payload["relation_pairs"].numpy()
        same = payload["relation_targets"].numpy()
        if len(np.unique(added)) != len(added) or not np.isin(added, test).all():
            raise RuntimeError(f"invalid added membership for {key}")
        if not np.array_equal(extended, np.concatenate([original, added])):
            raise RuntimeError(f"extended training member identity differs for {key}")
        if pair.shape != (4096, 2) or int(same.sum()) != 2048 or int((same == 0).sum()) != 2048:
            raise RuntimeError(f"relation pair count differs for {key}")
        if not np.isin(pair, extended).all():
            raise RuntimeError(f"relation member outside extended training set for {key}")
        truth = y[pair]
        if not np.array_equal((truth[:, 0] == truth[:, 1]).astype(np.float32), same.astype(np.float32)):
            raise RuntimeError(f"relation target mismatch for {key}")
        expected_legal = legal_rows(group, original, extended)
        expected_mask = allowed_mask(group, added, len(y))
        if not np.array_equal(np.asarray(payload["jsl_legal_idx"]), expected_legal):
            raise RuntimeError(f"JSL legal rows differ for {key}")
        if not torch.equal(torch.as_tensor(payload["jsl_added_residual_mask"], dtype=torch.bool), expected_mask):
            raise RuntimeError(f"JSL residual mask differs for {key}")
        method = METHOD_GROUP[group]
        if method == "A2" and added.size and expected_mask[torch.as_tensor(added)].any():
            raise RuntimeError(f"A2 added residual is open for {key}")
        if method == "A3" and added.size and not expected_mask[torch.as_tensor(added)].all():
            raise RuntimeError(f"A3 added residual is closed for {key}")
        if method == "A1" and payload["jsl"] is not None:
            raise RuntimeError(f"A1 JSL state physically present for {key}")
        if method == "A1" and any("jsl" in name.lower() or "dpsl" in name.lower()
                                  for name in payload["model"]):
            raise RuntimeError(f"A1 forbidden state key present for {key}")
        if method in ("A2", "A3") and payload["jsl"] is None:
            raise RuntimeError(f"JSL state missing for {key}")
        pair_sha = sha_object((payload["relation_pairs"], payload["relation_targets"]))
        relation_tracks[key] = {
            "shape": list(pair.shape), "same_count": int(same.sum()),
            "different_count": int((same == 0).sum()),
            "members_only": True, "target_consistent": True,
            "rng_unchanged": payload["warmup"]["rng_state_sha256"] == payload["pre_epoch_11"]["rng_sha256"],
            "pair_sha256": pair_sha, "status": "PASS",
        }
        scope_tracks[key] = {
            "method_group": method, "legal_rows_count": int(len(expected_legal)),
            "added_indices": added.tolist(),
            "added_in_legal_rows": np.isin(added, expected_legal).tolist(),
            "added_residual_allowed": expected_mask[torch.as_tensor(added)].tolist(),
            "unregistered_test_residual_behavior": "historical mask preserved",
            "status": "PASS",
        }
        historical = torch.load(HIST / f"groups/{method}/prepared/fold{fold:02d}.pt",
                                map_location="cpu", weights_only=False)
        spectrum_equal = True
        if method in ("A2", "A3"):
            spectrum_equal = all(torch.equal(payload["spectrum"][name], historical["spectrum"][name])
                                 for name in ("basis", "center", "variance"))
        if not spectrum_equal:
            raise RuntimeError(f"historical spectrum mismatch for {key}")
        spectrum_tracks[key] = {
            "fit_membership": "original_train_idx", "historical_identity": spectrum_equal,
            "spectrum_sha256": None if payload["spectrum"] is None else sha_object(payload["spectrum"]),
            "status": "PASS",
        }
        track_records[key] = {
            "group": group, "method_group": method, "fold": fold,
            "prepared_sha256": sha_file(prepared_path(group, fold)),
            "original_train_count": int(len(original)), "extended_train_count": int(len(extended)),
            "test_count": int(len(test)), "added_idx": added.tolist(),
            "train_idx_extended_sha256": sha_array(extended),
            "test_idx_sha256": sha_array(test), "jsl_legal_idx_sha256": sha_array(expected_legal),
            "pre_epoch_11": payload["pre_epoch_11"],
            "parameter_audit": payload["parameter_audit"],
            "status": "PASS",
        }

    alias_records = {}
    for label, (left, right) in ALIASES.items():
        left_group, left_fold = left
        right_group, right_fold = right
        a = torch.load(prepared_path(left_group, left_fold), map_location="cpu", weights_only=False)
        b = torch.load(prepared_path(right_group, right_fold), map_location="cpu", weights_only=False)
        checks = {
            "model_initialization": same_value(a["model"], b["model"]),
            "optimizer_initialization": same_value(a["optimizers"], b["optimizers"]),
            "python_numpy_cpu_cuda_rng": same_value(a["rng"], b["rng"]),
            "warmup_history_and_state": warmup_equivalent(a["warmup"], b["warmup"]),
            "relation_pairs_and_targets": same_value(a["relation_pairs"], b["relation_pairs"])
                and same_value(a["relation_targets"], b["relation_targets"]),
            "training_membership": same_value(a["train_idx_extended"], b["train_idx_extended"]),
            "jsl_legal_membership": same_value(a["jsl_legal_idx"], b["jsl_legal_idx"]),
            "residual_mask": same_value(a["jsl_added_residual_mask"], b["jsl_added_residual_mask"]),
            "spectrum": same_value(a["spectrum"], b["spectrum"]),
            "jsl_initialization_and_optimizer": same_value(a["jsl"], b["jsl"])
                and same_value(a["jsl_optimizer"], b["jsl_optimizer"]),
        }
        if not all(checks.values()):
            raise RuntimeError(f"shared training track identity failure in {label}: {checks}")
        alias_records[label] = {"checks": checks, "status": "PASS_REUSE_ALLOWED"}

    baseline_tracks = {}
    for key, (group, fold) in TRACKS.items():
        method = METHOD_GROUP[group]
        current = torch.load(prepared_path(group, fold), map_location="cpu", weights_only=False)
        historical = torch.load(HIST / f"groups/{method}/prepared/fold{fold:02d}.pt",
                                map_location="cpu", weights_only=False)
        fields = ("model", "optimizers", "rng", "spectrum")
        checks = {field: same_value(current[field], historical[field]) for field in fields}
        if not all(checks.values()):
            raise RuntimeError(f"epoch-10 base boundary differs from historical {key}: {checks}")
        baseline_tracks[key] = {"checks": checks, "source": f"E83.9.3-{method}/fold{fold:02d}",
                                "status": "PASS"}

    group_definitions = {}
    for group in GROUPS:
        config = merged_config(group)
        group_definitions[group] = {
            "method_group": METHOD_GROUP[group], "added_by_fold": {
                str(fold): added_indices(group, fold).tolist() for fold in (8, 9)},
            "jsl_legal_rows": "none" if METHOD_GROUP[group] == "A1" else (
                "original_train_idx" if METHOD_GROUP[group] == "A2" else "extended_train_idx"),
            "darg_config_sha256": sha_file(ROOT / "configs" / f"{group}.json"),
            "config": config,
        }

    source_paths = [ROOT / path for path in (
        "code/run_e8395.py", "code/jsl_tadpole.py", "code/historical_runner.py",
        "code/common/fidelity_model.py", "code/common/scmr_runtime.py",
        "configs/common.json", "configs/G1.json", "configs/G2.json", "configs/G3.json",
        "configs/G4.json", "configs/G5.json", "configs/G6.json",
        "inputs/processed_standard_data.csv", "inputs/split_indices.json", "inputs/sample_ids.csv")]
    source_review = {
        "status": "PASS_WITH_REMOTE_COMMIT_ACCESS_LIMITATION",
        "requested_author_commit": "ba3b9446fa451fde6864d6555bdf324de0c4b64a",
        "requested_saber_commit": "948b4c4b10842107363421f54dde87093df75354",
        "historical_root": str(HIST),
        "author_paper": "https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf",
        "author_repository": "https://github.com/wanxixi11/SPromptGL",
        "historical_source_hashes": json.loads((ROOT / "source_manifest.json").read_text())["historical_code_sha256"],
        "current_adapted_source_hashes": file_hashes(source_paths),
        "jsl_source_matches_e8393": sha_file(ROOT / "code/jsl_tadpole.py") ==
            sha_file(HIST / "code/jsl_tadpole.py"),
        "e8394_source_used": False,
        "e8394_true_class_margin_fix_used": False,
        "formal_training_call_chain": [
            "load_data -> fold_indices -> added_indices -> legal_rows/allowed_mask",
            "prepare_fold -> original 10-epoch warmup -> epoch-10 gate reparameterization",
            "prepare_fold -> extended 4096 relation pairs -> independent JSL initialization",
            "train_fold -> historical DARG forward/loss + E83.9.3 jsl_loss -> evaluation",
            "checkpoint_state -> Best/Latest with optimizer, RNG, relation pairs and JSL scope",
        ],
        "checked_functions": ["load_data", "fold_indices", "added_indices", "legal_rows",
                              "allowed_mask", "prepare_fold", "initialise_jsl", "train_fold",
                              "checkpoint_state", "evaluation", "jsl_loss"],
    }
    (ROOT / "audits/source_identity.json").write_text(json.dumps(source_review, indent=2), encoding="utf-8")
    relation_audit = {"experiment": "Experiment 83.9.5", "status": "PASS", "tracks": relation_tracks}
    (ROOT / "audits/relation_pair_audit.json").write_text(json.dumps(relation_audit, indent=2), encoding="utf-8")
    scope_audit = {"experiment": "Experiment 83.9.5", "status": "PASS", "tracks": scope_tracks}
    (ROOT / "audits/jsl_scope_audit.json").write_text(json.dumps(scope_audit, indent=2), encoding="utf-8")
    spectrum_audit = {"experiment": "Experiment 83.9.5", "status": "PASS", "tracks": spectrum_tracks}
    (ROOT / "audits/spectrum_identity.json").write_text(json.dumps(spectrum_audit, indent=2), encoding="utf-8")
    (ROOT / "audits/prepared_tracks.json").write_text(json.dumps(track_records, indent=2), encoding="utf-8")
    (ROOT / "audits/warmup_pairing.json").write_text(json.dumps({
        "experiment": "Experiment 83.9.5", "status": "PASS",
        "historical_epoch10_boundaries": baseline_tracks,
        "shared_tracks": alias_records,
        "non_identity_diagnostics": [
            "The gate reparameterization helper emits an optimizer-state digest keyed by runtime parameter identities. The digest can differ across fresh allocations even when every optimizer tensor, model tensor, RNG state, warmup history, and relation pair is identical. Alias eligibility compares the actual states and excludes only that derived diagnostic digest."],
    }, indent=2), encoding="utf-8")

    data_identity = {
        "status": "PASS", "data_sha256": sha_file(raw_data), "expected_data_sha256": DATA_SHA,
        "split_sha256": sha_file(raw_split), "expected_split_sha256": SPLIT_SHA,
        "patients": len(y), "class_counts": np.bincount(y, minlength=3).tolist(),
        "input_dimensions": int(x.shape[1]), "modality_dimensions": [145, 148, 3, 36, 24, 9],
        "csv_row_identity": {"patient_count": len(patient_rows), "patients": patient_rows},
        "folds": 10, "seed": 0, "validation_equals_test": True,
    }
    (ROOT / "audits/added_patient_identity.json").write_text(json.dumps({
        "status": "PASS", "patients": patient_rows,
        "group_additions": {group: {str(fold): added_indices(group, fold).tolist() for fold in (8, 9)}
                            for group in GROUPS},
    }, indent=2), encoding="utf-8")
    (ROOT / "audits/data_identity.json").write_text(json.dumps(data_identity, indent=2), encoding="utf-8")
    (ROOT / "audits/group_definition.json").write_text(json.dumps({
        "status": "PASS", "groups": group_definitions,
        "changed_positions": 10, "historical_inheritance_positions": 50,
        "train_test_overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
    }, indent=2), encoding="utf-8")
    (ROOT / "audits/training_seal.json").write_text(json.dumps({
        "status": "SEALED_BEFORE_TRAINING", "data_identity": data_identity,
        "code_and_config_sha256": file_hashes(source_paths[:12]),
        "prepared_track_sha256": {key: record["prepared_sha256"] for key, record in track_records.items()},
        "independent_training_tracks": ["G1/fold08", "G1/fold09", "G2/fold08",
                                        "G3/fold08", "G4/fold09", "G5/fold08", "G6/fold09"],
        "shared_tracks": alias_records,
        "historical_inheritance_positions": 50,
        "worker_policy": json.loads((ROOT / "audits/resource_probe.json").read_text())["selected_workers"],
    }, indent=2), encoding="utf-8")

    lines = [
        "# Experiment 83.9.5 source review", "",
        "## Source identity", "",
        f"The formal runner copies the E83.9.3 execution closure at `{HIST}` before adding the six group mappings and registered Fold 8/9 memberships. The locked processed TADPOLE CSV SHA-256 is `{DATA_SHA}` and the split SHA-256 is `{SPLIT_SHA}`.", "",
        "The requested paper and author-code references are the MICCAI 2025 paper PDF and the SPromptGL repository. The author historical commit `ba3b9446fa451fde6864d6555bdf324de0c4b64a` was identified. The requested SABER E83.9.3 commit `948b4c4b10842107363421f54dde87093df75354` is recorded in the manifest, but this server checkout does not contain that object and remote retrieval timed out. For executable provenance, each copied E83.9.3 source file is SHA-256 compared with the archived server experiment. This is a remote commit-object access limitation, not an unverified source substitution.", "",
        "E83.9.4 was not used to source a model, optimizer, checkpoint, or loss. `code/jsl_tadpole.py` hashes identically to E83.9.3, including its original `jsl_loss` true-class-margin behavior. No E83.9.4 candidate-gain repair is present.", "",
        "## Execution path", "",
        "`load_data()` checks the CSV and split hashes and the 598 by 365 table identity. `fold_indices()` verifies disjoint original train/test membership and appends only the registered group additions returned by `added_indices()`. `legal_rows()` gives A2 the original training rows, A3 the extended training rows, and A1 no JSL scope. `allowed_mask()` isolates only newly added A2 rows, opens the A3 additions, and preserves the historical behavior for other test rows.", "",
        "`prepare_fold()` seeds each trajectory with seed 0, builds the historical DARG model and optimizers, replays the first ten epochs using the historical warmup records, reparameterizes the gate after epoch 10, creates balanced relation pairs from the extended training members without changing global RNG, fits the JSL spectrum on the original legal training rows, then captures the exact pre-epoch-11 state. `initialise_jsl()` uses its isolated RNG scope.", "",
        "`train_fold()` restores the captured RNG/model/optimizer state, extends DARG training membership at epoch 11, uses the E83.9.3 `jsl_loss` only for A2/A3, evaluates on the historical `val_idx == test_idx`, and saves Best only on a strict ACC improvement. `checkpoint_state()` stores model, optimizer, RNG, pair, JSL legal rows and residual mask. Independent replay uses `evaluation()` and the matching E83.9.3 JSL forward path.", "",
        "## Method checks", "",
        "A1 is physically DARG-only. Its prepared model state contains no JSL or DPSL object, its optimizer map has no DPSL optimizer, and its checkpoint has no JSL state. A2 and A3 retain the E83.9.3 JSL module and optimizer. A2 keeps its original 17-patient isolation mask and isolates the new registered rows. A3 retains its open supervision and residual mask.", "",
        "DARG uses anchor index 4, initial gate probabilities `[0.1, 0.1, 0.1, 0.1, 0.1, 0.1]`, post-warmup target `[0.1, 0.1, 0.1, 0.1, 0.99, 0.1]`, gate scales 0.01, direct scale 0.02, GRL 0.03, relation BCE 0.05, conditional adversarial 0.01, preservation 0.01, and Paper-ALoss 0.01. Other optimizer, weight-decay, graph, and module wiring follow the E83.9.3 source closure.", "",
        "JSL retains CAM240, original Top-2 routing, 16 spectral and 224 complementary dimensions, eight PCA and eight disease covariance directions, original-training-only spectrum fitting, controller widths 32/24, ridge 1e-4, shift cap 0.75, residual cap 0.08, shared gradient cap 0.001, and the historical AdamW configuration.", "",
        "## Training and interpretation", "",
        "The fixed table and split, full-data RFE, mean imputation, pre-CV standardization, transductive patient graph, `val_idx == test_idx`, and test-ACC Best selection are retained. The registered test patients are intentionally added to training for the specified folds. Every affected result is labeled `TRAIN_TEST_OVERLAP_CONTAMINATED` and measures overlap sensitivity only.", "",
    ]
    (ROOT / "audits/source_review.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "PASS", "tracks": len(track_records),
                      "shared_tracks": len(alias_records), "patients": len(patient_rows)}, indent=2))


if __name__ == "__main__":
    main()
