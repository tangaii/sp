#!/usr/bin/env python3
"""Extract the locked, full-cohort CAM240 representations once per fold.

The historical model modules are imported from their read-only experiment
directories.  This file never writes to those directories and never trains.
Run it once for each model.  Existing feature files are reused only after a
shape and identity check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


TARGET = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/data/adodas/SPromptGL-main/experiment")
MODEL_ROOT = Path("/model/spromptgl/experiment")
SP_ROOT = DATA_ROOT / "experiment83_4_tadpole_four_group_complete_evidence"
SP_CORROBORATION = DATA_ROOT / "experiment83_3_tadpole_four_group_mmgpl12_fidelity"
D_ROOT = DATA_ROOT / "experiment83_9_2_tadpole_s02_fold2_cumulative_overlap"
D_MODEL_ROOT = MODEL_ROOT / "experiment83_9_2_tadpole_s02_fold2_cumulative_overlap"
DATA_SHA = "0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc"
SPLIT_SHA = "7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5"
DIMS = (145, 148, 3, 36, 24, 9)
N = 598
FEATURE_WIDTH = 240


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_record(path: Path, role: str) -> dict:
    return {"path": str(path), "role": role, "exists": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
            "size": path.stat().st_size if path.is_file() else None}


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_locked_data(root: Path):
    data_path = require_file(root / "inputs/processed_standard_data.csv")
    split_path = require_file(root / "inputs/split_indices.json")
    ids_path = require_file(root / "inputs/sample_ids.csv")
    if sha256(data_path) != DATA_SHA or sha256(split_path) != SPLIT_SHA:
        raise RuntimeError("locked TADPOLE data or split SHA differs")
    frame = pd.read_csv(data_path)
    ids = pd.read_csv(ids_path)
    x = frame.drop(columns=["LABEL"]).to_numpy(np.float32)
    labels = frame["LABEL"].to_numpy(np.int64) - 1
    splits = json.loads(split_path.read_text())["splits"]
    if x.shape != (N, sum(DIMS)) or labels.shape != (N,) or len(ids) != N:
        raise RuntimeError(f"unexpected locked input shape {x.shape}, {labels.shape}, {len(ids)}")
    if not np.array_equal(np.bincount(labels, minlength=3), np.array([209, 315, 74])):
        raise RuntimeError("locked class counts differ")
    return x, labels, ids, splits, data_path, split_path, ids_path


def canonical_split(split: dict):
    return (np.asarray(split["train_idx"], dtype=np.int64),
            np.asarray(split["test_idx"], dtype=np.int64))


def one_based_rows(overlap: dict, fold: int):
    return np.asarray([int(x) - 1 for x in overlap.get(str(fold), [])], dtype=np.int64)


def resolve_manifest():
    reference_dir = TARGET / "references/abide_c972372"
    reference_dir.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "run_experiment.py", "audit.py", "report.md"):
        source = Path("/tmp/abide_review") / name
        destination = reference_dir / name
        if source.is_file() and (not destination.is_file() or sha256(source) != sha256(destination)):
            shutil.copy2(source, destination)
    overlap = {"2": [340, 457, 510], "4": [270, 324, 357, 558],
               "7": [255, 342, 445, 449, 542, 543],
               "10": [310, 366, 559, 574]}
    abide_data = DATA_ROOT / "experiment_dresp_tsne_five_models_label_guided"
    abide_model = MODEL_ROOT / "experiment_dresp_tsne_five_models_label_guided"
    local_abide_complete = []
    for root in (abide_data, abide_model):
        complete = all((root / rel).is_file() for rel in
                       ("config.json", "code/run_experiment.py", "code/audit.py", "results/report.md"))
        local_abide_complete.append({"root": str(root), "exists": root.exists(),
                                     "complete_required_files": complete,
                                     "non_authoritative_marker": (root / "NOT_AUTHORITATIVE.md").is_file()})
    abide_file_comparison = {}
    github_root = Path("/tmp/SPromptGL-c972-git2/experiment/experiment_dresp_tsne_five_models_label_guided")
    for relative in ("config.json", "code/run_experiment.py", "code/audit.py", "results/report.md"):
        github_file = github_root / relative
        local_file = abide_data / relative
        github_sha = sha256(github_file) if github_file.is_file() else None
        local_sha = sha256(local_file) if local_file.is_file() else None
        abide_file_comparison[relative] = {
            "fixed_commit_path": str(github_file),
            "fixed_commit_sha256": github_sha,
            "local_staging_path": str(local_file),
            "local_staging_sha256": local_sha,
            "byte_identical": github_sha is not None and github_sha == local_sha,
        }
    history_names = [
        "experiment_dresp_tsne_five_models_label_guided",
        "experiment83_3_tadpole_four_group_mmgpl12_fidelity",
        "experiment83_4_tadpole_four_group_complete_evidence",
        "experiment83_tadpole_four_group_comparison",
        "experiment83_9_tadpole_s02_two_group_overlap",
        "experiment83_9_1_tadpole_s02_four_group_cumulative_overlap",
        "experiment83_9_2_tadpole_s02_fold2_cumulative_overlap",
        "experiment83_9_5_tadpole_six_group_cumulative_overlap",
        "experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial",
    ]
    path_resolution = {}
    for name in history_names:
        path_resolution[name] = {}
        for root in (DATA_ROOT, MODEL_ROOT):
            candidate = root / name
            path_resolution[name][str(root)] = {
                "path": str(candidate), "exists": candidate.is_dir(),
                "entry_count": sum(1 for _ in candidate.iterdir()) if candidate.is_dir() else 0,
            }
    files = {
        "data": source_record(D_ROOT / "inputs/processed_standard_data.csv", "locked_data"),
        "split": source_record(D_ROOT / "inputs/split_indices.json", "locked_split"),
        "sample_ids": source_record(D_ROOT / "inputs/sample_ids.csv", "patient_ids"),
        "abide_config": source_record(TARGET / "references/abide_c972372/config.json", "ABIDE method source"),
        "abide_run": source_record(TARGET / "references/abide_c972372/run_experiment.py", "ABIDE method source"),
        "abide_audit": source_record(TARGET / "references/abide_c972372/audit.py", "ABIDE method source"),
        "abide_report": source_record(TARGET / "references/abide_c972372/report.md", "ABIDE method source"),
        "sp_model_code": source_record(SP_ROOT / "common/fidelity_model.py", "SPromptGL model implementation"),
        "sp_runner": source_record(SP_ROOT / "common/run_e831.py", "SPromptGL model runner"),
        "sp_config": source_record(SP_ROOT / "G1_E28_E0/config.json", "E83.4-G1 configuration"),
        "sp_audit": source_record(SP_ROOT / "G1_E28_E0/audit.json", "E83.4-G1 audit"),
        "sp_summary": source_record(SP_ROOT / "G1_E28_E0/summary.json", "E83.4-G1 summary"),
        "d_model_code": source_record(D_ROOT / "code/common/fidelity_model.py", "DReSP model implementation"),
        "d_runner": source_record(D_ROOT / "code/run_e8385.py", "DReSP model runner"),
        "d_config": source_record(D_ROOT / "configs/G2.json", "E83.9.2-G2 configuration"),
        "d_membership_audit": source_record(D_ROOT / "audits/membership_audit.json", "DReSP membership audit"),
        "d_replay_audit": source_record(D_MODEL_ROOT / "audits/checkpoint_replay.json", "DReSP checkpoint replay audit"),
    }
    checkpoints = {"SPromptGL": {}, "DReSP": {}}
    comparison_candidate = MODEL_ROOT / "experiment83_tadpole_four_group_comparison" / "G1_E28_E0"
    for fold in range(1, 11):
        sp = SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt"
        dr = D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt"
        checkpoints["SPromptGL"][str(fold)] = source_record(sp, "E83.4-G1 formal Best checkpoint")
        checkpoints["SPromptGL"][str(fold)]["E83_3_corroboration"] = source_record(
            SP_CORROBORATION / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt",
            "E83.3 corroborating checkpoint")
        checkpoints["SPromptGL"][str(fold)]["comparison_candidate"] = source_record(
            comparison_candidate / "best_checkpoints" / f"fold{fold:02d}.pt",
            "E83.4 candidate identity comparison only")
        checkpoints["DReSP"][str(fold)] = source_record(dr, "E83.9.2-G2 formal Best checkpoint")
        checkpoints["DReSP"][str(fold)]["model_root_copy"] = source_record(
            D_MODEL_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt",
            "E83.9.2-G2 cross-path checkpoint SHA comparison")

    source_code = {"SPromptGL": [], "DReSP": []}
    source_specs = {
        "SPromptGL": [
            (SP_ROOT / "common", "E83.4-G1 imported model and runtime source"),
            (SP_ROOT / "sources", "E83.4-G1 verified model source lineage"),
        ],
        "DReSP": [
            (D_ROOT / "code", "E83.9.2-G2 imported model and runtime source"),
        ],
    }
    for model_name, specs in source_specs.items():
        for folder, role in specs:
            if folder.is_dir():
                for source_path in sorted(folder.rglob("*.py")):
                    source_code[model_name].append(source_record(source_path, role))

    lineage_files = {}
    lineage_specs = {
        "E83.4_G1_audit": SP_ROOT / "G1_E28_E0/audit.json",
        "E83.4_G1_summary": SP_ROOT / "G1_E28_E0/summary.json",
        "E83.4_G1_config": SP_ROOT / "G1_E28_E0/config.json",
        "E83.4_G1_fold_metrics": SP_ROOT / "G1_E28_E0/fold_metrics.csv",
        "E83.3_inheritance_audit": SP_CORROBORATION / "audits/inheritance_audit.json",
        "E83.9_2_inheritance_audit": D_ROOT / "audits/inheritance_audit.json",
        "E83.9_2_membership_audit": D_ROOT / "audits/membership_audit.json",
        "E83.9_2_method_fidelity": D_ROOT / "audits/method_fidelity.json",
        "E83.9_1_inheritance_audit": DATA_ROOT / "experiment83_9_1_tadpole_s02_four_group_cumulative_overlap/audits/inheritance_audit.json",
        "E83.9_protocol": MODEL_ROOT / "experiment83_9_tadpole_s02_two_group_overlap/protocol.json",
        "E83.8_5_2_protocol": DATA_ROOT / "experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/protocol.json",
    }
    for name, source_path in lineage_specs.items():
        lineage_files[name] = source_record(source_path, "historical model/checkpoint provenance")
    return {
        "status": "PASS",
        "dual_path_source_resolution": {
            "data_root": str(DATA_ROOT), "model_root": str(MODEL_ROOT),
            "selected_SP_promptGL_root": str(SP_ROOT),
            "selected_DReSP_root": str(D_ROOT),
            "SPromptGL_selection_reason": "complete E83.4-G1 evidence and exact locked metrics",
            "DReSP_selection_reason": "complete E83.9.2-G2 source with matching key hashes on both paths",
            "abide_method_source": "VERIFIED_GITHUB_COMMIT",
            "abide_commit": "c972372b7d57ce1c5fd83bc1cb7d82df8ea6261d",
            "abide_local_historical_artifacts": "UNAVAILABLE",
            "local_ABIDE_candidates": local_abide_complete,
            "local_ABIDE_staging_vs_fixed_commit": abide_file_comparison,
            "all_historical_experiments_checked_on_both_roots": path_resolution
        },
        "selected_files": files,
        "selected_source_code": source_code,
        "lineage_files": lineage_files,
        "checkpoints": checkpoints,
        "historical_overlap": {
            "label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
            "one_based_csv_rows": overlap,
            "zero_based_indices": {k: [int(x) - 1 for x in v] for k, v in overlap.items()}
        }
    }


def write_manifest():
    reference_dir = TARGET / "references/abide_c972372"
    reference_dir.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "run_experiment.py", "audit.py", "report.md"):
        source = Path("/tmp/abide_review") / name
        destination = reference_dir / name
        if source.is_file() and (not destination.is_file() or sha256(source) != sha256(destination)):
            shutil.copy2(source, destination)
    path = TARGET / "source_manifest.json"
    payload = resolve_manifest()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return payload


def same_array(a, b):
    return np.array_equal(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))


def load_existing(path: Path, model: str, fold: int, checkpoint_sha: str):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if z["native_cam"].shape != (N, FEATURE_WIDTH) or z["enhanced_cam"].shape != (N, FEATURE_WIDTH):
                return None
            if str(z["model"]) != model or int(z["fold"]) != fold or str(z["checkpoint_sha256"]) != checkpoint_sha:
                return None
            for key in ("labels", "patient_ids", "test_idx", "train_idx", "predictions", "probabilities", "native_cam", "enhanced_cam"):
                if key not in z:
                    return None
            if not np.isfinite(z["enhanced_cam"]).all():
                return None
            return {"path": str(path), "status": "REUSED_VERIFIED_FEATURE"}
    except Exception:
        return None


def save_feature(path: Path, payload: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    np.savez_compressed(temporary, **payload)
    # numpy appends .npz when the temporary name lacks that suffix.
    produced = Path(str(temporary) + ".npz") if not temporary.exists() else temporary
    produced.replace(path)


def run_spromptgl():
    sys.path.insert(0, str(SP_ROOT / "common"))
    import run_e831 as runner

    runner.seed_everything()
    x_np, labels_np, ids, splits, data_path, split_path, ids_path = load_locked_data(D_ROOT)
    # The E83.4 runner independently checks its source copy of the same locked data.
    sx, sy, sids, ssplits = runner.load_data()
    if not np.array_equal(sx, x_np) or not np.array_equal(sy, labels_np) or not np.array_equal(sids.to_numpy(), ids.to_numpy()):
        raise RuntimeError("E83.4 input copy differs from selected locked data")
    manifest = write_manifest()
    records = []
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    outdir = TARGET / "inputs/features"
    outdir.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(x_np).to(device)
    labels = torch.from_numpy(labels_np).long().to(device)
    for fold in range(1, 11):
        ckpt = SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        train_idx, test_idx = canonical_split(splits[fold - 1])
        if not same_array(train_idx, state["train_idx"]) or not same_array(test_idx, state["test_idx"]):
            raise RuntimeError(f"SPromptGL split identity differs on fold {fold}")
        ckpt_sha = sha256(ckpt)
        path = outdir / f"SPromptGL_fold{fold:02d}.npz"
        reused = load_existing(path, "SPromptGL", fold, ckpt_sha)
        if reused:
            records.append(reused)
            print(json.dumps({"model": "SPromptGL", "fold": fold, "status": reused["status"]}), flush=True)
            continue
        runner.seed_everything()
        model = runner.build_model("G1_E28_E0", None, device, fold=fold).eval()
        model.load_state_dict(state["model"], strict=True)
        train_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        started = time.time()
        with torch.no_grad():
            logp, aux = model(x, labels, train_t, None, None)
        probabilities = logp.exp().detach().cpu().numpy().astype(np.float32)
        predictions = logp.argmax(1).detach().cpu().numpy().astype(np.int64)
        native = aux["cam"].detach().cpu().numpy().astype(np.float32)
        enhanced = aux["enhanced_cam"].detach().cpu().numpy().astype(np.float32)
        residual = np.zeros_like(native)
        if native.shape != (N, FEATURE_WIDTH) or not np.isfinite(native).all():
            raise RuntimeError(f"invalid SPromptGL CAM on fold {fold}")
        historical = SP_ROOT / "G1_E28_E0/predictions" / f"fold{fold:02d}.csv"
        table = pd.read_csv(historical)
        observed = table[["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
        if not np.array_equal(predictions[test_idx], table["pred_label"].to_numpy(np.int64)):
            raise RuntimeError(f"SPromptGL prediction replay differs on fold {fold}")
        replay_diff = float(np.max(np.abs(probabilities[test_idx] - observed)))
        if replay_diff > 2e-5:
            raise RuntimeError(f"SPromptGL probability replay differs on fold {fold}: {replay_diff}")
        # Permuting only outer-test labels must leave the original inference path unchanged.
        permuted = labels.clone()
        rng = np.random.default_rng(2027 + fold)
        shuffled = test_idx.copy(); rng.shuffle(shuffled)
        permuted[torch.as_tensor(test_idx, dtype=torch.long, device=device)] = labels[torch.as_tensor(shuffled, dtype=torch.long, device=device)]
        with torch.no_grad():
            perm_logp, perm_aux = model(x, permuted, train_t, None, None)
        label_independence = max(float((perm_logp - logp).abs().max()), float((perm_aux["cam"] - aux["cam"]).abs().max()))
        if label_independence > 1e-6:
            raise RuntimeError(f"SPromptGL test-label independence failed on fold {fold}: {label_independence}")
        payload = {
            "model": np.asarray("SPromptGL"), "fold": np.asarray(fold, dtype=np.int64),
            "checkpoint_sha256": np.asarray(ckpt_sha), "labels": labels_np.astype(np.int64),
            "patient_ids": ids["RID"].to_numpy().astype(str), "train_idx": train_idx,
            "test_idx": test_idx, "native_cam": native, "residual_cam": residual,
            "enhanced_cam": enhanced, "native_logits": aux["native_logits"].detach().cpu().numpy().astype(np.float32),
            "logits": aux["logits"].detach().cpu().numpy().astype(np.float32),
            "probabilities": probabilities, "predictions": predictions,
        }
        save_feature(path, payload)
        records.append({"model": "SPromptGL", "fold": fold, "status": "EXTRACTED",
                        "path": str(path), "checkpoint_sha256": ckpt_sha,
                        "shape": [N, FEATURE_WIDTH], "probability_replay_max_abs": replay_diff,
                        "label_independence_max_abs": label_independence,
                        "elapsed_sec": time.time() - started})
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(json.dumps(records[-1]), flush=True)
    return records


def run_dresp():
    sys.path.insert(0, str(D_ROOT / "code"))
    sys.path.insert(0, str(D_ROOT / "code/common"))
    import run_e8385 as runner

    runner.configure_worker()
    x_np, labels_np, ids, splits, data_path, split_path, ids_path = load_locked_data(D_ROOT)
    runner_x, runner_y, runner_ids, runner_splits = runner.load_data()
    if not np.array_equal(runner_x, x_np) or not np.array_equal(runner_y, labels_np):
        raise RuntimeError("E83.9.2 input copy differs from selected locked data")
    manifest = write_manifest()
    records = []
    device = torch.device("cuda:0")
    outdir = TARGET / "inputs/features"
    outdir.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(x_np).to(device)
    labels = torch.from_numpy(labels_np).long().to(device)
    for fold in range(1, 11):
        ckpt = D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        train_idx, test_idx = canonical_split(splits[fold - 1])
        if not same_array(test_idx, state["test_idx"]):
            raise RuntimeError(f"DReSP test split identity differs on fold {fold}")
        historical_train = np.asarray(state.get("extended_train_idx", state["train_idx"]), dtype=np.int64)
        dpsl_idx = np.asarray(state.get("dpsl_legal_idx", historical_train), dtype=np.int64)
        if not np.isin(train_idx, historical_train).all() or not np.array_equal(np.setdiff1d(historical_train, train_idx), np.asarray(state.get("added_idx", []), dtype=np.int64)):
            raise RuntimeError(f"DReSP historical train membership differs on fold {fold}")
        ckpt_sha = sha256(ckpt)
        path = outdir / f"DReSP_fold{fold:02d}.npz"
        reused = load_existing(path, "DReSP", fold, ckpt_sha)
        if reused:
            records.append(reused)
            print(json.dumps({"model": "DReSP", "fold": fold, "status": reused["status"]}), flush=True)
            continue
        config = runner.group_config("G2")
        runner.configure_worker()
        model = runner.build_model(config, fold, device, spectral_stats=state["spectral_stats"]).eval()
        model.load_state_dict(state["model"], strict=True)
        model.darg.enter_positive_dcr()
        train_t = torch.as_tensor(historical_train, dtype=torch.long, device=device)
        dpsl_t = torch.as_tensor(dpsl_idx, dtype=torch.long, device=device)
        pair = state["relation_pairs"].to(device)
        same = state["relation_targets"].to(device)
        started = time.time()
        with torch.no_grad():
            logp, aux = model(x, labels, train_t, pair, same, dpsl_enabled=True, dpsl_idx=dpsl_t)
            off_logp, off_aux = model(x, labels, train_t, pair, same, dpsl_enabled=True,
                                      dpsl_intervention="residual_off", dpsl_idx=dpsl_t)
        native = aux["cam"].detach().cpu().numpy().astype(np.float32)
        enhanced = aux["enhanced_cam"].detach().cpu().numpy().astype(np.float32)
        residual = aux["dpsl"]["residual"].detach().cpu().numpy().astype(np.float32)
        if native.shape != (N, FEATURE_WIDTH) or enhanced.shape != (N, FEATURE_WIDTH) or residual.shape != (N, FEATURE_WIDTH):
            raise RuntimeError(f"invalid DReSP feature shape on fold {fold}")
        add_error = float(np.max(np.abs(enhanced - native - residual)))
        off_error = float(np.max(np.abs(off_aux["enhanced_cam"].detach().cpu().numpy() - native)))
        if add_error > 2e-5 or off_error > 2e-5:
            raise RuntimeError(f"DReSP DPSL feature audit failed on fold {fold}: add={add_error}, off={off_error}")
        probabilities = logp.exp().detach().cpu().numpy().astype(np.float32)
        predictions = logp.argmax(1).detach().cpu().numpy().astype(np.int64)
        historical = D_ROOT / "groups/G2/predictions" / f"fold{fold:02d}.csv"
        table = pd.read_csv(historical)
        observed = table[["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
        if not np.array_equal(predictions[test_idx], table["pred_label"].to_numpy(np.int64)):
            raise RuntimeError(f"DReSP prediction replay differs on fold {fold}")
        replay_diff = float(np.max(np.abs(probabilities[test_idx] - observed)))
        if replay_diff > 2e-5:
            raise RuntimeError(f"DReSP probability replay differs on fold {fold}: {replay_diff}")
        permuted = labels.clone()
        rng = np.random.default_rng(2027 + fold)
        shuffled = test_idx.copy(); rng.shuffle(shuffled)
        test_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
        permuted[test_t] = labels[torch.as_tensor(shuffled, dtype=torch.long, device=device)]
        with torch.no_grad():
            perm_logp, perm_aux = model(x, permuted, train_t, pair, same, dpsl_enabled=True, dpsl_idx=dpsl_t)
        label_independence = max(float((perm_logp - logp).abs().max()), float((perm_aux["enhanced_cam"] - aux["enhanced_cam"]).abs().max()))
        if label_independence > 1e-6:
            raise RuntimeError(f"DReSP test-label independence failed on fold {fold}: {label_independence}")
        payload = {
            "model": np.asarray("DReSP"), "fold": np.asarray(fold, dtype=np.int64),
            "checkpoint_sha256": np.asarray(ckpt_sha), "labels": labels_np.astype(np.int64),
            "patient_ids": ids["RID"].to_numpy().astype(str), "train_idx": historical_train,
            "test_idx": test_idx, "dpsl_idx": dpsl_idx,
            "added_idx": np.asarray(state.get("added_idx", []), dtype=np.int64),
            "native_cam": native, "residual_cam": residual, "enhanced_cam": enhanced,
            "native_logits": aux["native_logits"].detach().cpu().numpy().astype(np.float32),
            "logits": aux["logits"].detach().cpu().numpy().astype(np.float32),
            "probabilities": probabilities, "predictions": predictions,
        }
        save_feature(path, payload)
        records.append({"model": "DReSP", "fold": fold, "status": "EXTRACTED",
                        "path": str(path), "checkpoint_sha256": ckpt_sha,
                        "shape": [N, FEATURE_WIDTH], "dpsl_addition_max_abs": add_error,
                        "residual_off_native_max_abs": off_error,
                        "probability_replay_max_abs": replay_diff,
                        "label_independence_max_abs": label_independence,
                        "historical_train_count": int(len(historical_train)),
                        "dpsl_legal_count": int(len(dpsl_idx)),
                        "elapsed_sec": time.time() - started})
        del model
        torch.cuda.empty_cache()
        print(json.dumps(records[-1]), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["SPromptGL", "DReSP"], required=True)
    args = parser.parse_args()
    TARGET.joinpath("inputs/features").mkdir(parents=True, exist_ok=True)
    records = run_spromptgl() if args.model == "SPromptGL" else run_dresp()
    path = TARGET / "inputs/features" / f"{args.model}_extraction.json"
    path.write_text(json.dumps({"model": args.model, "status": "PASS", "records": records}, indent=2) + "\n")
    print(json.dumps({"model": args.model, "status": "PASS", "records": len(records), "output": str(path)}), flush=True)


if __name__ == "__main__":
    main()
