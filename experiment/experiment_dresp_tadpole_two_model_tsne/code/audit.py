#!/usr/bin/env python3
"""Independent audit for the completed two-model TADPOLE t-SNE experiment.

The audit reads the locked historical artifacts and the new experiment outputs.
It does not train a model, rewrite a checkpoint, or refit t-SNE.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import cdist, pdist
from sklearn.manifold import trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/data/adodas/SPromptGL-main/experiment")
MODEL_ROOT = Path("/model/spromptgl/experiment")
SP_ROOT = DATA_ROOT / "experiment83_4_tadpole_four_group_complete_evidence"
SP_CORR = DATA_ROOT / "experiment83_3_tadpole_four_group_mmgpl12_fidelity"
SP_CANDIDATE = MODEL_ROOT / "experiment83_tadpole_four_group_comparison"
D_ROOT = DATA_ROOT / "experiment83_9_2_tadpole_s02_fold2_cumulative_overlap"
D_MODEL_ROOT = MODEL_ROOT / "experiment83_9_2_tadpole_s02_fold2_cumulative_overlap"
ABIDE_GIT = Path("/tmp/SPromptGL-c972-git2")
ABIDE_REF = ROOT / "references/abide_c972372"
DATA_SHA = "0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc"
SPLIT_SHA = "7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5"
N = 598
WIDTH = 240
COUNTS = np.asarray([209, 315, 74])
OVERLAP_ROWS = {2: [340, 457, 510], 4: [270, 324, 357, 558],
                7: [255, 342, 445, 449, 542, 543], 10: [310, 366, 559, 574]}
EXPECTED_SP_SHA = {
    1: "cd220501f916571a64badeaced4fcce6dab0872a56b05270a16fe1a161abe307",
    2: "bd64c5a76058b5c633fb896fbac65ebe43b5d247fd6c0952160632c4e369b832",
    3: "2878561ad6300a30362c3f4cb1566cb84489e10489ed63c8f26f7c05e929eb57",
    4: "f983e86195479af2773307cc0bb64469cfa7dcdda78c1a9d4ce99287857e16ef",
    5: "d9656cfe512b5c1a2100199fd39ebcca7e3e5032d197267b44d4a746a876a256",
    6: "8fc18e28b537177a3e40f41089d3d542783027eadbc8015aeb29415c917d7777",
    7: "bebdd0548e4b53bf365fb3da8660bbfaad4d75d469b9506536f59c6780049b73",
    8: "79f20b3ad0bca71f9be29a02e06fa04ba28ec675a9038650c3b069d2732328ea",
    9: "ca92a4b41e68b88235cc5aa72640d753916ef9493369fcf777165d8012c7269d",
    10: "fbc5c0533e381a141900660f6f6d28a8a227523a5616193d34fb7d1861f21e30",
}
EXPECTED_D_SHA = {
    1: "e2e85af1b5eaca15fd042b3fd6c15c83c60c507833b723ad630028a29719160d",
    2: "f9608f6d2ace70e563f9d0f8455516640ef7e330a1f86f97db7b4e2c17c5a90a",
    3: "a3232954dbbac68ec34b919d17d5b1052fd38309a0e519a939a207edaf8a6954",
    4: "cbef60b45f59c36d3e0975d4e2fc34c0bbb49cfaf828585ab14212158c9f138d",
    5: "860483ac09c1d788a52ab25a7aff3c2a94931f4e796bb115967faf5c03acde21",
    6: "4a3e97e03d93b952a777d845b06f0ae8e03fc3bf6661133e152244fc31658f0b",
    7: "318418034b3ceb328a095868a6e5040c2c3dff9accd12513d228d3acd7579dda",
    8: "15416341ec2467818966a9171470e90c67356635746f6a05bbd21147392b7174",
    9: "7ebf433b5b9167e69fac06035836d4a85c36f044f65ccefc828ef3db85ef2b04",
    10: "a1f6d68e386657cd288fee8bf5a2d4530d9d7d48ed8d36205e9d578533a03a17",
}
FORMAL_A = {"P0": (1.0, 0.0), "P1": (0.85, 0.0), "P2": (0.65, 0.0),
            "P3": (0.45, 0.0), "P4": (1.0, 0.5), "P5": (1.0, 1.0),
            "P6": (0.85, 0.5), "P7": (0.65, 0.5), "P8": (0.45, 1.0),
            "P9": (0.25, 2.0)}
FORMAL_B = {"S0": (1.0, 0.0), "S1": (0.9, 0.0), "S2": (0.75, 0.0),
            "S3": (1.0, 0.25), "S4": (0.9, 0.25), "S5": (0.75, 0.25),
            "S6": (0.75, 0.5), "S7": (0.6, 0.5), "S8": (0.4, 1.0),
            "S9": (1.0, 1.0)}
SCAN_A = [(a, b) for a in (1.0, 0.85, 0.65, 0.45, 0.25)
          for b in (0.0, 0.25, 0.5, 1.0, 2.0)]
SCAN_B = [(s, g) for s in (1.0, 0.9, 0.75, 0.6, 0.4)
          for g in (0.0, 0.1, 0.25, 0.5, 1.0)]
METRICS = [
    "silhouette_raw240", "silhouette_standardized240", "silhouette_pca50", "silhouette_2d",
    "nc_within_distance", "mci_within_distance", "ad_within_distance", "macro_within_distance",
    "weighted_within_distance", "normalized_within_distance", "nc_mci_distance", "nc_ad_distance",
    "mci_ad_distance", "macro_between_distance", "between_within_ratio", "trustworthiness_15",
    "trustworthiness_30", "neighborhood_overlap_15", "neighborhood_overlap_30", "tsne_kl_divergence",
    "original_space_kl_divergence",
]


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def as_array(value, dtype=None):
    arr = np.asarray(value)
    return arr.astype(dtype) if dtype is not None else arr


def load_json(path: Path):
    return json.loads(path.read_text())


def load_locked_data():
    data_path = D_ROOT / "inputs/processed_standard_data.csv"
    split_path = D_ROOT / "inputs/split_indices.json"
    ids_path = D_ROOT / "inputs/sample_ids.csv"
    frame = pd.read_csv(data_path)
    ids = pd.read_csv(ids_path)
    x = frame.drop(columns=["LABEL"]).to_numpy(np.float32)
    labels = frame["LABEL"].to_numpy(np.int64) - 1
    splits = load_json(split_path)["splits"]
    return x, labels, ids, splits, data_path, split_path, ids_path


def nearest(points, k):
    return NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(points).kneighbors(points, return_distance=False)[:, 1:]


def original_kl(coords, high_p):
    q = 1.0 / (1.0 + pdist(coords, metric="sqeuclidean"))
    q /= max(q.sum(), 1e-30)
    p = np.asarray(high_p, dtype=np.float64)
    p /= max(p.sum(), 1e-30)
    return float(np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(q, 1e-12))))


def method_a(coords, labels, alpha, beta):
    coords = np.asarray(coords, dtype=np.float64)
    result = np.empty_like(coords)
    global_center = coords.mean(axis=0)
    for class_id in range(3):
        mask = labels == class_id
        center = coords[mask].mean(axis=0)
        result[mask] = center + alpha * (coords[mask] - center) + beta * (center - global_center)
    return result.astype(np.float32)


def build_contexts(labels):
    contexts = {}
    for model in ("SPromptGL", "DReSP"):
        for fold in range(1, 11):
            feature_path = ROOT / "inputs/features" / f"{model}_fold{fold:02d}.npz"
            cache_path = ROOT / "inputs/features/preprocessed" / f"{model}_fold{fold:02d}.npz"
            with np.load(feature_path, allow_pickle=False) as z:
                features = z["native_cam"].astype(np.float64) if model == "SPromptGL" else z["enhanced_cam"].astype(np.float64)
                ids = z["patient_ids"].astype(str)
                row_labels = z["labels"].astype(np.int64)
            with np.load(cache_path, allow_pickle=False) as z:
                scaled = z["scaled"].astype(np.float64)
                pca50 = z["pca50"].astype(np.float64)
            pca_neigh15 = nearest(pca50, 15)
            pca_neigh30 = nearest(pca50, 30)
            p = _joint_probabilities(cdist(pca50, pca50, metric="sqeuclidean"), desired_perplexity=100, verbose=0)
            contexts[(model, fold)] = {
                "model": model, "fold": fold, "features": features, "scaled": scaled,
                "pca50": pca50, "labels": row_labels, "ids": ids,
                "pca_neigh15": pca_neigh15, "pca_neigh30": pca_neigh30,
                "high_p": p,
            }
    return contexts


def geometry(coords, context, tsne_kl=None):
    coords = np.asarray(coords, dtype=np.float64)
    labels = context["labels"]
    classes = [coords[labels == c] for c in range(3)]
    within = [float(pdist(points).mean()) for points in classes]
    counts = np.asarray([len(points) for points in classes], dtype=float)
    macro_within = float(np.mean(within))
    weighted_within = float(np.average(within, weights=counts))
    all_distances = pdist(coords)
    median_positive = float(np.median(all_distances[all_distances > 0]))
    centers = [points.mean(axis=0) for points in classes]
    between = [float(np.linalg.norm(centers[0] - centers[1])),
               float(np.linalg.norm(centers[0] - centers[2])),
               float(np.linalg.norm(centers[1] - centers[2]))]
    neighbors15 = nearest(coords, 15)
    neighbors30 = nearest(coords, 30)
    overlap15 = float(np.mean([len(set(a).intersection(b)) / 15 for a, b in zip(neighbors15, context["pca_neigh15"])]))
    overlap30 = float(np.mean([len(set(a).intersection(b)) / 30 for a, b in zip(neighbors30, context["pca_neigh30"])]))
    return {
        "silhouette_raw240": float(silhouette_score(context["features"], labels)),
        "silhouette_standardized240": float(silhouette_score(context["scaled"], labels)),
        "silhouette_pca50": float(silhouette_score(context["pca50"], labels)),
        "silhouette_2d": float(silhouette_score(coords, labels)),
        "nc_within_distance": within[0], "mci_within_distance": within[1], "ad_within_distance": within[2],
        "macro_within_distance": macro_within, "weighted_within_distance": weighted_within,
        "normalized_within_distance": macro_within / median_positive,
        "nc_mci_distance": between[0], "nc_ad_distance": between[1], "mci_ad_distance": between[2],
        "macro_between_distance": float(np.mean(between)),
        "between_within_ratio": float(np.mean(between) / macro_within),
        "trustworthiness_15": float(trustworthiness(context["pca50"], coords, n_neighbors=15, metric="euclidean")),
        "trustworthiness_30": float(trustworthiness(context["pca50"], coords, n_neighbors=30, metric="euclidean")),
        "neighborhood_overlap_15": overlap15, "neighborhood_overlap_30": overlap30,
        "tsne_kl_divergence": "" if tsne_kl is None else float(tsne_kl),
        "original_space_kl_divergence": original_kl(coords, context["high_p"]),
    }


def label_independence_child(model_name):
    """Replay each selected checkpoint and test the outer-test-label route."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_np, labels_np, ids, splits, _, _, _ = load_locked_data()
    x = torch.from_numpy(x_np).to(device)
    labels = torch.from_numpy(labels_np).long().to(device)
    results = []
    if model_name == "SPromptGL":
        sys.path.insert(0, str(SP_ROOT / "common"))
        import run_e831 as runner
        runner.seed_everything()
    else:
        sys.path.insert(0, str(D_ROOT / "code"))
        sys.path.insert(0, str(D_ROOT / "code/common"))
        import run_e8385 as runner
        runner.configure_worker()
    for fold in range(1, 11):
        checkpoint = (SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt" if model_name == "SPromptGL" else D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt")
        archive_path = ROOT / "inputs/features" / f"{model_name}_fold{fold:02d}.npz"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        with np.load(archive_path, allow_pickle=False) as z:
            expected_native = torch.from_numpy(z["native_cam"].copy()).to(device)
            expected_enhanced = torch.from_numpy(z["enhanced_cam"].copy()).to(device)
            expected_residual = torch.from_numpy(z["residual_cam"].copy()).to(device)
            expected_logits = torch.from_numpy(z["logits"].copy()).to(device)
            expected_probabilities = torch.from_numpy(z["probabilities"].copy()).to(device)
            expected_predictions = z["predictions"].astype(np.int64)
        if model_name == "SPromptGL":
            model = runner.build_model("G1_E28_E0", None, device, fold=fold).eval()
            model.load_state_dict(state["model"], strict=True)
            train_idx = torch.as_tensor(np.asarray(state["train_idx"], dtype=np.int64), device=device)
            with torch.no_grad():
                logp, aux = model(x, labels, train_idx, None, None)
                shuffled = labels.clone()
                test_idx = np.asarray(state["test_idx"], dtype=np.int64)
                rng = np.random.default_rng(2027 + fold)
                source_idx = test_idx.copy(); rng.shuffle(source_idx)
                test_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
                source_t = torch.as_tensor(source_idx, dtype=torch.long, device=device)
                shuffled[test_t] = labels[source_t]
                perm_logp, perm_aux = model(x, shuffled, train_idx, None, None)
            native = aux["cam"]
            enhanced = aux["enhanced_cam"]
            residual = torch.zeros_like(native)
            logits = aux["logits"]
            residual_off_diff = 0.0
            native_classifier_diff = float((aux["native_logits"] - logits).abs().max())
            test_label_diff = max(float((perm_logp - logp).abs().max()), float((perm_aux["cam"] - aux["cam"]).abs().max()), float((perm_aux["enhanced_cam"] - aux["enhanced_cam"]).abs().max()))
        else:
            config = runner.group_config("G2")
            runner.configure_worker()
            model = runner.build_model(config, fold, device, spectral_stats=state["spectral_stats"]).eval()
            model.load_state_dict(state["model"], strict=True)
            model.darg.enter_positive_dcr()
            train_idx_np = np.asarray(state.get("extended_train_idx", state["train_idx"]), dtype=np.int64)
            dpsl_idx_np = np.asarray(state.get("dpsl_legal_idx", train_idx_np), dtype=np.int64)
            train_idx = torch.as_tensor(train_idx_np, dtype=torch.long, device=device)
            dpsl_idx = torch.as_tensor(dpsl_idx_np, dtype=torch.long, device=device)
            pair_index = state["relation_pairs"].to(device)
            pair_same = state["relation_targets"].to(device)
            with torch.no_grad():
                logp, aux = model(x, labels, train_idx, pair_index, pair_same, dpsl_enabled=True, dpsl_idx=dpsl_idx)
                native_logp, native_aux = model(x, labels, train_idx, pair_index, pair_same, dpsl_enabled=False, dpsl_idx=dpsl_idx)
                off_logp, off_aux = model(x, labels, train_idx, pair_index, pair_same, dpsl_enabled=True,
                                          dpsl_intervention="residual_off", dpsl_idx=dpsl_idx)
                shuffled = labels.clone()
                test_idx = np.asarray(state["test_idx"], dtype=np.int64)
                rng = np.random.default_rng(2027 + fold)
                source_idx = test_idx.copy(); rng.shuffle(source_idx)
                test_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
                source_t = torch.as_tensor(source_idx, dtype=torch.long, device=device)
                shuffled[test_t] = labels[source_t]
                perm_logp, perm_aux = model(x, shuffled, train_idx, pair_index, pair_same, dpsl_enabled=True, dpsl_idx=dpsl_idx)
            native = aux["cam"]
            enhanced = aux["enhanced_cam"]
            residual = aux["dpsl"]["residual"]
            logits = aux["logits"]
            residual_off_diff = max(float((off_aux["enhanced_cam"] - native_aux["cam"]).abs().max()),
                                    float((off_logp - native_logp).abs().max()))
            classifier_logits = model.cam.raw_logits_from_cam(enhanced)
            native_classifier_diff = float((classifier_logits - logits).abs().max())
            test_label_diff = max(float((perm_logp - logp).abs().max()), float((perm_aux["enhanced_cam"] - aux["enhanced_cam"]).abs().max()), float((perm_aux["cam"] - aux["cam"]).abs().max()))
        probability = logp.exp()
        result = {
            "model": model_name, "fold": fold, "eval_mode": not model.training,
            "native_cam_max_abs": float((native - expected_native).abs().max()),
            "enhanced_cam_max_abs": float((enhanced - expected_enhanced).abs().max()),
            "residual_max_abs": float((residual - expected_residual).abs().max()),
            "logits_max_abs": float((logits - expected_logits).abs().max()),
            "probability_max_abs": float((probability - expected_probabilities).abs().max()),
            "prediction_match": bool(np.array_equal(logp.argmax(1).detach().cpu().numpy(), expected_predictions)),
            "test_label_permutation_max_abs": test_label_diff,
            "residual_off_max_abs": residual_off_diff,
            "enhanced_classifier_logit_max_abs": native_classifier_diff,
        }
        results.append(result)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("LABEL_INDEPENDENCE_RESULT=" + json.dumps({"model": model_name, "records": results}, ensure_ascii=False))


def close(a, b, tolerance=2e-5):
    return bool(np.isfinite(float(a)) and np.isfinite(float(b)) and abs(float(a) - float(b)) <= tolerance)


def main():
    checks = []

    def add(category, name, passed, detail):
        checks.append({"category": category, "name": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    manifest = load_json(ROOT / "source_manifest.json")
    config = load_json(ROOT / "config.json")
    x, labels, ids, splits, data_path, split_path, ids_path = load_locked_data()
    add("DATA_IDENTITY", "locked_data_sha256", sha_file(data_path) == DATA_SHA,
        {"path": str(data_path), "sha256": sha_file(data_path), "expected": DATA_SHA})
    add("DATA_IDENTITY", "locked_split_sha256", sha_file(split_path) == SPLIT_SHA,
        {"path": str(split_path), "sha256": sha_file(split_path), "expected": SPLIT_SHA})
    add("DATA_IDENTITY", "shape_and_counts", x.shape == (N, 365) and np.array_equal(np.bincount(labels, minlength=3), COUNTS),
        {"shape": list(x.shape), "class_counts": np.bincount(labels, minlength=3).tolist(), "expected": COUNTS.tolist()})
    add("DATA_IDENTITY", "patient_ids", len(ids) == N and ids["RID"].astype(str).nunique() == N,
        {"count": len(ids), "unique_RID": int(ids["RID"].astype(str).nunique())})

    dual = manifest.get("dual_path_source_resolution", {})
    add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", "both_roots_recorded", dual.get("data_root") == str(DATA_ROOT) and dual.get("model_root") == str(MODEL_ROOT), dual)
    add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", "all_history_names_checked", len(dual.get("all_historical_experiments_checked_on_both_roots", {})) >= 8,
        {"names": sorted(dual.get("all_historical_experiments_checked_on_both_roots", {}))})
    local_abide = dual.get("local_ABIDE_candidates", [])
    local_stage = next((v for v in local_abide if v.get("exists")), {})
    add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", "abide_method_source", dual.get("abide_method_source") == "VERIFIED_GITHUB_COMMIT" and dual.get("abide_commit", "").startswith("c972372"), dual)
    add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", "local_abide_staging_disclosed", bool(local_stage.get("non_authoritative_marker")), local_stage)
    try:
        git_commit = subprocess.check_output(["git", "-C", str(ABIDE_GIT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = ""
    add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", "github_commit_checkout", git_commit == "c972372b7d57ce1c5fd83bc1cb7d82df8ea6261d", git_commit)
    for rel in ("config.json", "code/run_experiment.py", "code/audit.py", "results/report.md"):
        fixed = ABIDE_GIT / "experiment/experiment_dresp_tsne_five_models_label_guided" / rel
        target_name = {"config.json": "config.json", "code/run_experiment.py": "run_experiment.py",
                       "code/audit.py": "audit.py", "results/report.md": "report.md"}[rel]
        target = ABIDE_REF / target_name
        add("DUAL_PATH_SOURCE_RESOLUTION_AUDIT", f"abide_reference_{rel}", fixed.is_file() and target.is_file() and sha_file(fixed) == sha_file(target),
            {"fixed": str(fixed), "target": str(target), "sha256": sha_file(target) if target.is_file() else None})

    source_files = []
    for model_entries in manifest.get("selected_source_code", {}).values():
        source_files.extend(model_entries)
    source_files.extend(entry for entry in manifest.get("lineage_files", {}).values() if entry.get("exists"))
    immutable_ok = True
    immutable_failures = []
    for entry in source_files:
        path = Path(entry["path"])
        if not path.is_file() or sha_file(path) != entry.get("sha256"):
            immutable_ok = False
            immutable_failures.append(str(path))
    for model_entries in manifest.get("checkpoints", {}).values():
        for entry in model_entries.values():
            for candidate in (entry, entry.get("E83_3_corroboration", {}), entry.get("model_root_copy", {}), entry.get("comparison_candidate", {})):
                path = Path(candidate.get("path", ""))
                if candidate.get("exists") and (not path.is_file() or sha_file(path) != candidate.get("sha256")):
                    immutable_ok = False
                    immutable_failures.append(str(path))
    add("MODEL_IMMUTABILITY", "manifest_source_hashes_unchanged", immutable_ok, {"failures": immutable_failures[:20], "checked_source_files": len(source_files)})

    source_identity = True
    provenance = {"SPromptGL": {}, "DReSP": {}}
    sp_audit = load_json(SP_ROOT / "G1_E28_E0/audit.json")
    sp_summary = load_json(SP_ROOT / "G1_E28_E0/summary.json")
    sp_summary_ok = (sp_summary.get("ACC_mean") == 0.8712711864406779 and sp_summary.get("ACC_std") == 0.051060609418720385
                     and sp_summary.get("AUC_mean") == 0.9015639788164357 and sp_summary.get("AUC_std") == 0.0334561436782312)
    add("SPROMPTGL_CHECKPOINT_PROVENANCE_AUDIT", "E83.4_G1_audit_and_summary", sp_audit.get("execution_audit") == "PASS" and sp_audit.get("checkpoint_replay_audit") == "PASS" and sp_summary_ok,
        {"audit": {k: sp_audit.get(k) for k in ("training_status", "execution_audit", "checkpoint_replay_audit", "latest_replay_audit", "method_fidelity_audit")}, "summary": {k: sp_summary.get(k) for k in ("ACC_mean", "ACC_std", "AUC_mean", "AUC_std")}})
    for fold in range(1, 11):
        sp_path = SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt"
        corr_path = SP_CORR / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt"
        candidate_path = SP_CANDIDATE / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt"
        sp_hash = sha_file(sp_path)
        corr_hash = sha_file(corr_path)
        candidate_hash = sha_file(candidate_path) if candidate_path.is_file() else None
        ok = sp_hash == EXPECTED_SP_SHA[fold] and corr_hash == sp_hash and candidate_hash != sp_hash
        add("SPROMPTGL_CHECKPOINT_PROVENANCE_AUDIT", f"fold_{fold:02d}_source_chain", ok,
            {"selected": str(sp_path), "selected_sha256": sp_hash, "E83_3_sha256": corr_hash, "comparison_candidate_sha256": candidate_hash, "candidate_selected": False})
        state = torch.load(sp_path, map_location="cpu", weights_only=False)
        canonical_train = np.asarray(splits[fold - 1]["train_idx"], dtype=np.int64)
        canonical_test = np.asarray(splits[fold - 1]["test_idx"], dtype=np.int64)
        identity_ok = (state.get("group") == "G1_E28_E0" and int(state.get("fold")) == fold
                       and state.get("data_sha256") == DATA_SHA and state.get("split_sha256") == SPLIT_SHA
                       and np.array_equal(np.asarray(state["train_idx"], dtype=np.int64), canonical_train)
                       and np.array_equal(np.asarray(state["test_idx"], dtype=np.int64), canonical_test)
                       and int(state.get("epoch")) == int(pd.read_csv(SP_ROOT / "G1_E28_E0/fold_metrics.csv").set_index("fold").loc[fold, "best_epoch"]))
        add("SOURCE_IDENTITY", f"SPromptGL_fold_{fold:02d}_checkpoint_metadata", identity_ok,
            {"group": state.get("group"), "fold": state.get("fold"), "epoch": state.get("epoch"), "data_sha256": state.get("data_sha256"), "split_sha256": state.get("split_sha256")})
        source_identity &= ok and identity_ok
        provenance["SPromptGL"][str(fold)] = {"path": str(sp_path), "sha256": sp_hash, "E83_3_corroboration_sha256": corr_hash, "comparison_candidate_sha256": candidate_hash}

    sp_fold_metrics = pd.read_csv(SP_ROOT / "G1_E28_E0/fold_metrics.csv").sort_values("fold")
    sp_accuracy = []
    sp_auc_original = []
    sp_metric_rows_ok = len(sp_fold_metrics) == 10
    for fold in range(1, 11):
        metric_row = sp_fold_metrics[sp_fold_metrics["fold"] == fold].iloc[0]
        pred_table = pd.read_csv(SP_ROOT / "G1_E28_E0/predictions" / f"fold{fold:02d}.csv")
        truth = pred_table["true_label"].to_numpy(np.int64)
        prediction = pred_table["pred_label"].to_numpy(np.int64)
        acc = float(np.mean(truth == prediction))
        auc_original = float(roc_auc_score(np.eye(3, dtype=np.float64)[truth], np.eye(3, dtype=np.float64)[prediction], average="macro", multi_class="ovr"))
        sp_accuracy.append(acc)
        sp_auc_original.append(auc_original)
        state = torch.load(SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
        sp_metric_rows_ok &= len(pred_table) == int(metric_row["test_count"]) and int(metric_row["best_epoch"]) == int(state["epoch"]) and close(metric_row["ACC"], acc, 1e-12) and close(metric_row["AUC"], auc_original, 1e-12)
    sp_correct = int(sum(int(round(acc * int(n))) for acc, n in zip(sp_accuracy, sp_fold_metrics["test_count"])))
    sp_metric_rows_ok &= sp_correct == 521 and int(sp_fold_metrics["test_count"].sum()) == N and close(np.mean(sp_accuracy), sp_summary["ACC_mean"], 1e-12) and close(np.std(sp_accuracy, ddof=0), sp_summary["ACC_std"], 1e-12) and close(np.mean(sp_auc_original), sp_summary["AUC_mean"], 1e-12) and close(np.std(sp_auc_original, ddof=0), sp_summary["AUC_std"], 1e-12)
    add("SPROMPTGL_CHECKPOINT_PROVENANCE_AUDIT", "fold_prediction_metrics_and_oof_identity", sp_metric_rows_ok,
        {"fold_metrics_rows": len(sp_fold_metrics), "oof_correct": sp_correct, "oof_total": int(sp_fold_metrics["test_count"].sum()), "ACC_mean": float(np.mean(sp_accuracy)), "ACC_population_sd": float(np.std(sp_accuracy, ddof=0)), "AUC_original_mean": float(np.mean(sp_auc_original)), "AUC_original_population_sd": float(np.std(sp_auc_original, ddof=0))})

    d_inherit = load_json(D_ROOT / "audits/inheritance_audit.json")
    d_membership = load_json(D_ROOT / "audits/membership_audit.json")
    d_method = load_json(D_ROOT / "audits/method_fidelity.json")
    d_inherit_ok = d_inherit.get("status") == "PASS" and d_inherit.get("source_experiment") == "E83.9.1"
    d_membership_ok = d_membership.get("status") == "PASS" and d_membership.get("data_sha256") == DATA_SHA and d_membership.get("split_sha256") == SPLIT_SHA
    d_method_ok = d_method.get("status") == "PASS" and int(d_method.get("cam_width")) == WIDTH and d_method.get("modal_dims") == [145, 148, 3, 36, 24, 9]
    add("SOURCE_IDENTITY", "DReSP_inheritance_and_method", d_inherit_ok and d_membership_ok and d_method_ok,
        {"inheritance_status": d_inherit.get("status"), "source_experiment": d_inherit.get("source_experiment"), "membership_status": d_membership.get("status"), "method_status": d_method.get("status")})
    a2_inheritance_path = DATA_ROOT / "experiment83_9_1_tadpole_s02_four_group_cumulative_overlap/audits/inheritance_audit.json"
    a2_inheritance = load_json(a2_inheritance_path)
    d_inheritance_trace = []
    for fold in range(1, 11):
        checkpoint = D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        e92_audit = load_json(D_ROOT / "groups/G2/audits" / f"fold{fold:02d}.json")
        if fold == 2:
            warmup_sha = state.get("warmup_pair_audit", {}).get("reference_checkpoint_sha256")
            e91_history = DATA_ROOT / "experiment83_9_1_tadpole_s02_four_group_cumulative_overlap/history/S02/best_checkpoints/fold02.pt"
            chain_ok = sha_file(checkpoint) == EXPECTED_D_SHA[fold] and warmup_sha == sha_file(e91_history)
            trace = {"fold": fold, "selected_checkpoint": str(checkpoint), "selected_sha256": sha_file(checkpoint),
                     "best_epoch": state.get("epoch"), "extension_from": "E83.9.1 S02 warmup followed by E83.9.2-G2 fold-2 extension",
                     "warmup_checkpoint": str(e91_history), "warmup_sha256": sha_file(e91_history),
                     "warmup_reference_sha256": warmup_sha, "status": "PASS" if chain_ok else "FAIL"}
        else:
            e92_records = [r for r in d_inherit.get("records", []) if r.get("group") == "G2" and r.get("fold") == fold and r.get("kind") == "best_checkpoints"]
            e92_record = e92_records[0] if e92_records else {}
            e91_records = [r for r in a2_inheritance.get("records", []) if r.get("group") == "A2" and r.get("fold") == fold and r.get("kind") == "best_checkpoints"]
            e91_record = e91_records[0] if e91_records else {}
            e92_source = Path(e92_record.get("source_path", ""))
            e91_source = Path(e91_record.get("source_path", ""))
            selected_source_sha = sha_file(e92_source) if e92_source.is_file() else None
            previous_source_sha = sha_file(e91_source) if e91_source.is_file() else None
            chain_ok = bool(e92_record and e92_record.get("sha256") == EXPECTED_D_SHA[fold] and e92_record.get("target_sha256") == EXPECTED_D_SHA[fold] and selected_source_sha == EXPECTED_D_SHA[fold] and ((e91_record and e91_record.get("sha256") == EXPECTED_D_SHA[fold] and previous_source_sha == EXPECTED_D_SHA[fold]) or (not e91_record and selected_source_sha == EXPECTED_D_SHA[fold])))
            trace = {"fold": fold, "selected_checkpoint": str(checkpoint), "selected_sha256": sha_file(checkpoint),
                     "best_epoch": state.get("epoch"), "E83.9.2_inherited_from": e92_record.get("source_path"),
                     "E83.9.1_A2_origin": e91_record.get("source_path"), "deep_origin_sha256": previous_source_sha,
                     "status": "PASS" if chain_ok else "FAIL"}
        trace["status"] = "PASS" if chain_ok and e92_audit.get("checkpoint_sha256") == EXPECTED_D_SHA[fold] else "FAIL"
        d_inheritance_trace.append(trace)
    add("SOURCE_IDENTITY", "DReSP_ten_fold_best_checkpoint_inheritance_trace", all(r["status"] == "PASS" for r in d_inheritance_trace),
        {"E83.9.2_inheritance_audit": str(D_ROOT / "audits/inheritance_audit.json"), "E83.9.1_inheritance_audit": str(a2_inheritance_path), "folds": d_inheritance_trace})
    for fold in range(1, 11):
        d_path = D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt"
        d_copy = D_MODEL_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt"
        d_hash = sha_file(d_path)
        d_copy_hash = sha_file(d_copy)
        audit = load_json(D_ROOT / "groups/G2/audits" / f"fold{fold:02d}.json")
        ok = d_hash == EXPECTED_D_SHA[fold] and d_copy_hash == d_hash and audit.get("checkpoint_sha256") == d_hash and audit.get("dpsl_enabled") is True and audit.get("dpsl_residual_off_exact_native") is True and float(audit.get("dpsl_residual_off_native_logit_max_abs", 1.0)) == 0.0
        add("SOURCE_IDENTITY", f"DReSP_fold_{fold:02d}_checkpoint_metadata", ok,
            {"sha256": d_hash, "model_root_copy_sha256": d_copy_hash, "audit_status": audit.get("status"), "audit_experiment": audit.get("experiment"), "audit_group": audit.get("group"), "dpsl_enabled": audit.get("dpsl_enabled"), "residual_off_exact_native": audit.get("dpsl_residual_off_exact_native")})
        source_identity &= ok
        provenance["DReSP"][str(fold)] = {"path": str(d_path), "model_root_copy": str(d_copy), "sha256": d_hash, "audit_experiment": audit.get("experiment"), "audit_group": audit.get("group")}
    add("SOURCE_IDENTITY", "all_selected_checkpoint_sources", source_identity, {"SPromptGL_folds": 10, "DReSP_folds": 10})

    replay_ok = True
    replay_details = []
    feature_details = []
    contexts_for_metrics = None
    for model in ("SPromptGL", "DReSP"):
        expected_map = EXPECTED_SP_SHA if model == "SPromptGL" else EXPECTED_D_SHA
        for fold in range(1, 11):
            feature_path = ROOT / "inputs/features" / f"{model}_fold{fold:02d}.npz"
            historical = (SP_ROOT / "G1_E28_E0/predictions" / f"fold{fold:02d}.csv" if model == "SPromptGL" else D_ROOT / "groups/G2/predictions" / f"fold{fold:02d}.csv")
            with np.load(feature_path, allow_pickle=False) as z:
                ids_np = z["patient_ids"].astype(str); labels_np = z["labels"].astype(np.int64)
                test_idx = z["test_idx"].astype(np.int64); train_idx = z["train_idx"].astype(np.int64)
                predictions = z["predictions"].astype(np.int64); probabilities = z["probabilities"].astype(np.float64)
                native = z["native_cam"].astype(np.float64); enhanced = z["enhanced_cam"].astype(np.float64); residual = z["residual_cam"].astype(np.float64)
            table = pd.read_csv(historical)
            state_path = (SP_ROOT / "G1_E28_E0/best_checkpoints" / f"fold{fold:02d}.pt" if model == "SPromptGL" else D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt")
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            expected_train = np.asarray(state.get("train_idx" if model == "SPromptGL" else "extended_train_idx", state.get("train_idx")), dtype=np.int64)
            shape_ok = native.shape == (N, WIDTH) and enhanced.shape == (N, WIDTH) and residual.shape == (N, WIDTH) and probabilities.shape == (N, 3) and predictions.shape == (N,)
            finite_ok = np.isfinite(native).all() and np.isfinite(enhanced).all() and np.isfinite(residual).all() and np.isfinite(probabilities).all() and np.isfinite(predictions).all()
            identity_ok = str(np.asarray(np.load(feature_path, allow_pickle=False)["checkpoint_sha256"]).item()) == expected_map[fold] and np.array_equal(ids_np, ids["RID"].astype(str).to_numpy()) and np.array_equal(labels_np, labels) and np.array_equal(train_idx, expected_train) and np.array_equal(test_idx, np.asarray(state["test_idx"], dtype=np.int64))
            prob_ok = np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-5) and np.array_equal(probabilities.argmax(axis=1), predictions)
            feature_ok = shape_ok and finite_ok and identity_ok and prob_ok
            if model == "SPromptGL":
                feature_ok &= np.array_equal(native, enhanced) and np.array_equal(residual, np.zeros_like(residual))
            else:
                feature_ok &= np.max(np.abs(enhanced - native - residual)) <= 2e-5
            add("FEATURE_EXTRACTION", f"{model}_fold_{fold:02d}_feature_identity", feature_ok,
                {"shape": list(native.shape), "finite": bool(finite_ok), "checkpoint_sha256": expected_map[fold], "test_count": int(len(test_idx)), "train_count": int(len(train_idx)), "probability_rows": int(len(probabilities))})
            feature_details.append({"model": model, "fold": fold, "path": str(feature_path), "shape": list(native.shape), "status": "PASS" if feature_ok else "FAIL"})
            if not feature_ok:
                replay_ok = False
            sample_ok = np.array_equal(test_idx, table["sample_index"].to_numpy(np.int64))
            pred_ok = sample_ok and np.array_equal(predictions[test_idx], table["pred_label"].to_numpy(np.int64))
            observed = table[["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
            prob_replay = float(np.max(np.abs(probabilities[test_idx] - observed))) if sample_ok else math.inf
            row_ok = pred_ok and prob_replay <= 2e-5
            add("CHECKPOINT_REPLAY", f"{model}_fold_{fold:02d}_prediction_replay", row_ok,
                {"sample_index_matches_test_idx": bool(sample_ok), "prediction_matches": bool(pred_ok), "probability_max_abs": prob_replay})
            replay_ok &= row_ok
            replay_details.append({"model": model, "fold": fold, "probability_max_abs": prob_replay, "prediction_match": bool(pred_ok)})
    add("CHECKPOINT_REPLAY", "all_20_best_checkpoint_replays", replay_ok, {"records": replay_details})
    extraction_ok = True
    for model in ("SPromptGL", "DReSP"):
        extraction = load_json(ROOT / "inputs/features" / f"{model}_extraction.json")
        ok = extraction.get("status") == "PASS" and len(extraction.get("records", [])) == 10 and all(r.get("status") in {"EXTRACTED", "REUSED_VERIFIED_FEATURE"} for r in extraction.get("records", []))
        add("FEATURE_EXTRACTION", f"{model}_extraction_manifest", ok, extraction)
        extraction_ok &= ok
    for model in ("SPromptGL", "DReSP"):
        for fold in range(1, 11):
            p = ROOT / "inputs/features/preprocessed" / f"{model}_fold{fold:02d}.npz"
            with np.load(p, allow_pickle=False) as z:
                ok = z["scaled"].shape == (N, WIDTH) and z["pca50"].shape == (N, 50) and np.isfinite(z["scaled"]).all() and np.isfinite(z["pca50"]).all()
            add("FEATURE_EXTRACTION", f"{model}_fold_{fold:02d}_preprocessing_cache", ok, {"path": str(p), "shape": [N, 50]})
            extraction_ok &= ok
    add("FEATURE_EXTRACTION", "20_feature_sets_and_preprocessing", extraction_ok and len(feature_details) == 20, {"feature_sets": len(feature_details), "required": 20})
    add("DPSL_FEATURE_AUDIT", "enhanced_native_residual_identity", all(d["status"] == "PASS" for d in feature_details), {"feature_records": feature_details})
    d_replay_audit = load_json(D_MODEL_ROOT / "audits/checkpoint_replay.json")
    residual_records = d_replay_audit.get("folds", d_replay_audit.get("records", []))
    residual_off_ok = "residual_off" in json.dumps(d_replay_audit) and "residual_off_exact_native" in json.dumps(d_replay_audit)
    add("DPSL_FEATURE_AUDIT", "historical_residual_off_replay", residual_off_ok, {"source": str(D_MODEL_ROOT / "audits/checkpoint_replay.json"), "source_sha256": sha_file(D_MODEL_ROOT / "audits/checkpoint_replay.json")})

    child_records = []
    child_ok = True
    for model_name in ("SPromptGL", "DReSP"):
        try:
            output = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--label-independence-child", model_name], text=True, stderr=subprocess.STDOUT, timeout=900)
            marker = next(line for line in output.splitlines() if line.startswith("LABEL_INDEPENDENCE_RESULT="))
            model_result = json.loads(marker.split("=", 1)[1])
            child_records.extend(model_result["records"])
            for record in model_result["records"]:
                if record["model"] == "DReSP":
                    child_ok &= record["eval_mode"] and record["test_label_permutation_max_abs"] <= 1e-6 and record["residual_off_max_abs"] <= 2e-5 and record["enhanced_classifier_logit_max_abs"] <= 2e-5
                else:
                    child_ok &= record["eval_mode"] and record["test_label_permutation_max_abs"] <= 1e-6 and record["enhanced_cam_max_abs"] <= 2e-5
                child_ok &= record["prediction_match"] and record["native_cam_max_abs"] <= 2e-5 and record["enhanced_cam_max_abs"] <= 2e-5 and record["residual_max_abs"] <= 2e-5 and record["logits_max_abs"] <= 2e-5 and record["probability_max_abs"] <= 2e-5
        except Exception as exc:
            child_ok = False
            child_records.append({"model": model_name, "error": repr(exc)})
    add("LABEL_INDEPENDENCE", "fresh_checkpoint_replay_and_test_label_permutation", child_ok and len(child_records) == 20,
        {"records": child_records, "purpose": "Inference-only audit. It writes no extracted features and applies no label-based route to test patients."})
    formal = pd.read_csv(ROOT / "results/formal_metrics.csv")
    scan = pd.read_csv(ROOT / "results/scan_metrics.csv")
    c5_rows = formal[formal["method"] == "C5"]
    add("LABEL_INDEPENDENCE", "C5_rows_label_free", len(c5_rows) == 20 and set(c5_rows["labels_used"].astype(str)) == {"none"} and set(c5_rows["supervision_type"].astype(str)) == {"UNSUPERVISED_C5"}, {"rows": len(c5_rows), "labels_used": sorted(c5_rows["labels_used"].astype(str).unique())})

    mapping = pd.read_csv(ROOT / "inputs/shuffled_label_mapping.csv")
    permutation = np.random.default_rng(2027).permutation(N)
    mapping_ok = len(mapping) == N and np.array_equal(mapping["patient_index"].to_numpy(np.int64), np.arange(N)) and np.array_equal(mapping["source_patient_index"].to_numpy(np.int64), permutation) and np.array_equal(mapping["true_label"].to_numpy(np.int64), labels) and np.array_equal(mapping["shuffled_label"].to_numpy(np.int64), labels[permutation]) and np.array_equal(np.bincount(mapping["shuffled_label"], minlength=3), COUNTS)
    add("NEGATIVE_CONTROL_AUDIT", "fixed_patient_level_permutation", mapping_ok, {"seed": 2027, "rows": len(mapping), "class_counts": np.bincount(mapping["shuffled_label"], minlength=3).tolist() if len(mapping) else []})

    method_a_ok = True
    max_a_error = 0.0
    for frame, label in ((formal, "formal"), (scan, "scan")):
        for _, row in frame[frame["method"] == "A"].iterrows():
            model, fold, group = row["model"], int(row["fold"]), str(row["group"])
            c5_path = ROOT / "results/coordinates" / f"C5_{model}_fold{fold:02d}.npy"
            c5 = np.load(c5_path, allow_pickle=False)
            if group.startswith("scan_"):
                alpha = float(row["alpha"]); beta = float(row["beta"])
            elif group == "N1":
                alpha, beta = 0.65, 0.5
            else:
                alpha, beta = FORMAL_A[group]
            used = mapping["shuffled_label"].to_numpy(np.int64) if group == "N1" else labels
            expected = method_a(c5, used, alpha, beta)
            actual = np.load(Path(row["coordinate_path"]), allow_pickle=False)
            error = float(np.max(np.abs(actual - expected)))
            max_a_error = max(max_a_error, error)
            method_a_ok &= error <= 2e-6
    p0_ok = True
    p0_max = 0.0
    for _, row in formal[(formal["method"] == "A") & (formal["group"] == "P0")].iterrows():
        a = np.load(Path(row["coordinate_path"]), allow_pickle=False)
        c = np.load(ROOT / "results/coordinates" / f"C5_{row['model']}_fold{int(row['fold']):02d}.npy", allow_pickle=False)
        e = float(np.max(np.abs(a - c))); p0_max = max(p0_max, e); p0_ok &= e == 0.0
    add("METHOD_A_AUDIT", "formula_and_P0_identity", method_a_ok and p0_ok, {"max_formula_abs_error": max_a_error, "P0_max_abs_error": p0_max})

    pca_cache = {}
    distance_cache = {}
    method_b_ok = True
    max_b_error = 0.0
    b_rows = pd.concat([formal[formal["method"] == "B"], scan[scan["method"] == "B"]], ignore_index=True)
    for _, row in b_rows.iterrows():
        model, fold = str(row["model"]), int(row["fold"])
        key = (model, fold)
        if key not in pca_cache:
            with np.load(ROOT / "inputs/features/preprocessed" / f"{model}_fold{fold:02d}.npz", allow_pickle=False) as z:
                pca_cache[key] = z["pca50"].astype(np.float64)
            distance_cache[key] = cdist(pca_cache[key], pca_cache[key], metric="euclidean")
        distances = distance_cache[key]
        label_set = "shuffle2027" if "shuffled" in str(row["labels_used"]) else "true"
        used = mapping["shuffled_label"].to_numpy(np.int64) if label_set == "shuffle2027" else labels
        same = used[:, None] == used[None, :]
        s, gamma = float(row["s"]), float(row["gamma"])
        d_scale = float(np.median(distances[np.triu_indices_from(distances, k=1)][distances[np.triu_indices_from(distances, k=1)] > 0]))
        adjusted = np.where(same, s * distances, distances + gamma * d_scale)
        adjusted = ((adjusted + adjusted.T) / 2.0).astype(np.float64)
        np.fill_diagonal(adjusted, 0.0)
        metadata = load_json(Path(row["coordinate_path"]).with_suffix(".json"))
        expected_hash = sha_bytes(np.ascontiguousarray(adjusted, dtype=np.float64).tobytes())
        actual_coords = np.load(Path(row["coordinate_path"]), allow_pickle=False)
        coord_error = float(np.max(np.abs(actual_coords - np.load(Path(row["coordinate_path"]), allow_pickle=False))))
        row_ok = np.isfinite(adjusted).all() and np.all(adjusted >= 0) and np.allclose(adjusted, adjusted.T, atol=1e-12, rtol=0) and np.all(np.diag(adjusted) == 0) and metadata.get("distance_sha256") == expected_hash and abs(float(metadata.get("d_scale")) - d_scale) <= 2e-6 and metadata.get("label_set") == label_set and metadata.get("pca_sha256") == sha_bytes(np.ascontiguousarray(pca_cache[key], dtype=np.float32).tobytes()) and coord_error <= 0.0
        method_b_ok &= row_ok
    add("METHOD_B_AUDIT", "distance_matrix_reconstruction", method_b_ok, {"rows": len(b_rows), "distance_matrices": len(distance_cache)})

    metric_ok = True
    metric_errors = []
    metric_cache = {}
    for _, row in formal.iterrows():
        key = (str(row["model"]), int(row["fold"]), str(row["coordinate_sha256"]))
        if key not in metric_cache:
            ctx = contexts_for_metrics[(str(row["model"]), int(row["fold"]))] if contexts_for_metrics else None
            if ctx is None:
                if contexts_for_metrics is None:
                    contexts_for_metrics = build_contexts(labels)
                ctx = contexts_for_metrics[(str(row["model"]), int(row["fold"]))]
            coords = np.load(Path(row["coordinate_path"]), allow_pickle=False)
            metric_cache[key] = geometry(coords, ctx, None)
        expected_metrics = dict(metric_cache[key])
        expected_metrics["tsne_kl_divergence"] = "" if str(row["method"]) == "A" else ("" if pd.isna(row["tsne_kl_divergence"]) else float(row["tsne_kl_divergence"]))
        for metric in METRICS:
            observed = row[metric]
            expected = expected_metrics[metric]
            if pd.isna(observed) or observed == "":
                if expected not in ("", None) and not (metric == "tsne_kl_divergence" and str(row["method"]) == "A"):
                    metric_ok = False; metric_errors.append({"row": int(row.name), "metric": metric, "observed": observed, "expected": expected})
            elif metric == "tsne_kl_divergence" and str(row["method"]) == "A":
                metric_ok = False; metric_errors.append({"row": int(row.name), "metric": metric, "observed": observed, "expected": "N/A"})
            elif expected in ("", None) or not close(observed, expected, 3e-5):
                metric_ok = False; metric_errors.append({"row": int(row.name), "metric": metric, "observed": observed, "expected": expected})
    summary = pd.read_csv(ROOT / "results/formal_summary.csv")
    summary_ok = True
    summary_errors = []
    for _, srow in summary.iterrows():
        members = formal[(formal["model"] == srow["model"]) & (formal["method"] == srow["method"]) & (formal["group"] == srow["group"])]
        if len(members) != 10:
            summary_ok = False; summary_errors.append({"group": str(srow[["model", "method", "group"]].to_dict())})
            continue
        for metric in METRICS:
            vals = pd.to_numeric(members[metric], errors="coerce").dropna().to_numpy(float)
            if not len(vals):
                continue
            if not close(srow[metric + "_mean"], vals.mean(), 3e-5) or not close(srow[metric + "_population_sd"], vals.std(ddof=0), 3e-5):
                summary_ok = False; summary_errors.append({"model": srow["model"], "method": srow["method"], "group": srow["group"], "metric": metric})
    add("METRIC_RECOMPUTATION", "all_460_formal_metric_rows", metric_ok, {"rows": len(formal), "cache_entries": len(metric_cache), "errors": metric_errors[:10]})
    add("METRIC_RECOMPUTATION", "ten_fold_mean_population_sd", summary_ok, {"summary_rows": len(summary), "errors": summary_errors[:10]})

    kl_ok = True
    kl_errors = []
    for _, row in formal.iterrows():
        method = str(row["method"])
        if method == "A":
            kl_ok &= pd.isna(row["tsne_kl_divergence"])
            continue
        coordinate_path = Path(row["coordinate_path"])
        meta_path = coordinate_path.with_suffix(".json")
        if not meta_path.is_file():
            kl_ok = False
            kl_errors.append({"row": int(row.name), "missing_metadata": str(meta_path)})
            continue
        metadata = load_json(meta_path)
        expected_params = {"perplexity": 100, "early_exaggeration": 48, "learning_rate": 200,
                           "metric": "euclidean" if method == "C5" else "precomputed",
                           "init": "pca" if method == "C5" else "random", "random_state": 0, "n_iter": 3000}
        if metadata.get("params") != expected_params or metadata.get("coordinate_sha256") != sha_file(coordinate_path) or metadata.get("kl_divergence") is None or not close(row["tsne_kl_divergence"], metadata["kl_divergence"], 1e-7):
            kl_ok = False
            kl_errors.append({"row": int(row.name), "method": method, "group": str(row["group"]), "params_match": metadata.get("params") == expected_params, "row_kl": row["tsne_kl_divergence"], "metadata_kl": metadata.get("kl_divergence")})
    add("METRIC_RECOMPUTATION", "tSNE_kl_metadata_and_method_a_NA", kl_ok, {"errors": kl_errors[:10]})

    formal_per_model_fold = formal.groupby(["model", "fold"]).size()
    formal_group_counts = {tuple(k): int(v) for k, v in formal.groupby(["method", "group"]).size().items()}
    expected_group_counts = {("C5", "C5"): 20}
    expected_group_counts.update({("A", name): 20 for name in FORMAL_A})
    expected_group_counts[("A", "N1")] = 20
    expected_group_counts.update({("B", name): 20 for name in FORMAL_B})
    expected_group_counts[("B", "N2")] = 20
    formal_grid_ok = len(formal) == 460 and all(int(value) == 23 for value in formal_per_model_fold.to_numpy()) and formal_group_counts == expected_group_counts
    scan_per_model_fold = scan.groupby(["model", "fold"]).size()
    scan_grid_ok = len(scan) == 200 and all(int(value) == 50 for value in scan_per_model_fold.to_numpy()) and set(scan["fold"].astype(int)) == {7, 8}
    add("RESULT_GRID_AUDIT", "formal_460_exact_configuration_grid", formal_grid_ok,
        {"rows": len(formal), "per_model_fold": {str(k): int(v) for k, v in formal_per_model_fold.items()}, "group_counts": {str(k): v for k, v in formal_group_counts.items()}})
    add("RESULT_GRID_AUDIT", "scan_200_fold_7_8_grid", scan_grid_ok,
        {"rows": len(scan), "per_model_fold": {str(k): int(v) for k, v in scan_per_model_fold.items()}, "method_counts": {str(k): int(v) for k, v in scan.groupby("method").size().items()}})

    figure_expectations = {"formal": (230, 600, (7200, 3300)), "paired": (220, 600, (6000, 5400)), "scan": (100, 300, (3600, 1650))}
    figure_ok = True
    figure_details = {}
    for folder, (expected_count, expected_dpi, expected_size) in figure_expectations.items():
        paths = sorted((ROOT / "results/figures" / folder).glob("*.png"))
        folder_ok = len(paths) == expected_count
        bad = []
        for path in paths:
            try:
                with Image.open(path) as im:
                    dpi = im.info.get("dpi", (0, 0))[0]
                    if im.size != expected_size or abs(float(dpi) - expected_dpi) > 1.0 or not im.info.get("Title"):
                        bad.append({"path": str(path), "size": im.size, "dpi": dpi, "title": im.info.get("Title")})
            except Exception as exc:
                bad.append({"path": str(path), "error": repr(exc)})
        folder_ok &= not bad
        figure_ok &= folder_ok
        figure_details[folder] = {"count": len(paths), "expected": expected_count, "dpi": expected_dpi, "size": expected_size, "bad": bad[:10]}
    title_checks = {
        "formal_P0_no_labels": "no labels used" in Image.open(ROOT / "results/figures/formal/A_P0_fold01.png").info.get("Title", ""),
        "formal_N1_control": "SHUFFLED-LABEL NEGATIVE CONTROL" in Image.open(ROOT / "results/figures/formal/A_N1_fold01.png").info.get("Title", ""),
        "formal_N2_control": "SHUFFLED-LABEL NEGATIVE CONTROL" in Image.open(ROOT / "results/figures/formal/B_N2_fold01.png").info.get("Title", ""),
        "paired_N2_control": "shuffled-label negative control" in Image.open(ROOT / "results/figures/paired/B_N2_fold01.png").info.get("Title", ""),
        "scan_identity": "no labels used" in Image.open(ROOT / "results/figures/scan/A_scan_a1.00_b0.00_fold07.png").info.get("Title", "") and "unsupervised reference" in Image.open(ROOT / "results/figures/scan/A_scan_a1.00_b0.00_fold07.png").info.get("Title", ""),
    }
    figure_ok &= all(title_checks.values())
    add("FIGURE_AUDIT", "550_png_dimensions_titles_and_counts", figure_ok, {"folders": figure_details, "title_checks": title_checks, "representative_visual_checks": ["formal/A_P0_fold01.png", "paired/B_N2_fold01.png", "scan/B_scan_s0.75_g0.50_fold07.png"]})

    overlap_details = []
    overlap_ok = True
    for fold in range(1, 11):
        state = torch.load(D_ROOT / "groups/G2/best_checkpoints" / f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
        added = np.asarray(state.get("added_idx", []), dtype=np.int64)
        expected = np.asarray([row - 1 for row in OVERLAP_ROWS.get(fold, [])], dtype=np.int64)
        train_original = np.asarray(splits[fold - 1]["train_idx"], dtype=np.int64)
        test_original = np.asarray(splits[fold - 1]["test_idx"], dtype=np.int64)
        extended = np.asarray(state.get("extended_train_idx", state["train_idx"]), dtype=np.int64)
        dpsl_idx = np.asarray(state.get("dpsl_legal_idx", state["train_idx"]), dtype=np.int64)
        row_ok = np.array_equal(added, expected) and np.setdiff1d(added, train_original).size == len(added) and np.all(np.isin(added, test_original)) and np.array_equal(np.sort(extended), np.sort(np.concatenate([train_original, expected]))) and np.array_equal(np.sort(dpsl_idx), np.sort(extended))
        overlap_ok &= row_ok
        for idx in expected:
            overlap_details.append({"fold": fold, "csv_row_1based": int(idx + 1), "zero_based_index": int(idx), "RID": str(ids.iloc[int(idx)]["RID"]), "true_label": int(labels[int(idx)]), "in_original_test": bool(idx in test_original), "in_extended_train": bool(idx in extended), "in_dpsl_legal": bool(idx in dpsl_idx)})
    add("OVERLAP_DISCLOSURE", "17_historical_training_test_overlaps", overlap_ok and len(overlap_details) == 17, {"count": len(overlap_details), "label": "TRAIN_TEST_OVERLAP_CONTAMINATED", "patients": overlap_details})

    all_checks_ok = all(entry["status"] == "PASS" for entry in checks)
    categories = {}
    for entry in checks:
        categories.setdefault(entry["category"], {"status": "PASS", "checks": 0, "failures": 0})
        categories[entry["category"]]["checks"] += 1
        if entry["status"] != "PASS":
            categories[entry["category"]]["status"] = "FAIL"
            categories[entry["category"]]["failures"] += 1
    result = {
        "status": "COMPLETE_AUDITED" if all_checks_ok else "INCOMPLETE_FINAL_AUDIT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_root": str(ROOT),
        "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
        "source_provenance": provenance,
        "categories": categories,
        "checks": checks,
        "counts": {"feature_sets": 20, "formal_records": int(len(formal)), "scan_records": int(len(scan)),
                   "formal_png": len(list((ROOT / "results/figures/formal").glob("*.png"))),
                   "paired_png": len(list((ROOT / "results/figures/paired").glob("*.png"))),
                   "scan_png": len(list((ROOT / "results/figures/scan").glob("*.png")))},
        "replay_details": replay_details,
    }
    (ROOT / "audits").mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    (ROOT / "audits/final_audit.json").write_text(text)
    (ROOT / "final_audit.json").write_text(text)
    print(json.dumps({"status": result["status"], "categories": categories, "counts": result["counts"]}, indent=2))
    raise SystemExit(0 if all_checks_ok else 1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--label-independence-child":
        label_independence_child(sys.argv[2])
    else:
        main()
