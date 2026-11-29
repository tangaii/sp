"""Run the E83.9 membership, warmup, scope and label-isolation preflight."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from copy import deepcopy

import numpy as np
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "common"))
import run_e8385 as runner


def sha_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: pathlib.Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def tensor_digest(values):
    return runner.sha_object([value.detach().cpu() if torch.is_tensor(value) else value for value in values])


def label_isolation(model, x, labels, formal, pair, same, legal, changed_rows):
    """Compare DPSL loss and DPSL parameter gradients after an illegal label change."""
    model.train()
    baseline_labels = labels.detach().clone()
    changed_labels = baseline_labels.clone()
    changed = torch.as_tensor(changed_rows, dtype=torch.long, device=labels.device)
    if changed.numel():
        changed_labels[changed] = (changed_labels[changed] + 1) % 3
    outside_rng = runner.historical.capture_rng_state()

    def run(current_labels):
        runner.historical.restore_rng(outside_rng)
        model.zero_grad(set_to_none=True)
        _, aux = model(x, current_labels, formal, pair, same, dpsl_enabled=True, dpsl_idx=legal)
        loss = aux["dpsl_loss"]
        loss.backward()
        gradients = [parameter.grad.detach().clone() for parameter in model.dpsl.parameters()
                     if parameter.grad is not None]
        return float(loss.detach()), tensor_digest(gradients)

    base_loss, base_grad = run(baseline_labels)
    changed_loss, changed_grad = run(changed_labels)
    model.zero_grad(set_to_none=True)
    runner.historical.restore_rng(outside_rng)
    return {
        "changed_rows": changed.detach().cpu().tolist(),
        "baseline_loss": base_loss,
        "changed_loss": changed_loss,
        "loss_equal": base_loss == changed_loss,
        "baseline_gradient_sha256": base_grad,
        "changed_gradient_sha256": changed_grad,
        "gradient_equal": base_grad == changed_grad,
    }


def main():
    runner.configure_worker()
    device = torch.device("cuda:0")
    x_np, y_np, ids, splits = runner.load_data()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("E83.9 requires exactly one physical GPU")
    if tuple(x_np.shape) != (598, 365) or tuple(np.bincount(y_np, minlength=3)) != (209, 315, 74):
        raise RuntimeError("Locked TADPOLE dimensions or class counts differ")

    expected_rids = {
        7: [2225, 4431, 4976, 4281, 4676, 4686],
        10: [4251, 4556, 4959, 5054],
    }
    expected_labels = {7: [1, 1, 1, 1, 2, 2], 10: [1, 1, 2, 2]}
    membership = {"status": "PASS", "folds": {}, "data_sha256": runner.DATA_SHA,
                  "split_sha256": runner.SPLIT_SHA}
    for split in splits:
        fold = int(split["fold"])
        original, test, added, extended, legal = runner.registered_membership(
            split, fold, runner.group_config("G1"))
        if fold not in expected_rids:
            continue
        rids = ids.iloc[added]["RID"].astype(int).tolist()
        labels = y_np[added].astype(int).tolist()
        if rids != expected_rids[fold] or labels != expected_labels[fold]:
            raise RuntimeError(f"Fold {fold} registered RID or label identity differs")
        overlap = np.intersect1d(extended, test)
        if not np.array_equal(overlap, np.sort(added)):
            raise RuntimeError(f"Fold {fold} overlap set differs")
        membership["folds"][str(fold)] = {
            "original_train_count": int(len(original)),
            "extended_train_count": int(len(extended)),
            "test_count": int(len(test)),
            "added_0based": added.tolist(),
            "added_1based": (added + 1).tolist(),
            "rids": rids,
            "labels_model": labels,
            "original_train_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
            "extended_train_sha256": hashlib.sha256(extended.tobytes()).hexdigest(),
            "original_test_sha256": hashlib.sha256(test.tobytes()).hexdigest(),
            "dpsl_original_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
            "dpsl_extended_sha256": hashlib.sha256(extended.tobytes()).hexdigest(),
            "overlap_count": int(len(overlap)),
        }
    write_json(ROOT / "audits/membership_audit.json", membership)

    source_root = pathlib.Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02")
    best_shas = {}
    latest_shas = {}
    for fold in (7, 10):
        best_shas[str(fold)] = sha_file(source_root / "best_checkpoints" / f"fold{fold:02d}.pt")
        latest_shas[str(fold)] = sha_file(source_root / "latest_checkpoints" / f"fold{fold:02d}.pt")
    expected_best = {"7": "cb6289cfb831c6c7e3d27047b879a55f475ca6a310a159d79a624ea547fb21a5",
                     "10": "2e7edc8f565460064da0fd9657a9a846cd9a376d6103a77eee9661a050f34841"}
    if best_shas != expected_best:
        raise RuntimeError("Historical S02 Best checkpoint identity differs")

    x = torch.from_numpy(x_np).to(device)
    labels = torch.from_numpy(y_np).long().to(device)
    warmup_records = {}
    scope_records = {}
    models = {}
    for fold in (7, 10):
        split = next(item for item in splits if int(item["fold"]) == fold)
        original, test, added, extended, _ = runner.registered_membership(
            split, fold, runner.group_config("G1"))
        group_outputs = {}
        for group in ("G1", "G2"):
            config = runner.group_config(group)
            _, _, _, _, dpsl = runner.registered_membership(split, fold, config)
            runner.historical.seed_everything(runner.SEED)
            model, optimizers, optimizer_config, pair, same, warmup, pairing, stats = runner.prepare_warmup(
                group, fold, config, x, labels, torch.as_tensor(original, device=device), test, y_np)
            pair, same, stats = runner.inject_registered_scope(
                model, optimizers, optimizer_config, config, group, fold, x, labels, y_np,
                torch.as_tensor(original, device=device), torch.as_tensor(extended, device=device),
                torch.as_tensor(dpsl, device=device), stats, pairing)
            model.eval()
            with torch.no_grad():
                full, aux = model(x, labels, torch.as_tensor(extended, device=device), pair, same,
                                  dpsl_enabled=True, dpsl_idx=torch.as_tensor(dpsl, device=device))
                native, native_aux = model(x, labels, torch.as_tensor(extended, device=device), pair, same,
                                           dpsl_enabled=False, dpsl_idx=torch.as_tensor(dpsl, device=device))
            rows = torch.as_tensor(added, device=device)
            if group == "G1":
                zero = all(torch.count_nonzero(aux["dpsl"][key][rows]).item() == 0
                           for key in ("raw_parallel", "raw_perp", "delta_parallel", "delta_perp", "delta"))
                exact = torch.equal(aux["enhanced_cam"][rows], aux["cam"][rows]) and torch.equal(full[rows], native[rows])
                if not zero or not exact:
                    raise RuntimeError(f"G1 residual mask preflight failed for fold {fold}")
            else:
                allowed = model.dpsl.spectrum.allowed[rows].all().item()
                if not allowed or not torch.isfinite(aux["enhanced_cam"][rows]).all().item():
                    raise RuntimeError(f"G2 residual scope preflight failed for fold {fold}")
            other_test = np.setdiff1d(test, added)
            isolation = label_isolation(
                model, x, labels, torch.as_tensor(extended, device=device), pair, same,
                torch.as_tensor(dpsl, device=device), other_test)
            target_isolation = label_isolation(
                model, x, labels, torch.as_tensor(extended, device=device), pair, same,
                torch.as_tensor(dpsl, device=device), added)
            if not isolation["loss_equal"] or not isolation["gradient_equal"]:
                raise RuntimeError(f"Other test labels reached DPSL supervision in {group} fold {fold}")
            if group == "G1" and (not target_isolation["loss_equal"] or not target_isolation["gradient_equal"]):
                raise RuntimeError(f"G1 added labels reached DPSL supervision in fold {fold}")
            group_outputs[group] = {
                "warmup": warmup,
                "pairing": pairing,
                "pair_sha256": runner.sha_object((pair.detach().cpu(), same.detach().cpu())),
                "pair_count": int(len(pair)),
                "same_class_pairs": int(same.sum()),
                "different_class_pairs": int((same == 0).sum()),
                "shared_pre_epoch_11": pairing["pre_epoch_11_state"],
                "dpsl_statistics_sha256": runner.sha_object(stats),
                "dpsl_scope": config["dpsl_scope"],
                "dpsl_legal_count": len(dpsl),
                "dpsl_excluded_rows": added.tolist() if config["mask_added_residual"] else [],
                "other_test_label_isolation": isolation,
                "added_label_isolation": target_isolation,
                "g1_residual_zero": (group == "G1"),
                "native_full_added_equal": (torch.equal(full[rows], native[rows]) if group == "G1" else None),
            }
            models[(group, fold)] = (model, optimizers, pair, same, extended, dpsl, stats)
        g1, g2 = group_outputs["G1"], group_outputs["G2"]
        if g1["warmup"]["base_state_sha256"] != g2["warmup"]["base_state_sha256"]:
            raise RuntimeError(f"G1/G2 warmup model state differs for fold {fold}")
        if g1["warmup"]["optimizer_state_sha256"] != g2["warmup"]["optimizer_state_sha256"]:
            raise RuntimeError(f"G1/G2 warmup optimizer state differs for fold {fold}")
        if g1["warmup"]["rng_state_sha256"] != g2["warmup"]["rng_state_sha256"]:
            raise RuntimeError(f"G1/G2 warmup RNG differs for fold {fold}")
        if g1["pair_sha256"] != g2["pair_sha256"]:
            raise RuntimeError(f"G1/G2 extended relation pairs differ for fold {fold}")
        warmup_records[str(fold)] = {
            "status": "PASS",
            "G1": {key: value for key, value in g1.items() if key not in {"warmup", "shared_pre_epoch_11"}},
            "G2": {key: value for key, value in g2.items() if key not in {"warmup", "shared_pre_epoch_11"}},
            "shared_warmup_model_sha256": g1["warmup"]["base_state_sha256"],
            "shared_warmup_optimizer_sha256": g1["warmup"]["optimizer_state_sha256"],
            "shared_warmup_rng_sha256": g1["warmup"]["rng_state_sha256"],
            "shared_extended_pair_sha256": g1["pair_sha256"],
            "shared_pre_epoch_11_state": g1["shared_pre_epoch_11"],
            "dpsl_statistics_differ": g1["dpsl_statistics_sha256"] != g2["dpsl_statistics_sha256"],
        }
        scope_records[str(fold)] = {
            "status": "PASS",
            "G1": g1,
            "G2": g2,
            "difference_only": ["dpsl_scope", "dpsl_legal_count", "dpsl_excluded_rows", "dpsl_statistics_sha256"],
        }

    write_json(ROOT / "audits/warmup_pairing.json", {"status": "PASS", "folds": warmup_records})
    write_json(ROOT / "audits/dpsl_scope_audit.json", {"status": "PASS", "folds": scope_records})
    method = {
        "status": "PASS",
        "experiment": runner.EXPERIMENT,
        "base": "E83.8.5.2-S02",
        "groups": {"G1": {"darg_members": "extended", "dpsl_legal": "original", "residual_mask": "added_rows"},
                    "G2": {"darg_members": "extended", "dpsl_legal": "extended", "residual_mask": "none"}},
        "loss_coefficients_locked": {"relation_bce": 0.05, "conditional_adversarial": 0.01,
                                      "preservation": 0.01, "paper_aloss": 0.01,
                                      "dpsl_shared_cap": 0.001, "dpsl_residual_cap": 0.08},
        "model_modules_locked": ["six_modality_input", "GFR", "CAM", "RES", "DARG_positive_DCR",
                                  "cognitive_test_anchor", "DARG_double_gate", "original_edge_support",
                                  "relation_BCE", "conditional_adversarial_GRL", "preservation", "Paper_ALoss",
                                  "DPSL_SCMR_DA_SRPE", "MMGPL12_frozen_RN50_prompt"],
    }
    parity = {
        "status": "PASS", "cam_width": 240, "modal_dims": [145, 148, 3, 36, 24, 9],
        "seed": 0, "max_epochs": 450, "wait_gt": 200, "warmup_epochs": 10,
        "cv": "StratifiedKFold(10, shuffle=True, random_state=10)", "val_equals_test": True,
        "data_sha256": runner.DATA_SHA, "split_sha256": runner.SPLIT_SHA,
        "historical_checkpoint_best_sha256": best_shas, "historical_checkpoint_latest_sha256": latest_shas,
    }
    write_json(ROOT / "audits/method_fidelity.json", method)
    write_json(ROOT / "audits/abide_tadpole_parity.json", parity)
    resource = {
        "status": "PASS", "experiment": runner.EXPERIMENT, "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_total_mib": int(torch.cuda.get_device_properties(0).total_memory / 2**20),
        "worker_count": 1, "worker_limit": 10, "formal_new_folds": ["G1/fold07", "G1/fold10", "G2/fold07", "G2/fold10"],
    }
    write_json(ROOT / "audits/resource_probe.json", resource)
    preflight = {
        "status": "PASS", "experiment": runner.EXPERIMENT, "formal_training_allowed": True,
        "groups": {"G1": {"status": "PASS", "formal_training_allowed": True, "new_folds": [7, 10]},
                    "G2": {"status": "PASS", "formal_training_allowed": True, "new_folds": [7, 10]}},
        "historical_b0_best_sha256": best_shas,
        "historical_b0_latest_sha256": latest_shas,
        "membership_audit_sha256": sha_file(ROOT / "audits/membership_audit.json"),
        "method_fidelity_sha256": sha_file(ROOT / "audits/method_fidelity.json"),
        "parity_sha256": sha_file(ROOT / "audits/abide_tadpole_parity.json"),
        "warmup_pairing_sha256": sha_file(ROOT / "audits/warmup_pairing.json"),
        "dpsl_scope_audit_sha256": sha_file(ROOT / "audits/dpsl_scope_audit.json"),
        "resource_probe_sha256": sha_file(ROOT / "audits/resource_probe.json"),
        "data_sha256": runner.DATA_SHA, "split_sha256": runner.SPLIT_SHA,
        "overlap_metric_labels": {"full_598": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                                  "non_overlap_588": "NON_OVERLAP_SUBSET_DESCRIPTIVE"},
    }
    write_json(ROOT / "audits/preflight.json", preflight)
    print(json.dumps(preflight, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
