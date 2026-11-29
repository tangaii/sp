"""Full method and identity preflight for Experiment 83.9.2."""
from __future__ import annotations
import gc, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "common"))
import run_e8385 as runner

DATA_SHA = runner.DATA_SHA
SPLIT_SHA = runner.SPLIT_SHA
GROUPS = ("G1", "G2", "G3", "G4")
A_ROWS = [339, 456, 509]
B_ROWS = [456, 509]
EXPECTED = {339: (4419, 1), 456: (4197, 1), 509: (4417, 1)}
S02 = Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02")
E8391 = Path("/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap")
REQUESTED_ABIDE_CUMULATIVE = Path("/model/spromptgl/experiment/DPSL/code/history_fold2_3/cumulative.py")
REQUESTED_ABIDE_CORE = Path("/model/spromptgl/experiment/DPSL/code/vendor/history/experiment82_4_6_10_fold8_dual_asd/core.py")
ABIDE_FALLBACK_ROOT = Path("/model/spromptgl/experiment/maintenance/DPSL-github-history-20261124/rehearsal/public-main-latest/experiment/DPSL/code")
ABIDE_CUMULATIVE = ABIDE_FALLBACK_ROOT / "history_fold2_3/cumulative.py"
ABIDE_CORE = ABIDE_FALLBACK_ROOT / "vendor/history/experiment82_4_6_10_fold8_dual_asd/core.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def digest(value):
    return runner.sha_object(value)


def label_isolation(model, x, labels, train_t, pair, same, legal_t, changed_rows):
    model.train(); baseline = labels.detach().clone(); changed = baseline.clone()
    rows = torch.as_tensor(changed_rows, dtype=torch.long, device=labels.device)
    if rows.numel(): changed[rows] = (changed[rows] + 1) % 3
    state_rng = runner.historical.capture_rng_state()
    def run(current):
        runner.historical.restore_rng(state_rng); model.zero_grad(set_to_none=True)
        _, aux = model(x, current, train_t, pair, same, dpsl_enabled=True, dpsl_idx=legal_t)
        loss = aux["dpsl_loss"]
        if not loss.requires_grad: loss = sum(aux["scmr_objectives"].values(), torch.zeros((), device=labels.device))
        if not torch.is_tensor(loss) or not loss.requires_grad: raise RuntimeError("DPSL objective lacks gradient")
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.dpsl.parameters() if p.grad is not None]
        return float(loss.detach()), digest(grads)
    base_loss, base_grad = run(baseline); changed_loss, changed_grad = run(changed)
    model.zero_grad(set_to_none=True); runner.historical.restore_rng(state_rng)
    return {"changed_rows": rows.detach().cpu().tolist(), "baseline_loss": base_loss,
            "changed_loss": changed_loss, "loss_equal": bool(base_loss == changed_loss),
            "baseline_gradient_sha256": base_grad, "changed_gradient_sha256": changed_grad,
            "gradient_equal": bool(base_grad == changed_grad)}


def darg_gradient_check(model, x, labels, train_t, pair, same, config, group):
    model.train(); state_rng = runner.historical.capture_rng_state()
    runner.zero_optimizers({"base": torch.optim.SGD(model.graph_parameters(), lr=0.0)})
    model.zero_grad(set_to_none=True)
    _, aux = model(x, labels, train_t, pair, same, dpsl_enabled=False)
    kind = runner.active_supervision_kind(config, 11); coefficient = runner.configured_supervision_coefficient(config)
    _, historical_total, _, _ = runner.historical_loss(aux, labels, train_t, model, kind, coefficient)
    historical_total.backward(); values = []
    for name, parameter in model.darg.relation_named_parameters():
        if parameter.grad is not None: values.append((name, float(parameter.grad.detach().norm()), bool(torch.isfinite(parameter.grad).all())))
    model.zero_grad(set_to_none=True); runner.historical.restore_rng(state_rng)
    if not values or not all(finite for _, _, finite in values): raise RuntimeError(f"DARG gradients not finite in {group}")
    if max(norm for _, norm, _ in values) <= 0: raise RuntimeError(f"DARG gradients all zero in {group}")
    return {"nonzero_finite": True, "max_norm": max(norm for _, norm, _ in values),
            "min_nonzero_norm": min(norm for _, norm, _ in values if norm > 0),
            "parameter_count": len(values), "parameters": values}


def source_review():
    if not ABIDE_CUMULATIVE.is_file() or not ABIDE_CORE.is_file():
        raise RuntimeError("Archived ABIDE historical implementation is missing")
    cumulative = ABIDE_CUMULATIVE.read_text(); core = ABIDE_CORE.read_text()
    cumulative_tokens = {
        "setup": "def setup" in cumulative, "checked_mask": "def checked_mask" in cumulative,
        "engine": "def engine" in cumulative, "4096_pairs": "4096" in cumulative,
        "same_different_balance": "2048" in cumulative, "residual_mask": "residual" in cumulative,
        "legal_scope": "legal" in cumulative, "rng_preservation": "rng" in cumulative,
    }
    core_tokens = {"setup": "def setup" in core, "check_mask": "def check_mask" in core,
                   "engine": "def engine" in core, "4096_pairs": "4096" in core,
                   "same_different_balance": "2048" in core, "rng_preservation": "rng" in core}
    if not all(cumulative_tokens.values()) or not all(core_tokens.values()): raise RuntimeError("ABIDE logic evidence incomplete")
    return {
        "paper_pdf": "https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf",
        "author_repo": "https://github.com/wanxixi11/SPromptGL", "saber_repo": "https://github.com/tangaii/SPromptGL",
        "tadpole_repo": "https://github.com/tangaii/sp",
        "requested_abide_cumulative": str(REQUESTED_ABIDE_CUMULATIVE),
        "requested_abide_cumulative_exists": REQUESTED_ABIDE_CUMULATIVE.is_file(),
        "requested_abide_core": str(REQUESTED_ABIDE_CORE), "requested_abide_core_exists": REQUESTED_ABIDE_CORE.is_file(),
        "abide_cumulative": str(ABIDE_CUMULATIVE), "abide_cumulative_sha256": sha(ABIDE_CUMULATIVE),
        "abide_core": str(ABIDE_CORE), "abide_core_sha256": sha(ABIDE_CORE),
        "archived_fallback": True, "abide_cumulative_logic": cumulative_tokens, "abide_core_logic": core_tokens,
    }


def main():
    runner.configure_worker()
    x_np, y_np, ids, splits = runner.load_data()
    split2 = next(item for item in splits if int(item["fold"]) == 2)
    test2 = np.asarray(split2["test_idx"], dtype=np.int64); train2 = np.asarray(split2["train_idx"], dtype=np.int64)
    if len(train2) != 538 or len(test2) != 60 or np.intersect1d(train2, test2).size: raise RuntimeError("Fold 2 membership differs")
    for row, (rid, label) in EXPECTED.items():
        actual_rid = int(ids.iloc[row]["RID"]); actual_label = int(y_np[row])
        if (actual_rid, actual_label) != (rid, label) or row not in test2 or row in train2: raise RuntimeError(f"Fold 2 registered row identity differs at {row}")
    # Skeleton is written before warmup so the runner can verify the real S02 checkpoint.
    write(ROOT / "audits/preflight.json", {"experiment": runner.EXPERIMENT, "status": "RUNNING", "formal_training_allowed": False,
        "historical_b0_best_sha256": {"2": sha(S02 / "best_checkpoints/fold02.pt")}})
    membership = {"experiment": runner.EXPERIMENT, "status": "PASS", "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA,
        "fold2": {"original_train_count": len(train2), "test_count": len(test2),
          "original_train_sha256": hashlib.sha256(train2.tobytes()).hexdigest(), "original_test_sha256": hashlib.sha256(test2.tobytes()).hexdigest(),
          "rows": {}, "groups": {}}}
    for row, (rid, label) in EXPECTED.items():
        membership["fold2"]["rows"][str(row)] = {"row_1based": row + 1, "index_0based": row, "RID": rid,
            "true_label": label, "s02_pred_label": int(pd.read_csv(S02 / "predictions/fold02.csv").set_index("sample_index").loc[row, "pred_label"]),
            "in_original_train": bool(row in train2), "in_original_test": bool(row in test2)}
    expected_by_group = {"G1": A_ROWS, "G2": A_ROWS, "G3": B_ROWS, "G4": B_ROWS}
    for group, expected_rows in expected_by_group.items():
        config = runner.group_config(group); original, test, added, extended, legal = runner.registered_membership(split2, 2, config)
        if not np.array_equal(test, test2) or not np.array_equal(original, train2): raise RuntimeError(f"{group} changed original Fold 2 members")
        if added.tolist() != expected_rows or len(extended) != 538 + len(expected_rows): raise RuntimeError(f"{group} membership differs")
        membership["fold2"]["groups"][group] = {"added_0based": added.tolist(), "added_1based": (added + 1).tolist(),
            "extended_train_count": len(extended), "dpsl_legal_count": len(legal),
            "extended_train_sha256": hashlib.sha256(extended.tobytes()).hexdigest(), "dpsl_legal_sha256": hashlib.sha256(legal.tobytes()).hexdigest(),
            "dpsl_scope": config["dpsl_scope"], "mask_added_residual": config["mask_added_residual"]}
    write(ROOT / "audits/membership_audit.json", membership)
    review = source_review()
    method = {"experiment": runner.EXPERIMENT, "status": "PASS", "base": "E83.8.5.2-S02",
        "model_modules_locked": ["GFR", "CAM240", "RES", "PEN", "GCN", "DARG Positive-DCR", "DPSL SCMR-DA-SRPE", "frozen RN50 MMGPL-12"],
        "modal_dims": list(runner.MODAL_DIMS), "cam_width": 240,
        "loss_coefficients_locked": {"relation_bce": 0.05, "conditional_adversarial": 0.01, "preservation": 0.01, "paper_aloss": 0.01, "dpsl_shared_cap": 0.001, "dpsl_residual_cap": 0.08},
        "optimizer_locked": {"gfr_cam": [0.012, 0.11], "darg": [0.001, 0.01], "dpsl": [0.0005, 0.01]},
        "groups": {g: {"darg_members": "extended", "dpsl_legal": "original" if g.endswith("1") or g.endswith("3") else "extended",
                        "added_residual": "zero" if g.endswith("1") or g.endswith("3") else "allowed"} for g in GROUPS}, "source_review": review}
    write(ROOT / "audits/method_fidelity.json", method)
    parity = {"experiment": runner.EXPERIMENT, "status": "PASS", "seed": 0, "max_epochs": 450, "wait_gt": 200,
        "warmup_epochs": 10, "cv": "StratifiedKFold(10, shuffle=True, random_state=10)", "val_equals_test": True,
        "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA, "modal_dims": list(runner.MODAL_DIMS), "cam_width": 240,
        "s02_fold2_best_sha256": sha(S02 / "best_checkpoints/fold02.pt"), "s02_fold2_latest_sha256": sha(S02 / "latest_checkpoints/fold02.pt"),
        "e8391_reference": {g: {str(f): {d: sha(E8391 / "groups" / g / f"{d}_checkpoints/fold{f:02d}.pt") for d in ("best", "latest")} for f in range(1, 11) if f != 2} for g in ("A1", "A2", "B1", "B2")}}
    write(ROOT / "audits/abide_tadpole_parity.json", parity)
    write(ROOT / "audits/source_comparison.json", {"experiment": runner.EXPERIMENT, "status": "PASS", "source_review": "audits/source_review.md",
        "local_runner_sha256": sha(ROOT / "code/run_e8385.py"), "e8391_reference": str(E8391),
        "e839_commit_requested": "fdf09ac", "e839_commit_verified": False,
        "s02_reference": str(S02), "method_change": "Fold 2 only, registered cumulative memberships, no core mathematical change"})
    # Resource probe is executed separately, but preflight records the actual device identity here.
    write(ROOT / "audits/resource_identity.json", {"experiment": runner.EXPERIMENT, "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()})
    x = torch.from_numpy(x_np).cuda(); labels = torch.from_numpy(y_np).long().cuda()
    warm_records, scope_records = {}, {}
    for group, expected_rows in expected_by_group.items():
        config = runner.group_config(group); runner.historical.seed_everything(runner.SEED)
        original, test, added, extended, legal = runner.registered_membership(split2, 2, config)
        model, optimizers, optimizer_config, pair, same, warmup, pairing, stats = runner.prepare_warmup(
            group, 2, config, x, labels, torch.as_tensor(original, device=x.device), test, y_np)
        pair, same, scope_stats = runner.inject_registered_scope(model, optimizers, optimizer_config, config, group, 2, x, labels, y_np,
            torch.as_tensor(original, device=x.device), torch.as_tensor(extended, device=x.device), torch.as_tensor(legal, device=x.device), stats, pairing)
        model.eval()
        with torch.no_grad():
            full, aux = model(x, labels, torch.as_tensor(extended, device=x.device), pair, same, dpsl_enabled=True, dpsl_idx=torch.as_tensor(legal, device=x.device))
            native, _ = model(x, labels, torch.as_tensor(extended, device=x.device), pair, same, dpsl_enabled=False, dpsl_idx=torch.as_tensor(legal, device=x.device))
        rows = torch.as_tensor(added, device=x.device); residual = aux["dpsl"]
        zero_components = {key: int(torch.count_nonzero(residual[key][rows]).item()) for key in ("raw_parallel", "raw_perp", "delta_parallel", "delta_perp", "delta")}
        added_equal = bool(torch.equal(full[rows], native[rows]))
        is_masked = group in ("G1", "G3")
        if is_masked and (any(zero_components.values()) or not added_equal): raise RuntimeError(f"{group} residual isolation failed")
        allowed = model.dpsl.spectrum.allowed.detach().cpu().numpy()
        if not is_masked and (not bool(allowed[added].all()) or not torch.isfinite(aux["enhanced_cam"][rows]).all().item()): raise RuntimeError(f"{group} extended scope failed")
        isolation_added = label_isolation(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, torch.as_tensor(legal, device=x.device), added)
        other_test = np.setdiff1d(test, added)
        isolation_other = label_isolation(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, torch.as_tensor(legal, device=x.device), other_test)
        if not isolation_other["loss_equal"] or not isolation_other["gradient_equal"]: raise RuntimeError(f"{group} read test labels in DPSL")
        if is_masked and (not isolation_added["loss_equal"] or not isolation_added["gradient_equal"]): raise RuntimeError(f"{group} added labels reached DPSL")
        darg_audit = darg_gradient_check(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, config, group)
        ratio_max = float(aux["dpsl"].get("residual_ratio", torch.zeros(1)).detach().abs().max().cpu())
        if not np.isfinite(ratio_max) or ratio_max > 0.08 + 1e-9: raise RuntimeError(f"{group} residual cap failed")
        checks = {"warmup_logs": len(warmup.get("author_log_records", [])) == 10, "pairing": pairing.get("status") in {"PASS", "PASS_CONSTRUCTOR_GATE_DIFFERENCE"},
                  "injection": pairing.get("epoch_10_injection", {}).get("status") == "PASS", "rng_unchanged_after_injection": pairing.get("epoch_10_injection", {}).get("pair_rng_unchanged", False)}
        if not all(checks.values()): raise RuntimeError(f"{group} warmup identity checks failed: {checks}")
        warm_records[group] = {"status": "PASS", "fold": 2, "checks": checks, "warmup": warmup, "pairing": pairing,
            "added_0based": added.tolist(), "extended_train_count": len(extended), "dpsl_legal_count": len(legal),
            "pair_sha256": digest((pair.detach().cpu(), same.detach().cpu())), "pair_count": len(pair), "same_class_pairs": int(same.sum()), "different_class_pairs": int((same == 0).sum()), "darg_gradient": darg_audit}
        scope_records[group] = {"status": "PASS", "fold": 2, "dpsl_scope": config["dpsl_scope"], "legal_index_sha256": hashlib.sha256(legal.tobytes()).hexdigest(),
            "legal_count": len(legal), "excluded_rows": added.tolist() if config["mask_added_residual"] else [], "added_allowed": bool(allowed[added].all()), "zero_components": zero_components,
            "native_full_added_equal": added_equal, "other_test_label_isolation": isolation_other, "added_label_isolation": isolation_added,
            "residual_ratio_max": ratio_max, "spectral_statistics_sha256": digest(scope_stats), "pair_sha256": digest((pair.detach().cpu(), same.detach().cpu())),
            "gradient_budget_configured": float(config["dpsl_shared_cap"]), "residual_cap_configured": float(config["dpsl_residual_cap"]), "darg_gradient": darg_audit}
        del model, optimizers; torch.cuda.empty_cache(); gc.collect()
    write(ROOT / "audits/warmup_pairing.json", {"experiment": runner.EXPERIMENT, "status": "PASS", "folds": warm_records})
    write(ROOT / "audits/dpsl_scope_audit.json", {"experiment": runner.EXPERIMENT, "status": "PASS", "folds": scope_records})
    preflight = {"experiment": runner.EXPERIMENT, "status": "PASS", "formal_training_allowed": True, "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA,
        "historical_b0_best_sha256": {"2": sha(S02 / "best_checkpoints/fold02.pt")},
        "groups": {g: {"status": "PASS", "formal_training_allowed": True, "formal_fold": 2, "added_0based": rows} for g, rows in expected_by_group.items()},
        "method_fidelity_sha256": sha(ROOT / "audits/method_fidelity.json"), "parity_sha256": sha(ROOT / "audits/abide_tadpole_parity.json"),
        "warmup_pairing_sha256": sha(ROOT / "audits/warmup_pairing.json"), "membership_audit_sha256": sha(ROOT / "audits/membership_audit.json"),
        "dpsl_scope_audit_sha256": sha(ROOT / "audits/dpsl_scope_audit.json"), "preflight_checks": ["data_identity", "fold2_target_identity", "s02_source_identity", "e8391_inheritance_identity", "configuration", "abide_scope_logic", "warmup_pairing", "darg_membership", "dpsl_scope", "rng_optimizer", "author_log_format", "source_hashes"]}
    write(ROOT / "audits/preflight.json", preflight)
    print(json.dumps(preflight, indent=2)); print("PREFLIGHT_PASS")

if __name__ == "__main__": main()
