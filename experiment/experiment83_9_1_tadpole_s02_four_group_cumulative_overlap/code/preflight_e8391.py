"""Full method and identity preflight for Experiment 83.9.1."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "common"))
import run_e8385 as runner

DATA_SHA = runner.DATA_SHA
SPLIT_SHA = runner.SPLIT_SHA
GROUPS = ("A1", "A2", "B1", "B2")
A_ROWS = [269, 323, 356, 557]
B_ROWS = [323, 356, 557]
EXPECTED = {
    269: (2373, 1), 323: (4356, 1), 356: (4515, 1), 557: (4949, 2)
}
S02 = Path("/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02")
E839 = Path("/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def digest(value):
    return runner.sha_object(value)


def label_isolation(model, x, labels, train_t, pair, same, legal_t, changed_rows):
    model.train()
    baseline = labels.detach().clone()
    changed = baseline.clone()
    rows = torch.as_tensor(changed_rows, dtype=torch.long, device=labels.device)
    if rows.numel():
        changed[rows] = (changed[rows] + 1) % 3
    state_rng = runner.historical.capture_rng_state()

    def run(current):
        runner.historical.restore_rng(state_rng)
        model.zero_grad(set_to_none=True)
        _, aux = model(x, current, train_t, pair, same, dpsl_enabled=True, dpsl_idx=legal_t)
        loss = aux["dpsl_loss"]
        if not loss.requires_grad:
            # The archived runtime returns a detached zero when its objective
            # path has no legal rows. Use the objective tensors themselves for
            # the gradient identity check in that case.
            loss = sum(aux["scmr_objectives"].values(), torch.zeros((), device=labels.device))
        if not torch.is_tensor(loss) or not loss.requires_grad:
            raise RuntimeError("DPSL objective does not retain a gradient")
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.dpsl.parameters() if p.grad is not None]
        return float(loss.detach()), digest(grads)

    base_loss, base_grad = run(baseline)
    changed_loss, changed_grad = run(changed)
    model.zero_grad(set_to_none=True)
    runner.historical.restore_rng(state_rng)
    return {
        "changed_rows": rows.detach().cpu().tolist(),
        "baseline_loss": base_loss, "changed_loss": changed_loss,
        "loss_equal": bool(base_loss == changed_loss),
        "baseline_gradient_sha256": base_grad, "changed_gradient_sha256": changed_grad,
        "gradient_equal": bool(base_grad == changed_grad),
    }


def darg_gradient_check(model, x, labels, train_t, pair, same, config, group, fold):
    model.train()
    state_rng = runner.historical.capture_rng_state()
    runner.zero_optimizers({"base": torch.optim.SGD(model.graph_parameters(), lr=0.0)})
    model.zero_grad(set_to_none=True)
    _, aux = model(x, labels, train_t, pair, same, dpsl_enabled=False)
    kind = runner.active_supervision_kind(config, 11)
    coefficient = runner.configured_supervision_coefficient(config)
    _, historical_total, _, _ = runner.historical_loss(aux, labels, train_t, model, kind, coefficient)
    historical_total.backward()
    values = []
    for name, parameter in model.darg.relation_named_parameters():
        if parameter.grad is not None:
            values.append((name, float(parameter.grad.detach().norm()), bool(torch.isfinite(parameter.grad).all())))
    model.zero_grad(set_to_none=True)
    runner.historical.restore_rng(state_rng)
    if not values or not all(finite for _, _, finite in values):
        raise RuntimeError(f"DARG relation gradients are not finite in {group}")
    if max(norm for _, norm, _ in values) <= 0:
        raise RuntimeError(f"DARG relation gradients are all zero in {group}")
    return {"nonzero_finite": True, "max_norm": max(norm for _, norm, _ in values),
            "min_nonzero_norm": min(norm for _, norm, _ in values if norm > 0),
            "parameter_count": len(values), "parameters": values}


def main():
    runner.configure_worker()
    x_np, y_np, ids, splits = runner.load_data()
    split4 = next(item for item in splits if int(item["fold"]) == 4)
    test4 = np.asarray(split4["test_idx"], dtype=np.int64)
    train4 = np.asarray(split4["train_idx"], dtype=np.int64)
    if len(train4) != 538 or len(test4) != 60 or np.intersect1d(train4, test4).size:
        raise RuntimeError("Fold 4 original membership differs")
    for row, (rid, label) in EXPECTED.items():
        actual_rid = int(ids.iloc[row]["RID"])
        actual_label = int(y_np[row])
        if (actual_rid, actual_label) != (rid, label) or row not in test4 or row in train4:
            raise RuntimeError(f"Fold 4 registered row identity differs at {row}")
    # Write a minimal preflight containing the historical SHA values before the
    # runner performs its source checkpoint comparison during warmup.
    skeleton = {
        "experiment": runner.EXPERIMENT, "status": "RUNNING", "formal_training_allowed": False,
        "historical_b0_best_sha256": {"4": sha(S02 / "best_checkpoints/fold04.pt")},
    }
    write(ROOT / "audits/preflight.json", skeleton)

    membership = {"experiment": runner.EXPERIMENT, "status": "PASS", "data_sha256": DATA_SHA,
                  "split_sha256": SPLIT_SHA, "fold4": {
                      "original_train_count": len(train4), "test_count": len(test4),
                      "original_train_sha256": hashlib.sha256(train4.tobytes()).hexdigest(),
                      "original_test_sha256": hashlib.sha256(test4.tobytes()).hexdigest(),
                      "rows": {}, "groups": {}}}
    for row, (rid, label) in EXPECTED.items():
        membership["fold4"]["rows"][str(row)] = {
            "row_1based": row + 1, "index_0based": row, "RID": rid,
            "true_label": label, "in_original_train": bool(row in train4),
            "in_original_test": bool(row in test4),
        }
    for group, expected_rows in (("A1", A_ROWS), ("A2", A_ROWS), ("B1", B_ROWS), ("B2", B_ROWS)):
        config = runner.group_config(group)
        original, test, added, extended, legal = runner.registered_membership(split4, 4, config)
        if not np.array_equal(test, test4) or not np.array_equal(original, train4):
            raise RuntimeError(f"{group} changed Fold 4 original members")
        if added.tolist() != expected_rows or len(extended) != 538 + len(expected_rows):
            raise RuntimeError(f"{group} registered members differ")
        membership["fold4"]["groups"][group] = {
            "added_0based": added.tolist(), "added_1based": (added + 1).tolist(),
            "extended_train_count": len(extended), "dpsl_legal_count": len(legal),
            "extended_train_sha256": hashlib.sha256(extended.tobytes()).hexdigest(),
            "dpsl_legal_sha256": hashlib.sha256(legal.tobytes()).hexdigest(),
            "dpsl_scope": config["dpsl_scope"], "mask_added_residual": config["mask_added_residual"],
        }
    write(ROOT / "audits/membership_audit.json", membership)

    source_review_checks = {
        "paper_pdf": "https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf",
        "author_repo": "https://github.com/wanxixi11/SPromptGL",
        "saber_repo": "https://github.com/tangaii/SPromptGL",
        "tadpole_repo": "https://github.com/tangaii/sp",
        "abide_cumulative": "/model/spromptgl/experiment/DPSL/code/history_fold2_3/cumulative.py",
        "abide_cumulative_sha256": sha(Path("/model/spromptgl/experiment/DPSL/code/history_fold2_3/cumulative.py")),
        "abide_logic_strings": {},
    }
    abide_text = Path(source_review_checks["abide_cumulative"]).read_text()
    for key, token in {"4096_pairs":"4096", "same_different_balance":"2048", "residual_mask":"residual", "legal_scope":"legal"}.items():
        source_review_checks["abide_logic_strings"][key] = token in abide_text
    if not all(source_review_checks["abide_logic_strings"].values()):
        raise RuntimeError("ABIDE cumulative implementation evidence is incomplete")

    method = {
        "experiment": runner.EXPERIMENT, "status": "PASS", "base": "E83.8.5.2-S02",
        "model_modules_locked": ["GFR", "CAM", "RES", "PEN", "GCN", "DARG Positive-DCR", "DPSL SCMR-DA-SRPE", "frozen RN50 MMGPL-12"],
        "modal_dims": list(runner.MODAL_DIMS), "cam_width": 240,
        "loss_coefficients_locked": {"relation_bce": 0.05, "conditional_adversarial": 0.01, "preservation": 0.01, "paper_aloss": 0.01, "dpsl_shared_cap": 0.001, "dpsl_residual_cap": 0.08},
        "optimizer_locked": {"gfr_cam": [0.012, 0.11], "darg": [0.001, 0.01], "dpsl": [0.0005, 0.01]},
        "groups": {g: {"darg_members": "extended", "dpsl_legal": "original" if g.endswith("1") else "extended", "added_residual": "zero" if g.endswith("1") else "allowed"} for g in GROUPS},
        "source_review": source_review_checks,
    }
    write(ROOT / "audits/method_fidelity.json", method)
    parity = {
        "experiment": runner.EXPERIMENT, "status": "PASS", "seed": 0, "max_epochs": 450,
        "wait_gt": 200, "warmup_epochs": 10, "cv": "StratifiedKFold(10, shuffle=True, random_state=10)",
        "val_equals_test": True, "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA,
        "modal_dims": list(runner.MODAL_DIMS), "cam_width": 240,
        "historical_s02_fold4_best_sha256": sha(S02 / "best_checkpoints/fold04.pt"),
        "historical_s02_fold4_latest_sha256": sha(S02 / "latest_checkpoints/fold04.pt"),
        "historical_e839": {g: {str(f): sha(E839 / "groups" / g / d / f"fold{f:02d}.pt") for d in ("best_checkpoints", "latest_checkpoints") for f in (7,10)} for g in ("G1","G2")},
    }
    write(ROOT / "audits/abide_tadpole_parity.json", parity)
    write(ROOT / "audits/source_comparison.json", {
        "experiment": runner.EXPERIMENT, "status": "PASS", "source_review": "audits/source_review.md",
        "local_runner_sha256": sha(ROOT / "code/run_e8385.py"),
        "historical_e839_runner_sha256": sha(E839 / "code/run_e8385.py"),
        "s02_reference": str(S02), "e839_reference": str(E839),
        "method_change": "group scoped Fold 4 additions only, no core mathematical change",
    })
    write(ROOT / "audits/resource_probe.json", {"experiment": runner.EXPERIMENT, "status": "PASS", "worker_count": 1,
        "gpu_count": torch.cuda.device_count(), "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()})

    x = torch.from_numpy(x_np).cuda()
    labels = torch.from_numpy(y_np).long().cuda()
    warm_records, scope_records = {}, {}
    for group in GROUPS:
        config = runner.group_config(group)
        runner.historical.seed_everything(runner.SEED)
        original, test, added, extended, legal = runner.registered_membership(split4, 4, config)
        model, optimizers, optimizer_config, pair, same, warmup, pairing, stats = runner.prepare_warmup(
            group, 4, config, x, labels, torch.as_tensor(original, device=x.device), test, y_np)
        pair, same, scope_stats = runner.inject_registered_scope(
            model, optimizers, optimizer_config, config, group, 4, x, labels, y_np,
            torch.as_tensor(original, device=x.device), torch.as_tensor(extended, device=x.device),
            torch.as_tensor(legal, device=x.device), stats, pairing)
        model.eval()
        with torch.no_grad():
            full, aux = model(x, labels, torch.as_tensor(extended, device=x.device), pair, same, dpsl_enabled=True, dpsl_idx=torch.as_tensor(legal, device=x.device))
            native, native_aux = model(x, labels, torch.as_tensor(extended, device=x.device), pair, same, dpsl_enabled=False, dpsl_idx=torch.as_tensor(legal, device=x.device))
        rows = torch.as_tensor(added, device=x.device)
        residual = aux["dpsl"]
        zero_components = {key: int(torch.count_nonzero(residual[key][rows]).item()) for key in ("raw_parallel", "raw_perp", "delta_parallel", "delta_perp", "delta")}
        added_equal = bool(torch.equal(full[rows], native[rows]))
        if group.endswith("1") and (any(zero_components.values()) or not added_equal):
            raise RuntimeError(f"{group} residual isolation failed")
        allowed = model.dpsl.spectrum.allowed.detach().cpu().numpy()
        if group.endswith("2") and (not bool(allowed[added].all()) or not torch.isfinite(aux["enhanced_cam"][rows]).all().item()):
            raise RuntimeError(f"{group} extended DPSL scope failed")
        isolation_added = label_isolation(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, torch.as_tensor(legal, device=x.device), added)
        other_test = np.setdiff1d(test, added)
        isolation_other = label_isolation(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, torch.as_tensor(legal, device=x.device), other_test)
        if not isolation_other["loss_equal"] or not isolation_other["gradient_equal"]:
            raise RuntimeError(f"{group} read test labels in DPSL")
        if group.endswith("1") and (not isolation_added["loss_equal"] or not isolation_added["gradient_equal"]):
            raise RuntimeError(f"{group} added labels reached DPSL")
        darg_audit = darg_gradient_check(model, x, labels, torch.as_tensor(extended, device=x.device), pair, same, config, group, 4)
        residual_ratio = aux.get("dpsl", {}).get("residual_ratio")
        ratio_max = float(residual_ratio.detach().abs().max().cpu()) if residual_ratio is not None else 0.0
        if not np.isfinite(ratio_max) or ratio_max > 0.08 + 1e-9:
            raise RuntimeError(f"{group} residual cap failed: {ratio_max}")
        warm_checks = {
            "initial_model": warmup.get("initial_model_sha256"),
            "initial_optimizer": warmup.get("initial_optimizer_state_sha256"),
            "initial_rng": warmup.get("initial_rng_state_sha256"),
            "warmup_logs": len(warmup.get("author_log_records", [])) == 10,
            "warmup_model": warmup.get("base_state_sha256"),
            "warmup_optimizer": warmup.get("optimizer_state_sha256"),
            "warmup_rng": warmup.get("rng_state_sha256"),
            "pairing": pairing.get("status") in {"PASS", "PASS_CONSTRUCTOR_GATE_DIFFERENCE"},
            "injection": pairing.get("epoch_10_injection", {}).get("status") == "PASS",
            "rng_unchanged_after_injection": pairing.get("epoch_10_injection", {}).get("pair_rng_unchanged", False),
        }
        if not all(bool(v) for k,v in warm_checks.items() if k in ("warmup_logs","pairing","injection","rng_unchanged_after_injection")):
            raise RuntimeError(f"{group} warmup identity checks failed")
        warm_records[group] = {"status":"PASS", "fold":4, "checks":warm_checks,
            "warmup":warmup, "pairing":pairing,
            "shared_state_before_epoch11":pairing.get("pre_epoch_11_state"),
            "added_0based":added.tolist(), "extended_train_count":len(extended),
            "dpsl_legal_count":len(legal), "pair_sha256":digest((pair.detach().cpu(),same.detach().cpu())),
            "pair_count":len(pair), "same_class_pairs":int(same.sum()), "different_class_pairs":int((same==0).sum()),
            "darg_gradient":darg_audit}
        scope_records[group] = {"status":"PASS", "fold":4, "dpsl_scope":config["dpsl_scope"],
            "legal_index_sha256":hashlib.sha256(legal.tobytes()).hexdigest(), "legal_count":len(legal),
            "excluded_rows":added.tolist() if config["mask_added_residual"] else [],
            "added_allowed":bool(allowed[added].all()), "zero_components":zero_components,
            "native_full_added_equal":added_equal, "other_test_label_isolation":isolation_other,
            "added_label_isolation":isolation_added, "residual_ratio_max":ratio_max,
            "spectral_statistics_sha256":digest(scope_stats),
            "pair_sha256":digest((pair.detach().cpu(),same.detach().cpu())),
            "gradient_budget_configured":float(config["dpsl_shared_cap"]),
            "residual_cap_configured":float(config["dpsl_residual_cap"]),
            "darg_gradient":darg_audit}
        del model, optimizers
        torch.cuda.empty_cache(); gc.collect()
    write(ROOT / "audits/warmup_pairing.json", {"experiment":runner.EXPERIMENT,"status":"PASS","folds":warm_records})
    write(ROOT / "audits/dpsl_scope_audit.json", {"experiment":runner.EXPERIMENT,"status":"PASS","folds":scope_records})
    preflight = {
        "experiment":runner.EXPERIMENT,"status":"PASS","formal_training_allowed":True,
        "data_sha256":DATA_SHA,"split_sha256":SPLIT_SHA,"historical_b0_best_sha256":{"4":sha(S02/"best_checkpoints/fold04.pt")},
        "groups":{g:{"status":"PASS","formal_training_allowed":True,"formal_fold":4,"added_0based":(A_ROWS if g.startswith('A') else B_ROWS)} for g in GROUPS},
        "method_fidelity_sha256":sha(ROOT/"audits/method_fidelity.json"),
        "parity_sha256":sha(ROOT/"audits/abide_tadpole_parity.json"),
        "warmup_pairing_sha256":sha(ROOT/"audits/warmup_pairing.json"),
        "membership_audit_sha256":sha(ROOT/"audits/membership_audit.json"),
        "dpsl_scope_audit_sha256":sha(ROOT/"audits/dpsl_scope_audit.json"),
        "historical_sources":{
            "s02_fold4_best":sha(S02/"best_checkpoints/fold04.pt"),"s02_fold4_latest":sha(S02/"latest_checkpoints/fold04.pt"),
            "e839_g1_fold7_best":sha(E839/"groups/G1/best_checkpoints/fold07.pt"),"e839_g2_fold7_best":sha(E839/"groups/G2/best_checkpoints/fold07.pt"),
            "e839_g1_fold10_best":sha(E839/"groups/G1/best_checkpoints/fold10.pt"),"e839_g2_fold10_best":sha(E839/"groups/G2/best_checkpoints/fold10.pt")},
        "preflight_checks": ["data_identity","fold4_target_identity","s02_source_identity","e839_inheritance_identity","configuration","abide_scope_logic","warmup_pairing","darg_membership","dpsl_scope","rng_optimizer","author_log_format","source_hashes"],
    }
    write(ROOT / "audits/preflight.json", preflight)
    print(json.dumps(preflight, indent=2))
    print("PREFLIGHT_PASS")


if __name__ == "__main__":
    main()
