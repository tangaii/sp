"""Preflight audit for the E83.9.4 TADPOLE margin-alignment repair."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "common"))
from fidelity_model import OutputLayer
from jsl_tadpole import (
    JSL, aligned_candidate_gain, class_balanced_masked, fixed_logits,
    split_jacobian, top_two_head_jacobian, top_two_margin, top_two_route,
    true_class_margin, jsl_loss,
)
from run_e8393 import (
    build_base, fold_indices, load_data, merged_config, prepared_path,
    seed_everything, sha_object,
)


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.detach().reshape(-1).double()
    right = right.detach().reshape(-1).double()
    denom = left.norm() * right.norm()
    if float(denom) == 0.0:
        return 0.0
    return float(torch.dot(left, right) / denom)


def safe_grad(value: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    if not value.requires_grad:
        return torch.zeros_like(variable)
    return torch.autograd.grad(value, variable, retain_graph=True)[0]


def margin_components(native: torch.Tensor, candidate: torch.Tensor,
                      labels: torch.Tensor, old: bool):
    top1, top2 = top_two_route(native)
    native_pair = top_two_margin(native, top1, top2)
    candidate_pair = top_two_margin(candidate, top1, top2)
    native_true = true_class_margin(native, labels)
    candidate_true = true_class_margin(candidate, labels)
    wrong = native.argmax(dim=1) != labels
    if old:
        gain = candidate_pair - native_pair
    else:
        gain = torch.where(wrong, candidate_true - native_true,
                           candidate_pair - native_pair)
    wrong_loss = class_balanced_masked(
        F.softplus(-gain / 0.5), labels, wrong)
    return gain, wrong, wrong_loss, native_pair, candidate_pair, native_true, candidate_true


def fixed_case_audit():
    cases = [
        ("true_MCI_native_NC", [3.0, 2.0, 1.0], [2.8, 3.0, 1.0], 1),
        ("true_AD_native_MCI", [1.0, 3.0, 2.0], [1.0, 2.5, 3.0], 2),
        ("true_NC_native_AD", [1.0, 0.0, 2.0], [2.5, 0.0, 1.5], 0),
        ("native_correct", [3.0, 2.0, 1.0], [3.1, 2.2, 1.0], 0),
    ]
    records = []
    old_conflicts = 0
    new_conflicts = 0
    old_finite = 0
    new_finite = 0
    for name, native_values, candidate_values, label in cases:
        native = torch.tensor([native_values], dtype=torch.float64)
        labels = torch.tensor([label], dtype=torch.long)
        candidate_old = torch.tensor([candidate_values], dtype=torch.float64, requires_grad=True)
        candidate_new = candidate_old.detach().clone().requires_grad_(True)
        ce_old = F.cross_entropy(candidate_old, labels)
        ce_new = F.cross_entropy(candidate_new, labels)
        old_gain, wrong, old_loss, npair, opair, ntrue, otrue = margin_components(
            native, candidate_old, labels, old=True)
        new_gain, new_wrong, new_loss, _, _, _, _ = margin_components(
            native, candidate_new, labels, old=False)
        old_grad = safe_grad(old_loss, candidate_old)
        new_grad = safe_grad(new_loss, candidate_new)
        old_ce_grad = torch.autograd.grad(ce_old, candidate_old, retain_graph=True)[0]
        new_ce_grad = torch.autograd.grad(ce_new, candidate_new)[0]
        old_cos = cosine(old_grad, old_ce_grad)
        new_cos = cosine(new_grad, new_ce_grad)
        old_conflicts += int(old_cos < 0)
        new_conflicts += int(new_cos < 0)
        old_finite += int(torch.isfinite(old_loss) and torch.isfinite(old_grad).all())
        new_finite += int(torch.isfinite(new_loss) and torch.isfinite(new_grad).all())
        records.append({
            "case": name, "label": label,
            "native_argmax": int(native.argmax()),
            "wrong_mask": bool(wrong.item()),
            "old_loss": float(old_loss), "new_loss": float(new_loss),
            "old_gain": float(old_gain), "new_gain": float(new_gain),
            "native_true_margin": float(ntrue), "candidate_true_margin": float(otrue),
            "native_top2_margin": float(npair), "candidate_top2_margin": float(opair),
            "old_gradient": old_grad.detach().tolist(),
            "new_gradient": new_grad.detach().tolist(),
            "true_ce_gradient": new_ce_grad.detach().tolist(),
            "old_ce_cosine": old_cos, "new_ce_cosine": new_cos,
            "old_conflict": old_cos < 0, "new_conflict": new_cos < 0,
            "old_finite": bool(torch.isfinite(old_loss) and torch.isfinite(old_grad).all()),
            "new_finite": bool(torch.isfinite(new_loss) and torch.isfinite(new_grad).all()),
        })
    return {
        "cases": records,
        "old_gradient_conflicts": old_conflicts,
        "new_gradient_conflicts": new_conflicts,
        "old_finite_cases": old_finite,
        "new_finite_cases": new_finite,
        "status": "PASS" if old_finite == 4 and new_finite == 4 else "FAIL",
    }


def jsl_mechanism_audit():
    torch.manual_seed(83094)
    head = OutputLayer(240, 40, 3, dropout=0.0).eval()
    cam = torch.randn(4, 240, dtype=torch.float32)
    basis = torch.linalg.qr(torch.randn(240, 16), mode="reduced").Q.double()
    spectrum = {
        "basis": basis, "center": torch.zeros(240, dtype=torch.float64),
        "variance": torch.ones(16, dtype=torch.float64),
    }
    allowed = torch.ones(4, dtype=torch.bool)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        module = JSL(spectrum, allowed).eval()
    outputs = {}
    details_full = None
    with torch.enable_grad():
        for intervention in ("full", "residual_off", "spectral_only", "complement_only"):
            enhanced, details = module(cam, head, intervention=intervention)
            outputs[intervention] = fixed_logits(head, enhanced).detach()
            if intervention == "full":
                details_full = details
    native = fixed_logits(head, cam).detach()
    _, reference_jac = top_two_head_jacobian(head, cam, *top_two_route(native))
    _, parallel, perp = split_jacobian(reference_jac, basis.to(reference_jac))
    eps = 1e-4
    fd = torch.zeros_like(reference_jac)
    top1, top2 = top_two_route(native)
    for row in range(cam.shape[0]):
        for col in range(8):
            plus = cam[row].detach().clone(); minus = cam[row].detach().clone()
            plus[col] += eps; minus[col] -= eps
            p = top_two_margin(fixed_logits(head, plus[None]), top1[row:row+1], top2[row:row+1])[0]
            m = top_two_margin(fixed_logits(head, minus[None]), top1[row:row+1], top2[row:row+1])[0]
            fd[row, col] = (p - m) / (2 * eps)
    jac_error = float((fd[:, :8] - reference_jac[:, :8]).abs().max())
    ratio = details_full["ratio"].detach()
    jsl_labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    legal = torch.arange(4, dtype=torch.long)
    total, diag = jsl_loss(head, cam, cam + details_full["delta"], details_full, jsl_labels, legal)
    return {
        "status": "PASS" if torch.isfinite(total) and jac_error < 5e-3 and float(ratio.max()) <= 0.0800001 else "FAIL",
        "loss_finite": bool(torch.isfinite(total)), "loss": float(total.detach()),
        "jacobian_finite": bool(torch.isfinite(reference_jac).all()),
        "jacobian_finite_difference_max_abs_first_8_coordinates": jac_error,
        "spectral_energy": float(parallel.square().sum()),
        "complement_energy": float(perp.square().sum()),
        "spectral_energy_fraction": float(parallel.square().sum() / reference_jac.square().sum().clamp_min(1e-12)),
        "complement_energy_fraction": float(perp.square().sum() / reference_jac.square().sum().clamp_min(1e-12)),
        "interventions_finite": {key: bool(torch.isfinite(value).all()) for key, value in outputs.items()},
        "residual_ratio_max": float(ratio.max()), "residual_ratio_mean": float(ratio.mean()),
        "residual_cap": 0.08, "residual_cap_pass": bool(float(ratio.max()) <= 0.0800001),
        "diagnostics": diag,
    }


def fold1_real_audit():
    x_np, y_np, ids, splits = load_data()
    prepared_path_value = prepared_path("A2", 1)
    if not prepared_path_value.is_file():
        return {"status": "PENDING", "reason": "A2 fold1 prepared payload absent"}
    prepared = torch.load(prepared_path_value, map_location="cpu", weights_only=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = merged_config("A2")
    model, optimizers, _ = build_base(config, 1, device)
    model.load_state_dict(prepared["model"], strict=True)
    model.eval()
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y_np, dtype=torch.long, device=device)
    extended = torch.as_tensor(prepared["train_idx_extended"], dtype=torch.long, device=device)
    pair = prepared["relation_pairs"].to(device); same = prepared["relation_targets"].to(device)
    with torch.enable_grad():
        _, aux = model(x, labels, extended, pair, same, dpsl_enabled=False)
        spectrum = {key: value.to(device) for key, value in prepared["spectrum"].items()}
        allowed = torch.as_tensor(prepared["jsl_added_residual_mask"], dtype=torch.bool, device=device)
        module = JSL(spectrum, allowed).to(device)
        module.load_state_dict(prepared["jsl"], strict=True)
        enhanced, details = module(aux["cam"], model.cam.Outputlayer, intervention="full")
        native = fixed_logits(model.cam.Outputlayer, aux["cam"])
        full = fixed_logits(model.cam.Outputlayer, enhanced)
    original = torch.as_tensor(prepared["train_idx_original"], dtype=torch.long, device=device)
    native_original = native.index_select(0, original).detach()
    full_original = full.index_select(0, original).detach()
    y_original = labels.index_select(0, original)
    wrong = native_original.argmax(dim=1) != y_original
    if not bool(wrong.any()):
        return {"status": "PASS", "original_train_count": int(original.numel()), "native_wrong_count": 0,
                "old_new_conflict_ratio": 0.0, "message": "No native-error original-train patients in fold 1"}
    old_grad_cos = []; new_grad_cos = []; changed = 0; old_conflicts = 0; new_conflicts = 0
    wrong_indices = original[wrong].detach().cpu().tolist()
    for i in range(len(wrong_indices)):
        native_i = native_original[i:i+1]
        full_old = full_original[i:i+1].clone().requires_grad_(True)
        full_new = full_original[i:i+1].clone().requires_grad_(True)
        y_i = y_original[i:i+1]
        _, _, old_loss, *_ = margin_components(native_i, full_old, y_i, old=True)
        _, _, new_loss, *_ = margin_components(native_i, full_new, y_i, old=False)
        oldg = safe_grad(old_loss, full_old)
        newg = safe_grad(new_loss, full_new)
        ceg = torch.autograd.grad(F.cross_entropy(full_new, y_i), full_new)[0]
        oc = cosine(oldg, ceg); nc = cosine(newg, ceg)
        old_grad_cos.append(oc); new_grad_cos.append(nc)
        old_conflicts += int(oc < 0); new_conflicts += int(nc < 0)
        changed += int((oc < 0) != (nc < 0) or abs(oc - nc) > 1e-12)
    return {
        "status": "PASS", "original_train_count": int(original.numel()),
        "native_wrong_count": int(wrong.sum()),
        "native_wrong_by_true_class": {str(c): int(((y_original == c) & wrong).sum()) for c in range(3)},
        "wrong_indices_0based": wrong_indices,
        "old_ce_gradient_cosine_mean": float(np.mean(old_grad_cos)),
        "new_ce_gradient_cosine_mean": float(np.mean(new_grad_cos)),
        "old_ce_gradient_conflict_count": old_conflicts,
        "new_ce_gradient_conflict_count": new_conflicts,
        "old_ce_gradient_conflict_ratio": float(old_conflicts / len(old_grad_cos)),
        "new_ce_gradient_conflict_ratio": float(new_conflicts / len(new_grad_cos)),
        "direction_changed_count": changed,
        "direction_changed_ratio": float(changed / len(old_grad_cos)),
        "all_gradients_finite": bool(np.isfinite(old_grad_cos).all() and np.isfinite(new_grad_cos).all()),
    }


def main():
    fixed = fixed_case_audit()
    mechanism = jsl_mechanism_audit()
    real = fold1_real_audit()
    payload = {
        "experiment": "Experiment 83.9.4",
        "status": "PASS" if fixed["status"] == "PASS" and mechanism["status"] == "PASS" and real["status"] == "PASS" else "FAIL",
        "definition": {
            "wrong_mask": "native_argmax != y",
            "wrong_gain": "true_class_margin(candidate,y)-true_class_margin(native,y)",
            "right_gain": "top_two_margin(candidate,native_route)-top_two_margin(native,native_route)",
            "temperature": 0.5, "margin_gain_coefficient": 0.002,
            "spectral_candidate_coefficient": 0.00025,
            "complement_candidate_coefficient": 0.00025,
        },
        "fixed_tensor": fixed,
        "integrated_jsl": mechanism,
        "fold1_original_train": real,
    }
    (ROOT / "audits/jsl_margin_alignment_audit.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
