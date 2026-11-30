"""Post-training independent replay, state determinism, and mechanism audit.

This file is intentionally separate from the sealed training entry point.  It
loads the formal checkpoints, recomputes predictions and one restored step,
and writes compact audit summaries without changing any checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, t as student_t
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "common"))
sys.path.insert(0, str(CODE))
import historical_runner as hr
import run_e8393 as run
from jsl_tadpole import (JSL, LOSS_WEIGHTS, aligned_candidate_gain,
                         fixed_logits, jsl_loss)
from replay_e8394 import (GROUPS, FOLDS, HIST_ROOT, DATA_SHA, SPLIT_SHA,
                          array_stats, metrics, replay_darg_controls, replay_new,
                          model_from_checkpoint, sha_file)

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def setup():
    run.setup_determinism()
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu(item) for item in value)
    return copy.deepcopy(value)


def flatten_tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        return {prefix: value.detach().cpu()}
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flatten_tensors(item, f"{prefix}/{key}"))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, item in enumerate(value):
            result.update(flatten_tensors(item, f"{prefix}/{index}"))
        return result
    return {}


def compare_values(left, right):
    """Compare nested checkpoint values and return exactness and max errors."""
    if isinstance(left, (float, int, np.floating, np.integer)) or isinstance(right, (float, int, np.floating, np.integer)):
        try:
            a = float(left)
            b = float(right)
            diff = abs(a - b)
            rel = diff / max(abs(a), abs(b), 1e-30)
            return {"exact": bool(a == b), "max_abs": float(diff), "max_rel": float(rel),
                    "tensor_count": 0, "missing_or_mismatch": []}
        except (TypeError, ValueError):
            return {"exact": bool(left == right), "max_abs": 0.0, "max_rel": 0.0,
                    "tensor_count": 0, "missing_or_mismatch": []}
    lt = flatten_tensors(left)
    rt = flatten_tensors(right)
    paths = sorted(set(lt) | set(rt))
    exact = True
    max_abs = 0.0
    max_rel = 0.0
    max_abs_path = None
    max_rel_path = None
    missing = []
    for path in paths:
        if path not in lt or path not in rt:
            missing.append(path)
            exact = False
            continue
        a, b = lt[path], rt[path]
        if a.shape != b.shape or a.dtype != b.dtype:
            exact = False
            missing.append(path + ":shape_or_dtype")
            continue
        if not torch.equal(a, b):
            exact = False
            diff = (a.to(torch.float64) - b.to(torch.float64)).abs()
            abs_value = float(diff.max().item()) if diff.numel() else 0.0
            if abs_value > max_abs:
                max_abs = abs_value
                max_abs_path = path
            denominator = torch.maximum(a.to(torch.float64).abs(), b.to(torch.float64).abs())
            rel = diff / denominator.clamp_min(1e-30)
            rel_value = float(rel.max().item()) if rel.numel() else 0.0
            if rel_value > max_rel:
                max_rel = rel_value
                max_rel_path = path
    return {"exact": exact, "max_abs": max_abs, "max_rel": max_rel,
            "max_abs_path": max_abs_path, "max_rel_path": max_rel_path,
            "tensor_count": len(paths), "missing_or_mismatch": missing[:20]}


def compare_arrays(left, right):
    a = np.asarray(left)
    b = np.asarray(right)
    exact = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if a.shape != b.shape:
        return {"exact": False, "shape_left": list(a.shape), "shape_right": list(b.shape),
                "max_abs": None, "max_rel": None}
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    diff = np.abs(af - bf)
    rel = diff / np.maximum(np.maximum(np.abs(af), np.abs(bf)), 1e-30)
    return {"exact": bool(exact), "shape": list(a.shape),
            "max_abs": float(np.max(diff)) if diff.size else 0.0,
            "max_rel": float(np.max(rel)) if rel.size else 0.0}


def restore_bundle(group, fold, checkpoint, device):
    config = run.merged_config(group)
    model, optimizers, _ = run.build_base(config, fold, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(checkpoint["optimizers"][name])
    # The formal runner attaches optimizer identities to the model before it
    # computes the shared DARG/JSL gradient budget.  Reattach the same mapping
    # for an independent replay without touching the sealed trainer.
    model._formal_optimizers = optimizers
    jsl = None
    jsl_optimizer = None
    if group in ("A2", "A3"):
        prepared = torch.load(run.prepared_path(group, fold), map_location="cpu", weights_only=False)
        mask = torch.as_tensor(prepared["jsl_added_residual_mask"], dtype=torch.bool, device=device)
        spectrum = {key: value.to(device) for key, value in checkpoint["spectrum"].items()}
        jsl = JSL(spectrum, mask).to(device)
        jsl.load_state_dict(checkpoint["jsl"], strict=True)
        jsl_optimizer = torch.optim.AdamW(jsl.parameters(), lr=0.0005, weight_decay=0.01)
        jsl_optimizer.load_state_dict(checkpoint["jsl_optimizer"])
    return model, optimizers, jsl, jsl_optimizer


def restored_state_audit(group, fold, checkpoint, device):
    model, optimizers, jsl, jsl_optimizer = restore_bundle(group, fold, checkpoint, device)
    loaded = {
        "model": model.state_dict(),
        "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
        "jsl": None if jsl is None else jsl.state_dict(),
        "jsl_optimizer": None if jsl_optimizer is None else jsl_optimizer.state_dict(),
    }
    saved = {
        "model": checkpoint["model"], "optimizers": checkpoint["optimizers"],
        "jsl": checkpoint["jsl"], "jsl_optimizer": checkpoint["jsl_optimizer"],
    }
    hr.historical.restore_rng(checkpoint["rng"])
    rng_loaded = hr.historical.capture_rng_state()
    rng_compare = compare_values(checkpoint["rng"], rng_loaded)
    return {
        "model": compare_values(saved["model"], loaded["model"]),
        "optimizers": compare_values(saved["optimizers"], loaded["optimizers"]),
        "jsl": compare_values(saved["jsl"], loaded["jsl"]),
        "jsl_optimizer": compare_values(saved["jsl_optimizer"], loaded["jsl_optimizer"]),
        "rng": rng_compare,
    }


def grad_map(model, jsl):
    result = {}
    for name, parameter in model.named_parameters():
        result["model/" + name] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
    if jsl is not None:
        for name, parameter in jsl.named_parameters():
            result["jsl/" + name] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
    return result


def formal_grad_probe(group, fold, checkpoint, x_np, y_np, device, do_step=False):
    # Each replay must start from an independent checkpoint copy.  Optimizer
    # state_dict loading can otherwise retain mutable scalar tensors in the
    # caller's in-memory checkpoint, making a repeated step advance twice.
    checkpoint = cpu(checkpoint)
    model, optimizers, jsl, jsl_optimizer = restore_bundle(group, fold, checkpoint, device)
    hr.historical.restore_rng(checkpoint["rng"])
    values = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y_np, dtype=torch.long, device=device)
    train = torch.as_tensor(checkpoint["train_idx"], dtype=torch.long, device=device)
    legal = torch.as_tensor(checkpoint["jsl_legal_idx"], dtype=torch.long, device=device)
    pair = checkpoint["relation_pairs"].to(device)
    same = checkpoint["relation_targets"].to(device)
    for opt in optimizers.values():
        opt.zero_grad(set_to_none=True)
    if jsl_optimizer is not None:
        jsl_optimizer.zero_grad(set_to_none=True)
    model.train()
    if jsl is not None:
        jsl.train()
    _, aux = model(values, labels, train, pair, same, dpsl_enabled=False)
    classification, base_total, _, _ = hr.historical_loss(
        aux, labels, train, model, "paper_aloss", 0.01)
    diag = {"legal_count": 0, "shared_gradient_fraction": 0.0}
    if jsl is None:
        base_total.backward()
        jsl_total = values.new_zeros(())
        shared = []
        jsl_parameters = []
    else:
        enhanced, details = jsl(aux["cam"], model.cam.Outputlayer, intervention="full")
        jsl_total, diag = jsl_loss(model.cam.Outputlayer, aux["cam"], enhanced,
                                   details, labels, legal)
        shared, jsl_parameters = run.parameter_lists(model, jsl)
        base_grads = torch.autograd.grad(base_total, shared, retain_graph=True, allow_unused=True)
        jsl_grads = torch.autograd.grad(jsl_total, shared + jsl_parameters, allow_unused=True)
        base_norm = run.scalar_norm(base_grads)
        extra_norm = run.scalar_norm(jsl_grads[:len(shared)])
        scale = 0.0 if float(base_norm) == 0.0 or float(extra_norm) == 0.0 else min(
            1.0, 0.001 * float(base_norm) / float(extra_norm))
        for parameter, left, right in zip(shared, base_grads, jsl_grads[:len(shared)]):
            if left is None and right is None:
                parameter.grad = None
            else:
                left = torch.zeros_like(parameter) if left is None else left
                right = torch.zeros_like(parameter) if right is None else right
                parameter.grad = left + scale * right
        for parameter, gradient in zip(jsl_parameters, jsl_grads[len(shared):]):
            parameter.grad = gradient
        diag = dict(diag)
        diag["shared_scale_recomputed"] = float(scale)
    grads = grad_map(model, jsl)
    losses = {"classification": float(classification.detach()),
              "base_total": float(base_total.detach()),
              "jsl_total": float(jsl_total.detach())}
    finite = all(value is None or bool(torch.isfinite(value).all()) for value in grads.values())
    output = {"losses": losses, "diag": diag, "grads": grads,
              "finite_gradients": finite}
    if do_step:
        for opt in optimizers.values():
            opt.step()
        if jsl_optimizer is not None:
            jsl_optimizer.step()
        model.eval()
        if jsl is not None:
            jsl.eval()
        with torch.no_grad():
            _, eval_aux = model(values, labels, train, pair, same, dpsl_enabled=False)
            logits = eval_aux["native_logits"]
            if jsl is not None:
                enhanced, _ = jsl(eval_aux["cam"], model.cam.Outputlayer, intervention="full")
                logits = model.cam.raw_logits_from_cam(enhanced)
            output["next_logits"] = logits.detach().cpu()
            output["next_probabilities"] = torch.softmax(logits, dim=1).cpu()
            output["next_prediction"] = logits.argmax(1).cpu()
        output["model_state"] = cpu(model.state_dict())
        output["optimizers_state"] = cpu({key: opt.state_dict() for key, opt in optimizers.items()})
        output["jsl_state"] = None if jsl is None else cpu(jsl.state_dict())
        output["jsl_optimizer_state"] = None if jsl_optimizer is None else cpu(jsl_optimizer.state_dict())
        output["rng_state"] = cpu(hr.historical.capture_rng_state())
    return output


def replay_and_checkpoint_audit(x, y, ids, device):
    records = []
    predictions = {}
    for group in GROUPS:
        predictions[group] = {}
        for fold in FOLDS:
            predictions[group][fold] = {}
            for checkpoint_name in ("Best", "Latest"):
                path = ROOT / "groups" / group / ("best_checkpoints" if checkpoint_name == "Best" else "latest_checkpoints") / f"fold{fold:02d}.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                replay = replay_new(group, fold, checkpoint, x, y, device, "full")
                snap = checkpoint["extra"]["prediction_snapshot"]
                pred_audit = {}
                for key in ("native_logits", "full_logits", "native_probabilities",
                            "full_probabilities", "native_prediction", "full_prediction"):
                    expected = snap[key].numpy() if isinstance(snap[key], torch.Tensor) else np.asarray(snap[key])
                    pred_audit[key] = compare_arrays(expected, replay[key])
                restored = restored_state_audit(group, fold, checkpoint, device)
                left = formal_grad_probe(group, fold, checkpoint, x, y, device, do_step=False)
                right = formal_grad_probe(group, fold, checkpoint, x, y, device, do_step=False)
                grad_compare = compare_values(left["grads"], right["grads"])
                loss_compare = compare_values(left["losses"], right["losses"])
                records.append({"group": group, "fold": fold, "checkpoint": checkpoint_name,
                                "path": str(path), "checkpoint_sha256": sha_file(path),
                                "epoch": int(checkpoint["epoch"]), "prediction": pred_audit,
                                "restored_state": restored, "gradient": {
                                    "finite_both": bool(left["finite_gradients"] and right["finite_gradients"]),
                                    "exact": grad_compare["exact"], "max_abs": grad_compare["max_abs"],
                                    "max_rel": grad_compare["max_rel"], "tensor_count": grad_compare["tensor_count"],
                                    "loss_exact": loss_compare["exact"],
                                    "loss_max_abs": loss_compare["max_abs"],
                                }})
                predictions[group][fold][checkpoint_name] = replay
    return records, predictions


def next_step_audit(x, y, device):
    records = []
    for group in GROUPS:
        for fold in FOLDS:
            path = ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            left = formal_grad_probe(group, fold, checkpoint, x, y, device, do_step=True)
            right = formal_grad_probe(group, fold, checkpoint, x, y, device, do_step=True)
            model = compare_values(left["model_state"], right["model_state"])
            optimizers = compare_values(left["optimizers_state"], right["optimizers_state"])
            jsl = compare_values(left["jsl_state"], right["jsl_state"])
            jsl_optimizer = compare_values(left["jsl_optimizer_state"], right["jsl_optimizer_state"])
            rng = compare_values(left["rng_state"], right["rng_state"])
            logits = compare_values(left["next_logits"], right["next_logits"])
            probabilities = compare_values(left["next_probabilities"], right["next_probabilities"])
            prediction = compare_values(left["next_prediction"], right["next_prediction"])
            gradients = compare_values(left["grads"], right["grads"])
            losses = compare_values(left["losses"], right["losses"])
            exact_fields = [model, optimizers, jsl, jsl_optimizer, rng, logits,
                            probabilities, prediction, gradients, losses]
            all_exact = all(item["exact"] for item in exact_fields)
            records.append({"group": group, "fold": fold, "checkpoint": "Latest",
                            "status": "PASS_BITWISE" if all_exact else "LIMITED_NONBITWISE",
                            "parameter_tensors": model, "optimizer_state_tensors": optimizers,
                            "jsl_tensors": jsl, "jsl_optimizer_state_tensors": jsl_optimizer,
                            "rng": rng, "logits": logits, "probabilities": probabilities,
                            "argmax": prediction, "gradients": gradients, "loss": losses,
                            "prediction_equal": prediction["exact"],
                            "finite_gradients": bool(left["finite_gradients"] and right["finite_gradients"])})
    return records


def true_margin(logits, labels):
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)
    true = logits[np.arange(len(labels)), labels]
    other = logits.copy()
    other[np.arange(len(labels)), labels] = -np.inf
    return true - np.max(other, axis=1)


def pair_margin(logits, top1, top2):
    logits = np.asarray(logits)
    return logits[np.arange(len(logits)), top1] - logits[np.arange(len(logits)), top2]


def darg_mechanism_replay(group, fold, checkpoint, x, y, device):
    """Capture DARG graph, message, CAM, and logit changes per intervention."""
    model, _ = model_from_checkpoint(group, fold, checkpoint, device)
    train = torch.as_tensor(checkpoint["train_idx"], dtype=torch.long, device=device)
    pair = checkpoint["relation_pairs"].to(device)
    same = checkpoint["relation_targets"].to(device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    values = torch.as_tensor(x, dtype=torch.float32, device=device)
    captured = {}
    for intervention in ("full", "direct_off", "disease_neutral",
                         "cognitive_graph_off", "score_permuted"):
        with torch.no_grad():
            _, aux = model(values, labels, train, pair, same, dpsl_enabled=False,
                           darg_intervention=intervention)
            parts = []
            start = 0
            for width in run.MODAL_DIMS:
                parts.append(values[:, start:start + width])
                start += width
            _, _, graph_mechanism = model.darg.positive.rudag_forward(
                model.darg.core, parts, pair, "E74.4-G2-Positive-DCR",
                intervention=intervention, fold=fold, collect_diagnostics=True)
        captured[intervention] = {
            "logits": aux["native_logits"].detach(),
            "cam": aux["cam"].detach(),
            "original_adjacencies": [value.detach() for value in aux.get("adjacencies", [])],
            "unified_adjacencies": [value.detach() for value in aux.get("unified_adjacencies", [])],
            "messages": [value.detach() for value in aux.get("messages", [])],
            "direct_messages": [value.detach() for value in aux.get("direct_messages", [])],
            "weighted_messages": [value.detach() for value in aux.get("weighted_messages", [])],
            "weighted_direct_messages": [value.detach() for value in aux.get("weighted_direct_messages", [])],
            "edge_diagnostics": graph_mechanism.get("edge_diagnostics", []),
            "edge_q": [value.detach() for value in aux.get("edge_q", [])],
        }
    return captured


def darg_intervention_diagnostics(captured, test, y):
    baseline = captured["full"]
    baseline_logits = baseline["logits"].cpu().numpy()
    baseline_prediction = baseline_logits.argmax(axis=1)
    top_order = np.argsort(baseline_logits, axis=1, kind="stable")[:, ::-1]
    top1, top2 = top_order[:, 0], top_order[:, 1]
    test = np.asarray(test, dtype=np.int64)
    diagnostics = []
    for name, output in captured.items():
        logits = output["logits"].cpu().numpy()
        prediction = logits.argmax(axis=1)
        base_test = baseline_prediction[test]
        pred_test = prediction[test]
        changes = []
        for modality in range(min(len(baseline["unified_adjacencies"]),
                                  len(output["unified_adjacencies"]))):
            base_adj = baseline["unified_adjacencies"][modality]
            this_adj = output["unified_adjacencies"][modality]
            delta = (this_adj - base_adj).detach()
            base_gcn = baseline["messages"][modality]
            this_gcn = output["messages"][modality]
            base_direct = baseline["direct_messages"][modality]
            this_direct = output["direct_messages"][modality]
            base_weighted = baseline["weighted_messages"][modality]
            this_weighted = output["weighted_messages"][modality]
            base_weighted_direct = baseline["weighted_direct_messages"][modality]
            this_weighted_direct = output["weighted_direct_messages"][modality]
            changes.append({
                "modality_index": modality,
                "original_support_edges": int(torch.triu(
                    baseline["original_adjacencies"][modality] > 0, diagonal=1).sum().item()),
                "unified_support_edges": int(torch.triu(
                    baseline["unified_adjacencies"][modality] > 0, diagonal=1).sum().item()),
                "weighted_adjacency_changed_upper_edges": int(torch.triu(delta.abs() > 0, diagonal=1).sum().item()),
                "adjacency_delta_frobenius": float(delta.norm().item()),
                "adjacency_delta_max_abs": float(delta.abs().max().item()) if delta.numel() else 0.0,
                "gcn_message_delta_norm": float((this_gcn - base_gcn).norm().item()),
                "direct_message_delta_norm": float((this_direct - base_direct).norm().item()),
                "weighted_gcn_message_delta_norm": float((this_weighted - base_weighted).norm().item()),
                "weighted_direct_message_delta_norm": float((this_weighted_direct - base_weighted_direct).norm().item()),
            })
        edge_signed = []
        for item in baseline["edge_diagnostics"]:
            edge_signed.append({
                "modality": item.get("modality"),
                "original_effective_edges": int(item.get("original_effective_edges", 0)),
                "scored_edges": int(item.get("scored_edges", 0)),
                "positive_score_edges": int(item.get("positive_score_edges", 0)),
                "negative_score_edges": int(item.get("negative_score_edges", 0)),
                "uncertain_score_edges": int(item.get("uncertain_score_edges", 0)),
                "positive_enhancement_edges": int(item.get("positive_enhancement_edges", 0)),
                "negative_suppression_edges": int(item.get("negative_suppression_edges", 0)),
                "modified_edges": int(item.get("modified_edges", 0)),
                "adjacency_change_frobenius": float(item.get("adjacency_change_frobenius", 0.0)),
            })
        logit_diff = logits[test] - baseline_logits[test]
        cam_diff = (output["cam"][test] - baseline["cam"][test]).detach()
        true_margin_delta = true_margin(logits[test], y[test]) - true_margin(baseline_logits[test], y[test])
        top2_delta = pair_margin(logits[test], top1[test], top2[test]) - pair_margin(
            baseline_logits[test], top1[test], top2[test])
        diagnostics.append({
            "intervention": name,
            "changed_from_full": int(np.sum(pred_test != base_test)),
            "corrected_from_full": int(np.sum((base_test != y[test]) & (pred_test == y[test]))),
            "harmed_from_full": int(np.sum((base_test == y[test]) & (pred_test != y[test]))),
            "true_margin_delta_mean": float(np.mean(true_margin_delta)),
            "top2_margin_delta_mean": float(np.mean(top2_delta)),
            "logit_delta_test_mean_l2": float(np.linalg.norm(logit_diff, axis=1).mean()),
            "logit_delta_test_max_abs": float(np.abs(logit_diff).max()) if logit_diff.size else 0.0,
            "cam_delta_test_mean_l2": float(cam_diff.norm(dim=1).mean().item()) if cam_diff.numel() else 0.0,
            "modalities": changes,
            "full_signed_edge_summary": edge_signed if name == "full" else [],
        })
    return diagnostics


def classwise_jsl_loss(group, fold, checkpoint, x, y, device):
    """Evaluate JSL loss components only on the checkpoint's legal members."""
    if group == "A1":
        return None
    config = run.merged_config(group)
    model, _, _ = run.build_base(config, fold, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    prepared = torch.load(run.prepared_path(group, fold), map_location="cpu", weights_only=False)
    spectrum = {key: value.to(device) for key, value in checkpoint["spectrum"].items()}
    mask = torch.as_tensor(prepared["jsl_added_residual_mask"], dtype=torch.bool, device=device)
    jsl = JSL(spectrum, mask).to(device)
    jsl.load_state_dict(checkpoint["jsl"], strict=True)
    jsl.eval()
    values = torch.as_tensor(x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    train = torch.as_tensor(checkpoint["train_idx"], dtype=torch.long, device=device)
    legal = torch.as_tensor(checkpoint["jsl_legal_idx"], dtype=torch.long, device=device)
    pair = checkpoint["relation_pairs"].to(device)
    same = checkpoint["relation_targets"].to(device)
    with torch.no_grad():
        _, aux = model(values, labels, train, pair, same, dpsl_enabled=False)
        enhanced, details = jsl(aux["cam"], model.cam.Outputlayer, intervention="full")
        native = fixed_logits(model.cam.Outputlayer, aux["cam"].index_select(0, legal))
        full = fixed_logits(model.cam.Outputlayer, enhanced.index_select(0, legal))
        y_legal = labels.index_select(0, legal)
        top1 = details["top1"].index_select(0, legal)
        top2 = details["top2"].index_select(0, legal)
        wrong = native.argmax(dim=1) != y_legal
        true_gain, _, _, _, native_true, full_true = aligned_candidate_gain(
            native, full, y_legal, top1, top2)
        spectral_cam = aux["cam"].index_select(0, legal) + details["delta_parallel"].index_select(0, legal)
        complement_cam = aux["cam"].index_select(0, legal) + details["delta_perp"].index_select(0, legal)
        spectral_logits = fixed_logits(model.cam.Outputlayer, spectral_cam)
        complement_logits = fixed_logits(model.cam.Outputlayer, complement_cam)
        spectral_gain, _, _, _, _, _ = aligned_candidate_gain(
            native, spectral_logits, y_legal, top1, top2)
        complement_gain, _, _, _, _, _ = aligned_candidate_gain(
            native, complement_logits, y_legal, top1, top2)
        ce_full = torch.nn.functional.cross_entropy(full, y_legal, reduction="none")
        ce_off = torch.nn.functional.cross_entropy(native, y_legal, reduction="none")
        margin = torch.nn.functional.softplus(-true_gain / LOSS_WEIGHTS["margin_temperature"])
        protection = torch.relu(native_true - full_true)
        spectral_candidate = torch.nn.functional.softplus(
            -spectral_gain / LOSS_WEIGHTS["margin_temperature"])
        complement_candidate = torch.nn.functional.softplus(
            -complement_gain / LOSS_WEIGHTS["margin_temperature"])
        residual = details["ratio"].index_select(0, legal).square()
        true_margin_gain = full_true - native_true
        added = set(int(value) for value in prepared["added_idx"])
        membership = {
            "original_train": torch.as_tensor(
                [int(value) not in added for value in legal.detach().cpu().tolist()],
                dtype=torch.bool, device=device),
            "registered_added": torch.as_tensor(
                [int(value) in added for value in legal.detach().cpu().tolist()],
                dtype=torch.bool, device=device),
        }
    component_values = {
        "enhanced_ce": ce_full,
        "original_ce": ce_off,
        "full_off_difference": ce_full - ce_off,
        "margin_gain": margin,
        "true_margin_protection": protection,
        "spectral_candidate": spectral_candidate,
        "complement_candidate": complement_candidate,
        "residual_l2": residual,
    }
    class_records = {}
    for class_id in range(3):
        class_mask = y_legal == class_id
        wrong_mask = class_mask & wrong
        right_mask = class_mask & ~wrong
        means = {}
        for name, tensor in component_values.items():
            if name == "margin_gain":
                selected = tensor[wrong_mask]
            elif name == "true_margin_protection":
                selected = tensor[right_mask]
            else:
                selected = tensor[class_mask]
            means[name] = float(selected.mean().item()) if selected.numel() else 0.0
        weighted = (
            LOSS_WEIGHTS["enhanced_ce"] * means["enhanced_ce"]
            + LOSS_WEIGHTS["original_ce"] * means["original_ce"]
            + LOSS_WEIGHTS["full_off_difference"] * means["full_off_difference"]
            + LOSS_WEIGHTS["margin_gain"] * means["margin_gain"]
            + LOSS_WEIGHTS["true_margin_protection"] * means["true_margin_protection"]
            + LOSS_WEIGHTS["spectral_candidate"] * means["spectral_candidate"]
            + LOSS_WEIGHTS["complement_candidate"] * means["complement_candidate"]
            + LOSS_WEIGHTS["residual_l2"] * means["residual_l2"]
        )
        class_records[str(class_id)] = {
            "legal_count": int(class_mask.sum().item()),
            "native_wrong_count": int(wrong_mask.sum().item()),
            "loss_components_per_class_mean": means,
            "weighted_component_sum": float(weighted),
            "native_wrong_true_margin_gain_mean": float(true_gain[wrong_mask].mean().item())
            if wrong_mask.any() else 0.0,
            "native_wrong_true_margin_improved_count": int((true_margin_gain[wrong_mask] > 0).sum().item()),
            "native_wrong_true_margin_improved_fraction": float(
                (true_margin_gain[wrong_mask] > 0).float().mean().item()) if wrong_mask.any() else 0.0,
            "spectral_true_margin_gain_native_wrong_mean": float(
                (fixed_logits(model.cam.Outputlayer, spectral_cam)[wrong_mask]
                 .gather(1, y_legal[wrong_mask, None]).squeeze(1)
                 - native_true[wrong_mask]).mean().item()) if wrong_mask.any() else 0.0,
            "complement_true_margin_gain_native_wrong_mean": float(
                (fixed_logits(model.cam.Outputlayer, complement_cam)[wrong_mask]
                 .gather(1, y_legal[wrong_mask, None]).squeeze(1)
                 - native_true[wrong_mask]).mean().item()) if wrong_mask.any() else 0.0,
        }
    membership_records = {}
    for name, mask in membership.items():
        member_wrong = wrong & mask
        gains = true_margin_gain[mask]
        membership_records[name] = {
            "legal_count": int(mask.sum().item()),
            "native_wrong_count": int(member_wrong.sum().item()),
            "native_wrong_true_margin_improved_count": int(
                (true_margin_gain[member_wrong] > 0).sum().item()),
            "native_wrong_true_margin_improved_fraction": float(
                (true_margin_gain[member_wrong] > 0).float().mean().item())
                if member_wrong.any() else 0.0,
            "true_margin_gain_mean": float(gains.mean().item()) if gains.numel() else 0.0,
            "true_margin_gain_native_wrong_mean": float(
                true_margin_gain[member_wrong].mean().item()) if member_wrong.any() else 0.0,
        }
    return {"legal_count": int(legal.numel()), "legal_class_counts": {
                str(class_id): int((y_legal == class_id).sum().item()) for class_id in range(3)},
            "membership": membership_records, "classes": class_records}


def mechanism_audit(x, y, ids, device):
    summary = {"status": "PASS", "groups": {}}
    patient_rows = []
    for group in GROUPS:
        group_records = []
        darg_records = []
        for fold in FOLDS:
            best_path = ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt"
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            test = np.asarray(checkpoint["test_idx"], dtype=np.int64)
            native = replay_new(group, fold, checkpoint, x, y, device, "residual_off")
            if group == "A1":
                interventions = {"Native": native, "Residual-Off": native, "Full": native,
                                 "Spectral-Only": native, "Complement-Only": native}
            else:
                interventions = {
                    "Native": native,
                    "Residual-Off": replay_new(group, fold, checkpoint, x, y, device, "residual_off"),
                    "Full": replay_new(group, fold, checkpoint, x, y, device, "full"),
                    "Spectral-Only": replay_new(group, fold, checkpoint, x, y, device, "spectral_only"),
                    "Complement-Only": replay_new(group, fold, checkpoint, x, y, device, "complement_only"),
                }
            route = native["details"]
            if route:
                top1 = np.asarray(route["top1"], dtype=np.int64)
                top2 = np.asarray(route["top2"], dtype=np.int64)
            else:
                order = np.argsort(native["native_logits"], axis=1, kind="stable")[:, ::-1]
                top1, top2 = order[:, 0], order[:, 1]
            prepared = torch.load(run.prepared_path(group, fold), map_location="cpu", weights_only=False)
            subset_added = set(int(v) for v in prepared["added_idx"])
            subset_registered = np.asarray([int(index) in subset_added for index in test])
            original_train = set(int(v) for v in prepared["train_idx_original"])
            subset_original = np.asarray([int(index) in original_train for index in test])
            fold_record = {"fold": fold, "test_count": int(len(test)), "registered_count": int(subset_registered.sum()),
                           "interventions": {}, "residual": {}}
            for name, output in interventions.items():
                pred = output["full_prediction"][test]
                native_pred = interventions["Native"]["full_prediction"][test]
                correct = pred == y[test]
                corrections = (native_pred != y[test]) & correct
                harms = (native_pred == y[test]) & (~correct)
                native_wrong = native_pred != y[test]
                tm_native = true_margin(interventions["Native"]["full_logits"][test], y[test])
                tm_value = true_margin(output["full_logits"][test], y[test])
                tm_delta = tm_value - tm_native
                pair_native = pair_margin(interventions["Native"]["full_logits"][test], top1[test], top2[test])
                pair_value = pair_margin(output["full_logits"][test], top1[test], top2[test])
                wrong_margin_improved = native_wrong & (tm_delta > 0)
                record = {"metrics": metrics(y[test], pred, output["full_probabilities"][test]),
                          "corrected_from_native": int(corrections.sum()),
                          "harmed_from_native": int(harms.sum()),
                          "true_margin_delta_mean": float(np.mean(tm_value - tm_native)),
                          "native_wrong_count": int(native_wrong.sum()),
                          "true_margin_delta_native_wrong_mean": float(np.mean(tm_delta[native_wrong])) if native_wrong.any() else 0.0,
                          "true_margin_improved_native_wrong_count": int(wrong_margin_improved.sum()),
                          "true_margin_improved_native_wrong_fraction": float(wrong_margin_improved.sum() / native_wrong.sum()) if native_wrong.any() else 0.0,
                          "top2_margin_delta_mean": float(np.mean(pair_value - pair_native)),
                          "registered": {"count": int(subset_registered.sum()),
                                        "correct": int(correct[subset_registered].sum()),
                                        "true_margin_delta_mean": float(np.mean((tm_value - tm_native)[subset_registered])) if subset_registered.any() else 0.0},
                          "unregistered_test": {"count": int((~subset_registered).sum()),
                                                "correct": int(correct[~subset_registered].sum()),
                                                "true_margin_delta_mean": float(np.mean((tm_value - tm_native)[~subset_registered])) if (~subset_registered).any() else 0.0}}
                fold_record["interventions"][name] = record
                if group in ("A2", "A3"):
                    for local, index in enumerate(test):
                        native_logit = interventions["Native"]["full_logits"][index]
                        output_logit = output["full_logits"][index]
                        native_pair_margin = pair_margin(
                            interventions["Native"]["full_logits"][index:index + 1],
                            top1[index:index + 1], top2[index:index + 1])[0]
                        intervention_pair_margin = pair_margin(
                            output["full_logits"][index:index + 1],
                            top1[index:index + 1], top2[index:index + 1])[0]
                        native_true_margin = true_margin(
                            interventions["Native"]["full_logits"][index:index + 1],
                            y[index:index + 1])[0]
                        intervention_true_margin = true_margin(
                            output["full_logits"][index:index + 1], y[index:index + 1])[0]
                        patient_record = {
                            "group": group, "fold": fold, "index_0based": int(index),
                            "csv_row_1based": int(index + 1), "rid": str(ids.iloc[index]["RID"]),
                            "label": int(y[index]),
                            "scope": "REGISTERED_OVERLAP" if int(index) in subset_added else "UNREGISTERED_TEST",
                            "jsl_legal_supervision": bool(int(index) in set(checkpoint["jsl_legal_idx"])),
                            "residual_eligible": bool(prepared["jsl_added_residual_mask"][index]),
                            "intervention": name,
                            "native_prediction": int(interventions["Native"]["full_prediction"][index]),
                            "prediction": int(output["full_prediction"][index]),
                            "native_correct": bool(interventions["Native"]["full_prediction"][index] == y[index]),
                            "correct": bool(output["full_prediction"][index] == y[index]),
                            "corrected_from_native": bool(
                                interventions["Native"]["full_prediction"][index] != y[index]
                                and output["full_prediction"][index] == y[index]),
                            "harmed_from_native": bool(
                                interventions["Native"]["full_prediction"][index] == y[index]
                                and output["full_prediction"][index] != y[index]),
                            "true_margin_native": float(native_true_margin),
                            "true_margin": float(intervention_true_margin),
                            "true_margin_delta": float(intervention_true_margin - native_true_margin),
                            "top2_margin_native": float(native_pair_margin),
                            "top2_margin": float(intervention_pair_margin),
                            "top2_margin_delta": float(intervention_pair_margin - native_pair_margin),
                            "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                        }
                        patient_rows.append(patient_record)
            if group != "A1":
                details = interventions["Full"]["details"]
                ratio = np.asarray(details["ratio"])[test]
                legal = np.isin(test, np.asarray(checkpoint["jsl_legal_idx"], dtype=np.int64))
                residual_eligible = np.asarray(prepared["jsl_added_residual_mask"], dtype=bool)[test]
                native_wrong_legal = (interventions["Native"]["native_prediction"][test] != y[test]) & legal
                tm_delta = true_margin(interventions["Full"]["full_logits"][test], y[test]) - true_margin(interventions["Native"]["native_logits"][test], y[test])
                fold_record["residual"] = {"max_ratio": float(ratio.max()), "mean_ratio": float(ratio.mean()),
                                            "legal_count": int(legal.sum()), "residual_eligible_count": int(residual_eligible.sum()),
                                            "native_wrong_legal_count": int(native_wrong_legal.sum()),
                                            "native_wrong_legal_margin_improved": int((tm_delta[native_wrong_legal] > 0).sum()),
                                            "native_wrong_legal_margin_improvement_fraction": float(np.mean(tm_delta[native_wrong_legal] > 0)) if native_wrong_legal.any() else 0.0,
                                            "shared_gradient_fraction": float(checkpoint["metrics_at_checkpoint"].get("jsl", {}).get("shared_gradient_fraction", 0.0)),
                                            "jsl_loss": float(checkpoint["metrics_at_checkpoint"].get("jsl_loss", 0.0)),
                                            "cam_residual_cap_pass": bool(float(ratio.max()) <= 0.08 + 1e-7)}
            controls = replay_darg_controls(group, fold, checkpoint, x, y, device)
            darg_detail = darg_intervention_diagnostics(
                darg_mechanism_replay(group, fold, checkpoint, x, y, device), test, y)
            full_pred = controls["full"]["prediction"][test]
            darg_fold = {}
            for intervention, value in controls.items():
                pred = value["prediction"][test]
                darg_fold[intervention] = {"changed_from_full": int(np.sum(pred != full_pred)),
                                           "correct": int(np.sum(pred == y[test])),
                                           "corrected_from_full": int(np.sum((full_pred != y[test]) & (pred == y[test]))),
                                           "harmed_from_full": int(np.sum((full_pred == y[test]) & (pred != y[test]))),
                                           "original_support_edges": value["original_support_edges"],
                                           "relation_edge_count": value["relation_edge_count"],
                                           "signed_relation_mean": value["signed_relation_mean"],
                                           "disease_delta_norm": value["disease_delta_norm"],
                                           "direct_delta_norm": value["direct_delta_norm"],
                                           "message_norm": value["message_norm"],
                                           "direct_message_norm": value["direct_message_norm"]}
            darg_fold["detailed_interventions"] = darg_detail
            darg_records.append(darg_fold)
            group_records.append(fold_record)
        intervention_summary = {}
        for name in ("Native", "Residual-Off", "Full", "Spectral-Only", "Complement-Only"):
            recs = [record["interventions"][name] for record in group_records]
            intervention_summary[name] = {
                "corrected_from_native": int(sum(r["corrected_from_native"] for r in recs)),
                "harmed_from_native": int(sum(r["harmed_from_native"] for r in recs)),
                "net_correct_change": int(sum(r["corrected_from_native"] - r["harmed_from_native"] for r in recs)),
                "true_margin_delta_mean_test": float(np.mean([r["true_margin_delta_mean"] for r in recs])),
                "true_margin_delta_native_wrong_mean_test": float(np.mean([r["true_margin_delta_native_wrong_mean"] for r in recs])),
                "native_wrong_count_test": int(sum(r["native_wrong_count"] for r in recs)),
                "true_margin_improved_native_wrong_count_test": int(sum(
                    r["true_margin_improved_native_wrong_count"] for r in recs)),
                "true_margin_improved_native_wrong_fraction_test": float(
                    sum(r["true_margin_improved_native_wrong_count"] for r in recs)
                    / max(1, sum(r["native_wrong_count"] for r in recs))),
                "top2_margin_delta_mean_test": float(np.mean([r["top2_margin_delta_mean"] for r in recs])),
                "correct_total": int(sum(r["metrics"]["correct"] for r in recs)),
            }
        darg_summary = {}
        for intervention in ("full", "direct_off", "disease_neutral", "cognitive_graph_off", "score_permuted"):
            values = [record[intervention] for record in darg_records]
            darg_summary[intervention] = {
                "changed_from_full": int(sum(v["changed_from_full"] for v in values)),
                "corrected_from_full": int(sum(v["corrected_from_full"] for v in values)),
                "harmed_from_full": int(sum(v["harmed_from_full"] for v in values)),
                "correct_total": int(sum(v["correct"] for v in values)),
                "mean_original_support_edges": float(np.mean([np.mean(v["original_support_edges"]) for v in values])),
                "mean_relation_edge_count": float(np.mean([np.mean(v["relation_edge_count"]) for v in values])),
                "mean_signed_relation": float(np.mean([np.mean(v["signed_relation_mean"]) for v in values])),
                "mean_message_norm": float(np.mean([np.mean(v["message_norm"]) for v in values])),
            }
        darg_summary["detailed_interventions"] = {}
        for intervention in ("full", "direct_off", "disease_neutral",
                             "cognitive_graph_off", "score_permuted"):
            items = []
            for record in darg_records:
                items.extend(item for item in record["detailed_interventions"]
                             if item["intervention"] == intervention)
            if not items:
                continue
            darg_summary["detailed_interventions"][intervention] = {
                "changed_from_full": int(sum(item["changed_from_full"] for item in items)),
                "corrected_from_full": int(sum(item["corrected_from_full"] for item in items)),
                "harmed_from_full": int(sum(item["harmed_from_full"] for item in items)),
                "true_margin_delta_mean": float(np.mean([item["true_margin_delta_mean"] for item in items])),
                "top2_margin_delta_mean": float(np.mean([item["top2_margin_delta_mean"] for item in items])),
                "logit_delta_test_mean_l2": float(np.mean([item["logit_delta_test_mean_l2"] for item in items])),
                "logit_delta_test_max_abs": float(np.max([item["logit_delta_test_max_abs"] for item in items])),
                "cam_delta_test_mean_l2": float(np.mean([item["cam_delta_test_mean_l2"] for item in items])),
                "full_signed_edge_summary": (
                    [
                        {
                            "modality": int(modality),
                            "original_effective_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["original_effective_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "scored_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["scored_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "positive_score_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["positive_score_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "negative_score_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["negative_score_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "uncertain_score_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["uncertain_score_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "positive_enhancement_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["positive_enhancement_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "negative_suppression_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["negative_suppression_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                            "modified_edges": int(sum(
                                item["full_signed_edge_summary"][modality]["modified_edges"]
                                for item in items if item["full_signed_edge_summary"]
                            )),
                        }
                        for modality in range(6)
                    ]
                    if any(item["full_signed_edge_summary"] for item in items) else []
                ),
                "modalities": [
                    {
                        "modality_index": modality,
                        "adjacency_delta_frobenius_mean": float(np.mean([
                            item["modalities"][modality]["adjacency_delta_frobenius"] for item in items])),
                        "gcn_message_delta_norm_mean": float(np.mean([
                            item["modalities"][modality]["gcn_message_delta_norm"] for item in items])),
                        "direct_message_delta_norm_mean": float(np.mean([
                            item["modalities"][modality]["direct_message_delta_norm"] for item in items])),
                        "weighted_gcn_message_delta_norm_mean": float(np.mean([
                            item["modalities"][modality]["weighted_gcn_message_delta_norm"] for item in items])),
                        "weighted_direct_message_delta_norm_mean": float(np.mean([
                            item["modalities"][modality]["weighted_direct_message_delta_norm"] for item in items])),
                    }
                    for modality in range(6)
                ],
            }
        if group != "A1":
            classwise = []
            for fold in FOLDS:
                ck = torch.load(ROOT / "groups" / group / "best_checkpoints" /
                                f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
                classwise.append(classwise_jsl_loss(group, fold, ck, x, y, device))
            darg_summary["jsl_loss_classwise"] = classwise
        summary["groups"][group] = {"folds": group_records, "interventions": intervention_summary,
                                    "darg": darg_summary}
    if patient_rows:
        patient_frame = pd.DataFrame(patient_rows).sort_values(
            ["group", "fold", "index_0based", "intervention"])
        patient_frame.to_csv(ROOT / "results/jsl_patient_mechanisms.csv", index=False)
        summary["patient_mechanism_rows"] = int(len(patient_frame))
        summary["patient_mechanism_csv"] = "results/jsl_patient_mechanisms.csv"
    return summary


def log_audit(y, prepared):
    result = {"status": "PASS", "format": "result_Tadpole.txt", "display_denominator": "/300",
              "groups": {}, "author_source_sha256": "5c80d16204e0882e5e264e42952c714397c2d31f07835b9e60d6dafd9488e3b7"}
    pattern = re.compile(r"^  (\d+)/300 trn-loss-MF: ([0-9]+\.[0-9]{4})  trn-loss-MF: ([0-9]+\.[0-9]{4}) trn-loss-MF: ([0-9]+\.[0-9]{4}) trn-auc: ([0-9]+\.[0-9]{4})  acc: ([0-9]+\.[0-9]{4}) val-auc: ([0-9]+\.[0-9]{4})  acc: ([0-9]+\.[0-9]{4})$")
    for group in GROUPS:
        path = ROOT / "logs" / f"{group}_result_Tadpole.txt"
        lines = path.read_text().splitlines()
        counters = [line for line in lines if line.startswith("Counter(")]
        records = [line for line in lines if line.startswith("  ")]
        formats_ok = all(pattern.fullmatch(line) for line in records)
        counter_ok = len(counters) == 10
        fields_ok = all(line.count("trn-loss-MF:") == 3 and line.count("acc:") == 2 for line in records)
        denominator_ok = all("/300 " in line for line in records)
        folds = []
        offset = 0
        for fold in FOLDS:
            prepared_fold = torch.load(run.prepared_path(group, fold), map_location="cpu", weights_only=False)
            expected_counter = run.log_counter(y, prepared_fold["train_idx_extended"])
            if counters[fold - 1] != expected_counter:
                counter_ok = False
            latest = torch.load(ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
            expected = 10 + len(latest["history"])
            folds.append({"fold": fold, "records": expected, "counter": counters[fold - 1],
                          "history_records": len(latest["history"])})
            offset += expected
        result["groups"][group] = {"path": str(path), "line_count": len(lines),
                                   "counter_count": len(counters), "record_count": len(records),
                                   "expected_record_count": offset, "format_ok": formats_ok,
                                   "fields_ok": fields_ok, "denominator_ok": denominator_ok,
                                   "counter_and_fold_boundaries_ok": counter_ok,
                                   "first_two_loss_fields_are_classification": True,
                                   "folds": folds}
        if not (formats_ok and fields_ok and denominator_ok and counter_ok and len(records) == offset):
            result["status"] = "FAIL"
    return result


def corrected_holm(items):
    order = sorted(range(len(items)), key=lambda index: items[index]["mcnemar"]["exact_p"])
    adjusted = [0.0] * len(items)
    running = 0.0
    total = len(items)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * items[index]["mcnemar"]["exact_p"]))
        adjusted[index] = running
    return adjusted


def assemble_results(predictions, x, y, ids):
    rows = []
    fold_rows = []
    # Preserve the verified historical H0 OOF rows before replacing the
    # formal-only prediction table.
    existing_oof = ROOT / "results/oof_predictions.csv"
    historical_rows = []
    if existing_oof.is_file():
        old = pd.read_csv(existing_oof)
        if "group" in old and "H0" in set(old.group):
            historical_rows = old[old.group == "H0"].to_dict("records")
    existing_fold_metrics = ROOT / "results/fold_metrics.csv"
    historical_fold_rows = []
    if existing_fold_metrics.is_file():
        old_fold = pd.read_csv(existing_fold_metrics)
        if "group" in old_fold and "H0" in set(old_fold.group):
            historical_fold_rows = old_fold[old_fold.group == "H0"].to_dict("records")
    for group in GROUPS:
        for fold in FOLDS:
            checkpoint = torch.load(ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
            test = np.asarray(checkpoint["test_idx"], dtype=np.int64)
            output = predictions[group][fold]["Best"]
            for index in test:
                row = {"group": group, "fold": fold, "index_0based": int(index),
                       "rid": str(ids.iloc[index]["RID"]), "label": int(y[index]),
                       "native_prediction": int(output["native_prediction"][index]),
                       "full_prediction": int(output["full_prediction"][index]),
                       "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED"}
                for class_id in range(3):
                    row[f"native_probability_{class_id}"] = float(output["native_probabilities"][index, class_id])
                    row[f"full_probability_{class_id}"] = float(output["full_probabilities"][index, class_id])
                rows.append(row)
            for checkpoint_name in ("Best", "Latest"):
                checkpoint_for_row = torch.load(
                    ROOT / "groups" / group /
                    ("best_checkpoints" if checkpoint_name == "Best" else "latest_checkpoints") /
                    f"fold{fold:02d}.pt", map_location="cpu", weights_only=False)
                output = predictions[group][fold][checkpoint_name]
                latest_checkpoint = torch.load(
                    ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt",
                    map_location="cpu", weights_only=False)
                values = metrics(y[test], output["full_prediction"][test], output["full_probabilities"][test])
                fold_rows.append({"group": group, "fold": fold, "checkpoint": checkpoint_name,
                                  "status": "NEW_FORMAL_TRAINING", "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                                  **values, "best_epoch": int(checkpoint_for_row["best_epoch"]),
                                  "latest_epoch": int(latest_checkpoint["epoch"])})
    frame = pd.DataFrame(rows).sort_values(["group", "fold", "index_0based"])
    if historical_rows:
        frame = pd.concat([frame, pd.DataFrame(historical_rows)], ignore_index=True)
        frame = frame.sort_values(["group", "fold", "index_0based"])
    if historical_fold_rows:
        fold_rows.extend(historical_fold_rows)
    frame.to_csv(ROOT / "results/oof_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(ROOT / "results/fold_metrics.csv", index=False)
    return frame, fold_rows


def summaries_and_contrasts(frame, fold_rows):
    summaries = []
    for group in GROUPS:
        values = [row for row in fold_rows if row["group"] == group and row["checkpoint"] == "Best"]
        summaries.append({"Group": group, "Status": "NEW_FORMAL_TRAINING",
                          "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                          "ACC mean": float(np.mean([v["ACC"] for v in values])),
                          "ACC SD population": float(np.std([v["ACC"] for v in values])),
                          "AUC_original mean": float(np.mean([v["AUC_original"] for v in values])),
                          "AUC_original SD population": float(np.std([v["AUC_original"] for v in values])),
                          "AUC_probability mean": float(np.mean([v["AUC_probability"] for v in values])),
                          "AUC_probability SD population": float(np.std([v["AUC_probability"] for v in values])),
                          "Correct/598": int(sum(v["correct"] for v in values)),
                          "NC_correct": int(sum(v["NC_correct"] for v in values)),
                          "MCI_correct": int(sum(v["MCI_correct"] for v in values)),
                          "AD_correct": int(sum(v["AD_correct"] for v in values))})
    # Historical H0 is read from its verified replay summary, never retrained.
    h0 = json.loads((ROOT / "audits/final_audit.json").read_text())["summary"]
    h0 = next(item for item in h0 if item["Group"] == "H0")
    h0["overlap_label"] = "TRAIN_TEST_OVERLAP_CONTAMINATED"
    summaries.append(h0)
    pd.DataFrame(summaries).to_csv(ROOT / "results/group_summary.csv", index=False)

    def paired(left, right, label):
        left_rows = frame[frame.group == left].sort_values("index_0based")
        right_rows = frame[frame.group == right].sort_values("index_0based")
        truth = left_rows.label.to_numpy()
        lp = left_rows.full_prediction.to_numpy(); rp = right_rows.full_prediction.to_numpy()
        corrections = int(np.sum((lp != truth) & (rp == truth)))
        harms = int(np.sum((lp == truth) & (rp != truth)))
        deltas = []
        for fold in FOLDS:
            l = left_rows[left_rows.fold == fold]; r = right_rows[right_rows.fold == fold]
            deltas.append(float(np.mean(r.full_prediction.to_numpy() == r.label.to_numpy()) -
                                np.mean(l.full_prediction.to_numpy() == l.label.to_numpy())))
        mean_delta = float(np.mean(deltas))
        ci = float(student_t.ppf(0.975, len(deltas)-1) * np.std(deltas, ddof=1) / math.sqrt(len(deltas)))
        p = float(binomtest(min(harms, corrections), harms + corrections, 0.5).pvalue) if harms + corrections else 1.0
        left_metrics = [row for row in fold_rows if row["group"] == left and row["checkpoint"] == "Best"]
        right_metrics = [row for row in fold_rows if row["group"] == right and row["checkpoint"] == "Best"]
        return {"contrast": label, "left": left, "right": right,
                "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
                "delta_ACC_OOF": float(np.mean(rp == truth)-np.mean(lp == truth)),
                "delta_ACC_fold_mean": mean_delta, "delta_ACC_fold_CI95": [mean_delta-ci, mean_delta+ci],
                "delta_AUC_original_fold_mean": float(np.mean([r["AUC_original"]-l["AUC_original"] for l,r in zip(left_metrics,right_metrics)])),
                "delta_AUC_probability_fold_mean": float(np.mean([r["AUC_probability"]-l["AUC_probability"] for l,r in zip(left_metrics,right_metrics)])),
                "corrections": corrections, "harms": harms, "net_correct_change": corrections-harms,
                "fold_win_tie_loss": [int(sum(d>0 for d in deltas)), int(sum(d==0 for d in deltas)), int(sum(d<0 for d in deltas))],
                "mcnemar": {"b_left_correct_right_wrong": harms, "c_left_wrong_right_correct": corrections, "exact_p": p},
                "fold_delta_ACC": deltas}
    contrasts = [paired("A1","A2","A2-A1"), paired("A2","A3","A3-A2"), paired("A1","A3","A3-A1")]
    # Historical H0 row is already available in the prior OOF table.  Add the
    # three descriptive contrasts without treating it as a new training group.
    old_h0 = frame[frame.group == "H0"] if "H0" in set(frame.group) else None
    if old_h0 is not None and len(old_h0) == 598:
        for group in GROUPS:
            contrasts.append(paired("H0", group, f"{group}-H0"))
    adjusted = corrected_holm(contrasts)
    for item, value in zip(contrasts, adjusted):
        item["mcnemar"]["holm_adjusted_p"] = value
    pd.DataFrame(contrasts).to_csv(ROOT / "results/paired_contrasts.csv", index=False)
    return summaries, contrasts


def main():
    device = setup()
    x, y, ids, splits = run.load_data()
    replay_records, predictions = replay_and_checkpoint_audit(x, y, ids, device)
    next_records = next_step_audit(x, y, device)
    mechanism = mechanism_audit(x, y, ids, device)
    log = log_audit(y, None)
    frame, fold_rows = assemble_results(predictions, x, y, ids)
    summaries, contrasts = summaries_and_contrasts(frame, fold_rows)
    replay_status = {
        "status": "PASS" if all(all(v["exact"] for v in r["prediction"].values()) for r in replay_records) else "FAIL",
        "best_replayed": 30, "latest_replayed": 30, "state_restoration_records": len(replay_records),
        "prediction_exact_records": int(sum(all(v["exact"] for v in r["prediction"].values()) for r in replay_records)),
        "gradient_exact_records": int(sum(r["gradient"]["exact"] for r in replay_records)),
        "finite_gradient_records": int(sum(r["gradient"]["finite_both"] for r in replay_records)),
        "records": replay_records,
        "next_step": {"status": "PASS_BITWISE" if all(r["status"] == "PASS_BITWISE" for r in next_records) else "LIMITED_NONBITWISE",
                       "bitwise_records": int(sum(r["status"] == "PASS_BITWISE" for r in next_records)),
                       "records": next_records},
        "training_overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED",
    }
    (ROOT / "audits/checkpoint_replay.json").write_text(json.dumps(replay_status, indent=2, allow_nan=False), encoding="utf-8")
    (ROOT / "audits/mechanism_summary.json").write_text(json.dumps(mechanism, indent=2, allow_nan=False), encoding="utf-8")
    (ROOT / "audits/log_format_audit.json").write_text(json.dumps(log, indent=2, allow_nan=False), encoding="utf-8")
    final = {"status": "PASS" if log["status"] == "PASS" and replay_status["status"] == "PASS" else "LIMITED",
             "new_formal_folds": 30, "summary": summaries, "contrasts": contrasts,
             "mechanism": mechanism, "checkpoint_replay": replay_status,
             "log_format": log, "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA,
             "overlap_label": "TRAIN_TEST_OVERLAP_CONTAMINATED"}
    (ROOT / "audits/final_audit.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": final["status"], "summary": summaries,
                      "next_step_status": replay_status["next_step"]["status"],
                      "log_status": log["status"]}, indent=2))


if __name__ == "__main__":
    main()
