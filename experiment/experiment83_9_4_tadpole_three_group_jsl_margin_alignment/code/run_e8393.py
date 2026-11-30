"""Formal Experiment 83.9.4 preparation and training entry point.

The entry point intentionally keeps the archived E83.9.2 DARG runner as the
source of the graph, CAM, warmup, and loss arithmetic.  The only new trainable
module is ``jsl_tadpole.JSL`` and it is attached after the common epoch-10
boundary.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "common"))
sys.path.insert(0, str(CODE_ROOT))
import historical_runner as hr
from fidelity_model import fit_spectral_statistics
from fold_checkpoint import sha_file
from jsl_tadpole import JSL, jsl_loss


EXPERIMENT = "Experiment 83.9.4"
DATA_SHA = "0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc"
SPLIT_SHA = "7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5"
GROUPS = ("A1", "A2", "A3")
MAX_EPOCHS = 450
WAIT_GT = 200
FOLDS = tuple(range(1, 11))
ADDED_BY_FOLD = {
    2: np.asarray([339, 456, 509], dtype=np.int64),
    4: np.asarray([269, 323, 356, 557], dtype=np.int64),
    7: np.asarray([254, 341, 444, 448, 541, 542], dtype=np.int64),
    10: np.asarray([309, 365, 558, 573], dtype=np.int64),
}
MODAL_DIMS = (145, 148, 3, 36, 24, 9)


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_array(value) -> str:
    return sha_bytes(np.asarray(value).tobytes())


def sha_tensor(value: torch.Tensor) -> str:
    return sha_bytes(value.detach().cpu().contiguous().numpy().tobytes())


def sha_object(value) -> str:
    return hr.historical.sha_object(value)


def atomic_torch_save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_state(item) for item in value)
    return copy.deepcopy(value)


def load_data():
    data_path = ROOT / "inputs/processed_standard_data.csv"
    split_path = ROOT / "inputs/split_indices.json"
    if sha_file(data_path) != DATA_SHA or sha_file(split_path) != SPLIT_SHA:
        raise RuntimeError("Locked TADPOLE data or split SHA differs")
    frame = pd.read_csv(data_path)
    ids = pd.read_csv(ROOT / "inputs/sample_ids.csv")
    x = frame.drop(columns=["LABEL"]).to_numpy(np.float32)
    y = frame["LABEL"].to_numpy(np.int64) - 1
    split_payload = json.loads(split_path.read_text())
    splits = split_payload["splits"]
    if x.shape != (598, 365) or y.shape != (598,) or len(ids) != 598:
        raise RuntimeError("Unexpected locked TADPOLE shape")
    if np.bincount(y, minlength=3).tolist() != [209, 315, 74]:
        raise RuntimeError("Unexpected locked TADPOLE class counts")
    return x, y, ids, splits


def merged_config(group: str) -> dict:
    common = json.loads((ROOT / "configs/common.json").read_text())
    specific = json.loads((ROOT / "configs" / f"{group}.json").read_text())
    common.update(specific)
    common["experiment"] = EXPERIMENT
    common["data_sha256"] = DATA_SHA
    common["split_sha256"] = SPLIT_SHA
    common["group"] = group
    return common


def added_indices(fold: int) -> np.ndarray:
    return ADDED_BY_FOLD.get(int(fold), np.empty(0, dtype=np.int64)).copy()


def fold_indices(splits, fold: int):
    record = next(item for item in splits if int(item["fold"]) == int(fold))
    original = np.asarray(record["train_idx"], dtype=np.int64)
    test = np.asarray(record["test_idx"], dtype=np.int64)
    added = added_indices(fold)
    if len(np.unique(original)) != len(original) or len(np.unique(test)) != len(test):
        raise RuntimeError(f"duplicate split index in fold {fold}")
    if np.intersect1d(original, test).size:
        raise RuntimeError(f"original train/test overlap in fold {fold}")
    if added.size and not np.isin(added, test).all():
        raise RuntimeError(f"registered additions are not original test members in fold {fold}")
    extended = np.concatenate((original, added))
    if len(np.unique(extended)) != len(extended):
        raise RuntimeError(f"duplicate extended member in fold {fold}")
    return original, extended, test


def setup_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        if "after parallel work has started" not in str(exc):
            raise
    if torch.cuda.is_available():
        if torch.cuda.device_count() != 1:
            raise RuntimeError("formal experiment requires exactly one visible GPU")
        torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)


def seed_everything(seed: int = 0) -> None:
    hr.historical.seed_everything(seed)


def build_base(config: dict, fold: int, device: torch.device):
    model = hr.build_model(config, fold, device, spectral_stats=None)
    # The G4 constructor is retained for the E83.9.2 DARG identity.  Its
    # optional DPSL object is absent and the flag is disabled for this run.
    model.use_dpsl = False
    if model.dpsl is not None:
        raise RuntimeError("DPSL object unexpectedly exists in a formal ablation model")
    optimizers, optimizer_config = hr.make_optimizers(model, config)
    if "dpsl" in optimizers:
        raise RuntimeError("DPSL optimizer unexpectedly exists in a formal ablation model")
    return model, optimizers, optimizer_config


def named_parameter_audit(model, optimizers, jsl=None):
    names = [name for name, _ in model.named_parameters()]
    state_names = list(model.state_dict())
    optimizer_names = []
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            optimizer_names.extend(id(parameter) for parameter in group["params"])
    forbidden_model = [name for name in names + state_names
                       if "dpsl" in name.lower() or "jsl" in name.lower()]
    has_dpsl_opt = "dpsl" in optimizers
    jsl_names = [] if jsl is None else [name for name, _ in jsl.named_parameters()]
    return {
        "model_parameter_names": len(names),
        "model_state_names": len(state_names),
        "forbidden_dpsl_or_jsl_names": forbidden_model,
        "dpsl_optimizer_present": has_dpsl_opt,
        "jsl_attached_separately": jsl is not None,
        "jsl_parameter_names": jsl_names,
        "optimizer_parameter_count": len(set(optimizer_names)),
        "status": "PASS" if not forbidden_model and not has_dpsl_opt else "FAIL",
    }


def legal_rows(group: str, original: np.ndarray, extended: np.ndarray) -> np.ndarray:
    if group == "A2":
        return original.copy()
    if group == "A3":
        return extended.copy()
    return np.empty(0, dtype=np.int64)


def allowed_mask(group: str, added: np.ndarray, n: int) -> torch.Tensor:
    value = torch.ones(n, dtype=torch.bool)
    if group == "A2" and added.size:
        value[torch.as_tensor(added)] = False
    if group == "A1":
        value.zero_()
    return value


def make_spectrum(stats: dict) -> dict:
    spectrum = {
        "basis": stats["basis"].detach().double().cpu(),
        "center": stats["center"].detach().double().cpu(),
        "variance": stats["variance"].detach().double().cpu(),
    }
    if spectrum["basis"].shape != (240, 16):
        raise RuntimeError(f"expected TADPOLE spectrum 240x16, got {tuple(spectrum['basis'].shape)}")
    if not all(torch.isfinite(value).all() for value in spectrum.values()):
        raise RuntimeError("non-finite spectrum")
    gram = spectrum["basis"].T @ spectrum["basis"]
    if not torch.allclose(gram, torch.eye(16, dtype=gram.dtype), atol=1e-7, rtol=1e-7):
        raise RuntimeError("spectral basis is not orthonormal")
    return spectrum


def initialise_jsl(stats: dict, allowed: torch.Tensor, device: torch.device):
    spectrum = make_spectrum(stats)
    before = hr.historical.capture_rng_state()
    isolated_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=isolated_devices):
        torch.manual_seed(0)
        module = JSL(spectrum, allowed).to(device)
    after = hr.historical.capture_rng_state()
    if sha_object(before) != sha_object(after):
        raise RuntimeError("JSL isolated initialization consumed shared RNG")
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.0005, weight_decay=0.01)
    parameter_sha = sha_object({name: value.detach().cpu() for name, value in module.named_parameters()})
    return module, optimizer, spectrum, parameter_sha


def prepare_fold(group: str, fold: int, x_np, y_np, ids, splits, device):
    config = merged_config(group)
    original, extended, test = fold_indices(splits, fold)
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y_np, dtype=torch.long, device=device)
    original_t = torch.as_tensor(original, dtype=torch.long, device=device)
    test_t = torch.as_tensor(test, dtype=torch.long, device=device)
    seed_everything(0)
    model, optimizers, optimizer_config = build_base(config, fold, device)
    supports = hr.historical.anchor_pair_support(model, x)
    original_pair_np, original_same_np = hr.historical.make_pairs(original, y_np, fold, supports)
    original_pair = torch.as_tensor(original_pair_np, dtype=torch.long, device=device)
    original_same = torch.as_tensor(original_same_np, dtype=torch.float32, device=device)
    initial = hr.initial_warmup_identity(model, optimizers)
    source_path = hr.warmup_reference_best("B0", fold)
    source_best = torch.load(source_path, map_location="cpu", weights_only=False)
    reference_logs = source_best["warmup"]["author_log_records"]
    warm_history, rng_after, updates, warm_logs = hr.run_warmup(
        model, optimizers, x, labels, original_t, original_pair, original_same,
        config, test_t, reference_logs=reference_logs)
    if warm_logs != reference_logs:
        raise RuntimeError(f"warmup log replay differs in {group} fold {fold}")
    warmup = hr.make_warmup_payload(
        fold, model, optimizers, warm_history, rng_after, original_pair, original_same,
        initial, config, original, y_np, updates, warm_logs)
    pairing = hr.compare_warmup(group, fold, config, warmup, original_pair, original_same,
                                original, y_np)
    if pairing["status"] != "PASS":
        raise RuntimeError(f"warmup pairing failed in {group} fold {fold}: {pairing}")
    model.eval()
    with torch.no_grad():
        _, warm_aux = model(x, labels, original_t, original_pair, original_same,
                            dpsl_enabled=False, darg_reference_controls=True)
    stats = fit_spectral_statistics(warm_aux["cam"], labels, original_t, fold=fold,
                                     warm_logits=warm_aux["native_logits"])
    stats["warmup_cam"] = warm_aux["cam"].detach().cpu()
    stats["warmup_logits"] = warm_aux["native_logits"].detach().cpu()
    spectrum = make_spectrum(stats)
    gate_audit = hr.reparameterize_adaptive_gate(
        model, optimizers, config["target_gate_probabilities"], "after_warmup")
    if gate_audit["status"] != "PASS":
        raise RuntimeError(f"Gate reparameterization failed in {group} fold {fold}")
    if sha_object(hr.historical.capture_rng_state()) != warmup["rng_state_sha256"]:
        raise RuntimeError(f"post-warmup RNG changed before formal boundary in {group} fold {fold}")
    # Build the formal relation pairs only after the common epoch-10 boundary.
    supports_ext = hr.historical.anchor_pair_support(model, x)
    before_pair_rng = hr.historical.capture_rng_state()
    pair_np, same_np = hr.historical.make_pairs(extended, y_np, fold, supports_ext)
    after_pair_rng = hr.historical.capture_rng_state()
    if sha_object(before_pair_rng) != sha_object(after_pair_rng):
        raise RuntimeError(f"formal pair construction consumed RNG in {group} fold {fold}")
    pair = torch.as_tensor(pair_np, dtype=torch.long, device=device)
    same = torch.as_tensor(same_np, dtype=torch.float32, device=device)
    if pair.shape != (4096, 2) or int(same.sum()) != 2048 or int((same == 0).sum()) != 2048:
        raise RuntimeError(f"formal relation balance failed in {group} fold {fold}")
    if not np.isin(pair_np, extended).all():
        raise RuntimeError(f"formal relation pair contains a non-member in {group} fold {fold}")
    jsl = None
    jsl_optimizer = None
    jsl_scope = legal_rows(group, original, extended)
    mask = allowed_mask(group, added_indices(fold), len(y_np))
    jsl_sha = None
    if group in ("A2", "A3"):
        jsl, jsl_optimizer, spectrum, jsl_sha = initialise_jsl(stats, mask, device)
    else:
        spectrum = None
    warmup["gate_initialization"] = gate_audit
    warmup["gate_probabilities_after_warmup"] = hr.gate_probabilities(model)
    warmup["effective_gate_after_warmup"] = hr.effective_gate_values(model)
    pre_state = {
        "model_sha256": sha_object(model.state_dict()),
        "optimizer_sha256": sha_object({key: opt.state_dict() for key, opt in optimizers.items()}),
        "rng_sha256": sha_object(hr.historical.capture_rng_state()),
        "jsl_sha256": jsl_sha,
        "spectrum_sha256": None if spectrum is None else sha_object(spectrum),
        "relation_pair_sha256": sha_object((pair.cpu(), same.cpu())),
    }
    payload = {
        "experiment": EXPERIMENT,
        "group": group,
        "fold": int(fold),
        "seed": 0,
        "data_sha256": DATA_SHA,
        "split_sha256": SPLIT_SHA,
        "train_idx_original": original.tolist(),
        "train_idx_extended": extended.tolist(),
        "test_idx": test.tolist(),
        "added_idx": added_indices(fold).tolist(),
        "jsl_legal_idx": jsl_scope.tolist(),
        "jsl_added_residual_mask": mask.tolist(),
        "model": cpu_state(model.state_dict()),
        "optimizers": cpu_state({key: opt.state_dict() for key, opt in optimizers.items()}),
        "optimizer_config": optimizer_config,
        "jsl": None if jsl is None else cpu_state(jsl.state_dict()),
        "jsl_optimizer": None if jsl_optimizer is None else cpu_state(jsl_optimizer.state_dict()),
        "spectrum": None if spectrum is None else cpu_state(spectrum),
        "relation_pairs": pair.cpu(),
        "relation_targets": same.cpu(),
        "original_relation_pairs": original_pair.cpu(),
        "original_relation_targets": original_same.cpu(),
        "warmup": cpu_state(warmup),
        "warmup_pairing": pairing,
        "pre_epoch_11": pre_state,
        "rng": hr.historical.capture_rng_state(),
        "parameter_audit": named_parameter_audit(model, optimizers, jsl),
    }
    if payload["parameter_audit"]["status"] != "PASS":
        raise RuntimeError(f"parameter audit failed in {group} fold {fold}")
    return payload


def prepared_path(group: str, fold: int) -> Path:
    return ROOT / "groups" / group / "prepared" / f"fold{fold:02d}.pt"


def prepare_all(groups, device):
    x_np, y_np, ids, splits = load_data()
    records = {}
    for group in groups:
        for fold in FOLDS:
            path = prepared_path(group, fold)
            if path.is_file():
                payload = torch.load(path, map_location="cpu", weights_only=False)
            else:
                payload = prepare_fold(group, fold, x_np, y_np, ids, splits, device)
                atomic_torch_save(path, payload)
            records[f"{group}/fold{fold:02d}"] = payload["pre_epoch_11"]
    # A2 and A3 must be identical through the common epoch-10 boundary.
    pairing = {"experiment": EXPERIMENT, "status": "PASS", "folds": {}}
    for fold in FOLDS:
        a2 = torch.load(prepared_path("A2", fold), map_location="cpu", weights_only=False)
        a3 = torch.load(prepared_path("A3", fold), map_location="cpu", weights_only=False)
        checks = {
            "model_sha256_equal": a2["pre_epoch_11"]["model_sha256"] == a3["pre_epoch_11"]["model_sha256"],
            "optimizer_sha256_equal": a2["pre_epoch_11"]["optimizer_sha256"] == a3["pre_epoch_11"]["optimizer_sha256"],
            "rng_sha256_equal": a2["pre_epoch_11"]["rng_sha256"] == a3["pre_epoch_11"]["rng_sha256"],
            "spectrum_sha256_equal": a2["pre_epoch_11"]["spectrum_sha256"] == a3["pre_epoch_11"]["spectrum_sha256"],
            "relation_pair_sha256_equal": a2["pre_epoch_11"]["relation_pair_sha256"] == a3["pre_epoch_11"]["relation_pair_sha256"],
            "jsl_initial_sha256_equal": a2["pre_epoch_11"]["jsl_sha256"] == a3["pre_epoch_11"]["jsl_sha256"],
            "darg_train_members_equal": a2["train_idx_extended"] == a3["train_idx_extended"],
            "relation_pairs_equal": torch.equal(a2["relation_pairs"], a3["relation_pairs"]),
            "spectrum_equal": torch.equal(a2["spectrum"]["basis"], a3["spectrum"]["basis"]),
            "only_scope_keys_differ": True,
        }
        # Compare the prepared payload identities after removing the two allowed scope fields.
        for key in ("model", "optimizers", "optimizer_config", "relation_pairs", "relation_targets",
                    "original_relation_pairs", "original_relation_targets", "warmup_pairing"):
            left, right = a2[key], a3[key]
            if isinstance(left, torch.Tensor):
                equal = torch.equal(left, right)
            else:
                equal = sha_object(left) == sha_object(right)
            checks[f"{key}_equal"] = equal
        left_warmup = copy.deepcopy(a2["warmup"])
        right_warmup = copy.deepcopy(a3["warmup"])
        # The archived helper records Python object ids in two diagnostic
        # hashes.  Those ids are process-local and cannot be used as a paired
        # identity.  The canonical model and optimizer hashes above are stable.
        for value in (left_warmup, right_warmup):
            value.pop("optimizer_state_without_adaptive_gate_sha256", None)
            value.pop("gate_initialization", None)
        checks["warmup_equal"] = sha_object(left_warmup) == sha_object(right_warmup)
        checks["only_scope_keys_differ"] = all(checks.values())
        if not checks["only_scope_keys_differ"]:
            pairing["status"] = "FAIL"
        pairing["folds"][str(fold)] = checks
    pairing["a2_a3_scope_diff"] = {
        "jsl_legal_membership": ["original_train_idx", "extended_train_idx"],
        "jsl_added_residual_mask": ["isolated", "open"],
    }
    atomic_text(ROOT / "audits/warmup_pairing.json", json.dumps(pairing, indent=2, allow_nan=False))
    if pairing["status"] != "PASS":
        raise RuntimeError("A2/A3 common initialization pairing failed")
    return pairing


def parameter_lists(model, jsl):
    shared = []
    seen = set()
    for name in ("base", "cam", "darg"):
        if name not in model._formal_optimizers:
            continue
        for group in model._formal_optimizers[name].param_groups:
            for parameter in group["params"]:
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    shared.append(parameter)
    jsl_parameters = [] if jsl is None else list(jsl.parameters())
    return shared, jsl_parameters


def optimizer_zero(optimizers, jsl_optimizer=None):
    for optimizer in optimizers.values():
        optimizer.zero_grad(set_to_none=True)
    if jsl_optimizer is not None:
        jsl_optimizer.zero_grad(set_to_none=True)


def scalar_norm(grads) -> torch.Tensor:
    values = [grad.detach().norm() for grad in grads if grad is not None]
    if not values:
        return torch.zeros((), device="cuda" if torch.cuda.is_available() else "cpu")
    return torch.stack(values).norm()


def evaluation(model, jsl, x, labels, train_rows, pair, same, intervention="full"):
    model.eval()
    if jsl is not None:
        jsl.eval()
    with torch.no_grad():
        _, aux = model(x, labels, train_rows, pair, same, dpsl_enabled=False)
        native_logits = aux["native_logits"]
        if jsl is None:
            full_logits = native_logits
            details = None
        else:
            enhanced, details = jsl(aux["cam"], model.cam.Outputlayer, intervention=intervention)
            full_logits = model.cam.raw_logits_from_cam(enhanced)
    return native_logits, full_logits, aux, details


def checkpoint_state(group, fold, epoch, model, optimizers, jsl, jsl_optimizer,
                     spectrum, pair, same, train_idx, test_idx, legal_idx,
                     best_epoch, best_acc, metrics, history, rng, extra):
    return {
        "experiment": EXPERIMENT,
        "group": group,
        "fold": int(fold),
        "seed": 0,
        "data_sha256": DATA_SHA,
        "split_sha256": SPLIT_SHA,
        "epoch": int(epoch),
        "train_idx": np.asarray(train_idx, dtype=np.int64).tolist(),
        "test_idx": np.asarray(test_idx, dtype=np.int64).tolist(),
        "jsl_legal_idx": np.asarray(legal_idx, dtype=np.int64).tolist(),
        "model": cpu_state(model.state_dict()),
        "optimizers": cpu_state({key: opt.state_dict() for key, opt in optimizers.items()}),
        "jsl": None if jsl is None else cpu_state(jsl.state_dict()),
        "jsl_optimizer": None if jsl_optimizer is None else cpu_state(jsl_optimizer.state_dict()),
        "spectrum": None if spectrum is None else cpu_state(spectrum),
        "relation_pairs": pair.detach().cpu(),
        "relation_targets": same.detach().cpu(),
        "best_epoch": int(best_epoch),
        "best_acc": float(best_acc),
        "metrics_at_checkpoint": metrics,
        "history": history,
        "rng": cpu_state(rng),
        "extra": extra,
    }


def log_counter(y_np, train_idx):
    counts = Counter(int(value) for value in np.asarray(y_np)[np.asarray(train_idx, dtype=np.int64)])
    return f"Counter({dict(counts)})"


def author_log_line(epoch, metrics, losses):
    return (f"  {epoch - 1}/300 trn-loss-MF: {losses[0]:.4f}  "
            f"trn-loss-MF: {losses[1]:.4f} trn-loss-MF: {losses[2]:.4f} "
            f"trn-auc: {metrics['trn_auc']:.4f}  acc: {metrics['trn_acc']:.4f} "
            f"val-auc: {metrics['val_auc']:.4f}  acc: {metrics['val_acc']:.4f}")


def author_log_record_line(record):
    return (f"  {int(record['epoch']) - 1}/300 trn-loss-MF: {float(record['trn_loss_mf_1']):.4f}  "
            f"trn-loss-MF: {float(record['trn_loss_mf_2']):.4f} "
            f"trn-loss-MF: {float(record['trn_loss_mf_3']):.4f} "
            f"trn-auc: {float(record['trn_auc']):.4f}  acc: {float(record['trn_acc']):.4f} "
            f"val-auc: {float(record['val_auc']):.4f}  acc: {float(record['val_acc']):.4f}")


def history_log_lines(history):
    return [author_log_line(record["epoch"], record, record["losses"]) for record in history]


def group_log_lines(group):
    """Rebuild the complete author-format stream from true fold histories."""
    lines = []
    _, y_np, _, _ = load_data()
    for fold in FOLDS:
        path = prepared_path(group, fold)
        if not path.is_file():
            raise RuntimeError(f"missing prepared fold while rebuilding author log {group} {fold}")
        prepared = torch.load(path, map_location="cpu", weights_only=False)
        latest_path = ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt"
        if not latest_path.is_file():
            raise RuntimeError(f"completed fold lacks Latest while rebuilding author log {group} {fold}")
        latest = torch.load(latest_path, map_location="cpu", weights_only=False)
        formal_history = latest.get("history", [])
        lines.append(log_counter(y_np, prepared["train_idx_extended"]))
        lines.extend(author_log_record_line(record)
                     for record in prepared["warmup"]["author_log_records"])
        lines.extend(history_log_lines(formal_history))
    return lines


def write_group_log(group):
    log_path = ROOT / "logs" / f"{group}_result_Tadpole.txt"
    atomic_text(log_path, "\n".join(group_log_lines(group)) + "\n")
    return sha_file(log_path)


def train_fold(group: str, fold: int, x_np, y_np, ids, splits, device, resume=False):
    config = merged_config(group)
    path = prepared_path(group, fold)
    if not path.is_file():
        raise RuntimeError(f"missing prepared fold {group} {fold}")
    prepared = torch.load(path, map_location="cpu", weights_only=False)
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y_np, dtype=torch.long, device=device)
    original = np.asarray(prepared["train_idx_original"], dtype=np.int64)
    extended = np.asarray(prepared["train_idx_extended"], dtype=np.int64)
    test = np.asarray(prepared["test_idx"], dtype=np.int64)
    legal = np.asarray(prepared["jsl_legal_idx"], dtype=np.int64)
    pair = prepared["relation_pairs"].to(device)
    same = prepared["relation_targets"].to(device)
    output_dir = ROOT / "groups" / group
    resume_checkpoint = None
    if resume:
        resume_path = output_dir / "latest_checkpoints" / f"fold{fold:02d}.pt"
        if not resume_path.is_file():
            raise RuntimeError(f"resume requested but Latest checkpoint is missing for {group} fold {fold}")
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        for field, expected in (("group", group), ("fold", fold),
                                ("data_sha256", DATA_SHA), ("split_sha256", SPLIT_SHA)):
            if resume_checkpoint.get(field) != expected:
                raise RuntimeError(f"resume identity mismatch for {group} fold {fold}: {field}")
        if (resume_checkpoint.get("train_idx") != prepared["train_idx_extended"]
                or resume_checkpoint.get("test_idx") != prepared["test_idx"]
                or resume_checkpoint.get("jsl_legal_idx") != prepared["jsl_legal_idx"]):
            raise RuntimeError(f"resume membership mismatch for {group} fold {fold}")
        pair = resume_checkpoint["relation_pairs"].to(device)
        same = resume_checkpoint["relation_targets"].to(device)
    model, optimizers, _ = build_base(config, fold, device)
    model.load_state_dict(prepared["model"] if resume_checkpoint is None else resume_checkpoint["model"], strict=True)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict((prepared["optimizers"] if resume_checkpoint is None
                                   else resume_checkpoint["optimizers"])[name])
    spectrum = None
    jsl = None
    jsl_optimizer = None
    if group in ("A2", "A3"):
        spectrum_source = prepared["spectrum"] if resume_checkpoint is None else resume_checkpoint["spectrum"]
        spectrum = {key: value.to(device) for key, value in spectrum_source.items()}
        allowed = torch.as_tensor(prepared["jsl_added_residual_mask"], dtype=torch.bool, device=device)
        jsl = JSL(spectrum, allowed).to(device)
        jsl.load_state_dict(prepared["jsl"] if resume_checkpoint is None else resume_checkpoint["jsl"], strict=True)
        jsl_optimizer = torch.optim.AdamW(jsl.parameters(), lr=0.0005, weight_decay=0.01)
        jsl_optimizer.load_state_dict((prepared["jsl_optimizer"] if resume_checkpoint is None
                                       else resume_checkpoint["jsl_optimizer"]))
    # The payload captures the exact state immediately before epoch 11.
    hr.historical.restore_rng(prepared["rng"] if resume_checkpoint is None else resume_checkpoint["rng"])
    model._formal_optimizers = optimizers
    shared, jsl_parameters = parameter_lists(model, jsl)
    output_dir.joinpath("best_checkpoints").mkdir(parents=True, exist_ok=True)
    output_dir.joinpath("latest_checkpoints").mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "logs" / f"{group}_result_Tadpole.txt"
    history = [] if resume_checkpoint is None else copy.deepcopy(resume_checkpoint.get("history", []))
    best_acc = -1.0 if resume_checkpoint is None else float(resume_checkpoint["best_acc"])
    best_epoch = 0 if resume_checkpoint is None else int(resume_checkpoint["best_epoch"])
    start_epoch = 11 if resume_checkpoint is None else int(resume_checkpoint["epoch"]) + 1
    if resume_checkpoint is None:
        wait = 0
    else:
        wait = 0
        for record in reversed(history):
            if int(record["epoch"]) <= best_epoch:
                break
            wait += 1
    started = time.time()
    if (resume_checkpoint is not None
            and (resume_checkpoint.get("extra", {}).get("terminal") is True
                 or start_epoch > MAX_EPOCHS)):
        return {
            "group": group, "fold": fold, "best_epoch": best_epoch,
            "best_acc": best_acc, "latest_epoch": int(resume_checkpoint["epoch"]),
            "log_sha256": sha_file(log_path) if log_path.is_file() else None,
            "parameter_audit": prepared["parameter_audit"], "resume": True,
            "status": "ALREADY_COMPLETE",
        }
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        model.train()
        if jsl is not None:
            jsl.train()
        optimizer_zero(optimizers, jsl_optimizer)
        _, aux = model(x, labels, torch.as_tensor(extended, device=device), pair, same,
                        dpsl_enabled=False, darg_warmup=False)
        classification, base_total, _, _ = hr.historical_loss(
            aux, labels, torch.as_tensor(extended, device=device), model,
            "paper_aloss", 0.01)
        jsl_diag = {"legal_count": 0, "shared_gradient_fraction": 0.0,
                    "jsl_gradient_norm": 0.0, "residual_ratio_mean": 0.0,
                    "residual_ratio_max": 0.0, "top_pair_counts": {}}
        if jsl is None:
            base_total.backward()
            for optimizer in optimizers.values():
                optimizer.step()
        else:
            enhanced, details = jsl(aux["cam"], model.cam.Outputlayer, intervention="full")
            jsl_total, jsl_diag = jsl_loss(
                model.cam.Outputlayer, aux["cam"], enhanced, details, labels,
                torch.as_tensor(legal, dtype=torch.long, device=device))
            base_grads = torch.autograd.grad(base_total, shared, retain_graph=True,
                                             allow_unused=True)
            jsl_grads = torch.autograd.grad(jsl_total, shared + jsl_parameters,
                                            allow_unused=True)
            base_shared = scalar_norm(base_grads)
            extra_shared = scalar_norm(jsl_grads[:len(shared)])
            if float(extra_shared) == 0.0 or float(base_shared) == 0.0:
                scale = 0.0
            else:
                scale = min(1.0, 0.001 * float(base_shared) / float(extra_shared))
            for parameter, base_grad, extra_grad in zip(shared, base_grads, jsl_grads[:len(shared)]):
                if base_grad is None and extra_grad is None:
                    parameter.grad = None
                else:
                    left = torch.zeros_like(parameter) if base_grad is None else base_grad
                    right = torch.zeros_like(parameter) if extra_grad is None else extra_grad
                    parameter.grad = left + scale * right
            for parameter, gradient in zip(jsl_parameters, jsl_grads[len(shared):]):
                parameter.grad = gradient
            for optimizer in optimizers.values():
                optimizer.step()
            jsl_optimizer.step()
            jsl_diag["shared_gradient_fraction"] = float(scale * float(extra_shared) /
                                                          max(float(base_shared), 1e-12))
            jsl_diag["jsl_gradient_norm"] = float(scalar_norm(jsl_grads[len(shared):]))
            jsl_diag["residual_ratio_mean"] = float(details["ratio"].mean().detach())
            jsl_diag["residual_ratio_max"] = float(details["ratio"].max().detach())
        native_logits, full_logits, eval_aux, eval_details = evaluation(
            model, jsl, x, labels, torch.as_tensor(extended, device=device), pair, same)
        full_logp = torch.log_softmax(full_logits, dim=1)
        train_metrics = hr.author_epoch_metrics(full_logp, torch.as_tensor(extended, device=device), labels)
        val_metrics = hr.author_epoch_metrics(full_logp, torch.as_tensor(test, device=device), labels)
        losses = [float(classification.detach()), float(classification.detach()),
                  hr.author_unsquared_aloss(aux, labels, torch.as_tensor(extended, device=device))]
        prediction_snapshot = {
            "native_logits": native_logits.detach().cpu(),
            "full_logits": full_logits.detach().cpu(),
            "native_probabilities": torch.softmax(native_logits.detach(), dim=1).cpu(),
            "full_probabilities": torch.softmax(full_logits.detach(), dim=1).cpu(),
            "native_prediction": native_logits.detach().argmax(dim=1).cpu(),
            "full_prediction": full_logits.detach().argmax(dim=1).cpu(),
        }
        metrics = {
            "epoch": int(epoch), "trn_auc": float(train_metrics["AUC"]),
            "trn_acc": float(train_metrics["ACC"]), "val_auc": float(val_metrics["AUC"]),
            "val_acc": float(val_metrics["ACC"]), "losses": losses,
            "classification_loss": float(classification.detach()),
            "darg_total_loss": float(base_total.detach()),
            "jsl_loss": float(jsl_total.detach()) if jsl is not None else 0.0,
            "jsl": {key: value for key, value in jsl_diag.items()
                    if isinstance(value, (int, float, dict))},
        }
        history.append(metrics)
        current_extra = {
            "train_members_sha256": sha_array(extended),
            "original_train_sha256": sha_array(original),
            "test_sha256": sha_array(test),
            "relation_pair_sha256": sha_object((pair.cpu(), same.cpu())),
            "jsl_legal_sha256": sha_array(legal),
            "jsl_residual_ratio_mean": metrics["jsl"].get("residual_ratio_mean", 0.0),
            "jsl_residual_ratio_max": metrics["jsl"].get("residual_ratio_max", 0.0),
            "prediction_snapshot": prediction_snapshot,
        }
        if metrics["val_acc"] > best_acc:
            best_acc = metrics["val_acc"]
            best_epoch = epoch
            wait = 0
            best = checkpoint_state(
                group, fold, epoch, model, optimizers, jsl, jsl_optimizer, spectrum,
                pair, same, extended, test, legal, best_epoch, best_acc, metrics,
                history, hr.historical.capture_rng_state(), current_extra)
            atomic_torch_save(output_dir / "best_checkpoints" / f"fold{fold:02d}.pt", best)
        else:
            wait += 1
        if epoch % 10 == 0 or epoch == MAX_EPOCHS or wait > WAIT_GT:
            latest = checkpoint_state(
                group, fold, epoch, model, optimizers, jsl, jsl_optimizer, spectrum,
                pair, same, extended, test, legal, best_epoch, best_acc, metrics,
                history, hr.historical.capture_rng_state(), current_extra)
            atomic_torch_save(output_dir / "latest_checkpoints" / f"fold{fold:02d}.pt", latest)
        if wait > WAIT_GT:
            break
    if best_epoch == 0:
        raise RuntimeError(f"no Best checkpoint was produced for {group} fold {fold}")
    # A final Latest always represents the actual terminal state, including a
    # terminal epoch that fell between the ten-epoch recovery points.
    latest = checkpoint_state(
        group, fold, epoch, model, optimizers, jsl, jsl_optimizer, spectrum,
        pair, same, extended, test, legal, best_epoch, best_acc, metrics,
        history, hr.historical.capture_rng_state(), {
            **current_extra, "terminal": True, "elapsed_seconds": time.time() - started,
        })
    atomic_torch_save(output_dir / "latest_checkpoints" / f"fold{fold:02d}.pt", latest)
    return {
        "group": group, "fold": fold, "best_epoch": best_epoch,
        "best_acc": best_acc, "latest_epoch": epoch,
        "parameter_audit": prepared["parameter_audit"],
    }


def _spawn_train_fold(arguments):
    group, fold, x_np, y_np, ids, splits, resume = arguments
    setup_determinism()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return train_fold(group, fold, x_np, y_np, ids, splits, device, resume=resume)


def train_all(groups, device, folds=FOLDS, resume=False, workers=1):
    x_np, y_np, ids, splits = load_data()
    outputs = []
    for group in groups:
        tasks = [(group, fold, x_np, y_np, ids, splits, resume) for fold in folds]
        if workers == 1:
            group_outputs = [_spawn_train_fold(task) for task in tasks]
        else:
            context = mp.get_context("spawn")
            group_outputs = []
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=context) as executor:
                futures = {executor.submit(_spawn_train_fold, task): task[1] for task in tasks}
                for future in as_completed(futures):
                    group_outputs.append(future.result())
                    print(json.dumps(group_outputs[-1], sort_keys=True), flush=True)
        group_outputs.sort(key=lambda item: item["fold"])
        outputs.extend(group_outputs)
        for item in group_outputs:
            if workers == 1:
                print(json.dumps(item, sort_keys=True), flush=True)
        if set(folds) == set(FOLDS):
            log_sha = write_group_log(group)
            print(json.dumps({"group": group, "author_log_sha256": log_sha,
                              "author_log_records": len(group_log_lines(group))}, sort_keys=True), flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train"), required=True)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--resume", action="store_true",
                        help="resume the selected folds from their verified Latest checkpoints")
    parser.add_argument("--workers", type=int, default=1,
                        help="spawned fold processes, as selected by the resource probe")
    args = parser.parse_args()
    setup_determinism()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.phase == "prepare":
        prepare_all(args.groups, device)
    else:
        if args.workers < 1:
            raise ValueError("--workers must be positive")
        train_all(args.groups, device, tuple(args.folds), resume=args.resume, workers=args.workers)


if __name__ == "__main__":
    main()
