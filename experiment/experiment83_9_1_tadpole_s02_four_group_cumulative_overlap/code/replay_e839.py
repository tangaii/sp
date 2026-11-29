"""Independent checkpoint replay and deterministic next-step audit for E83.9."""
from __future__ import annotations

import hashlib
import json
import sys
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "common"))
import run_e8385 as runner


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_state(value) -> str:
    return runner.sha_object(value)


def load_model(group: str, fold: int, state: dict, config: dict, device: torch.device):
    model = runner.build_model(config, fold, device, spectral_stats=state["spectral_stats"])
    optimizers, optimizer_config = runner.make_optimizers(model, config, formal=True)
    model.load_state_dict(state["model"], strict=True)
    if optimizer_config != state["optimizer_config"]:
        raise RuntimeError(f"Optimizer configuration differs for {group} fold {fold}")
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(state["optimizers"][name])
    if model.darg is not None:
        model.darg.enter_positive_dcr()
    return model, optimizers


def _numpy_prob(logp: torch.Tensor) -> np.ndarray:
    return logp.exp().detach().cpu().numpy()


def run_fold(group: str, fold: int, x: torch.Tensor, labels: torch.Tensor,
             y_np: np.ndarray, device: torch.device) -> dict:
    config = runner.group_config(group)
    audit_path = ROOT / "groups" / group / "audits" / f"fold{fold:02d}.json"
    best_path = ROOT / "groups" / group / "best_checkpoints" / f"fold{fold:02d}.pt"
    latest_path = ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt"
    audit = json.loads(audit_path.read_text())
    best_sha = sha_file(best_path)
    latest_sha = sha_file(latest_path)
    if best_sha != audit["checkpoint_sha256"] or latest_sha != audit["latest_sha256"]:
        raise RuntimeError(f"Checkpoint SHA mismatch for {group} fold {fold}")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    latest = torch.load(latest_path, map_location="cpu", weights_only=False)
    if best.get("prediction_sha256") != audit["prediction_sha256"]:
        raise RuntimeError(f"Best prediction identity is missing for {group} fold {fold}")
    model, _ = load_model(group, fold, best, config, device)
    train_t = torch.as_tensor(best["extended_train_idx"], dtype=torch.long, device=device)
    dpsl_t = torch.as_tensor(best["dpsl_legal_idx"], dtype=torch.long, device=device)
    pair = best["relation_pairs"].to(device)
    same = best["relation_targets"].to(device)
    model.eval()
    with torch.no_grad():
        full_logp, full_aux = model(x, labels, train_t, pair, same,
                                    dpsl_enabled=True, dpsl_idx=dpsl_t)
        native_logp, native_aux = model(x, labels, train_t, pair, same,
                                        dpsl_enabled=False, dpsl_idx=dpsl_t)
        off_logp, off_aux = model(x, labels, train_t, pair, same,
                                  dpsl_enabled=True, dpsl_intervention="residual_off",
                                  dpsl_idx=dpsl_t)
    full_prob = _numpy_prob(full_logp)
    native_prob = _numpy_prob(native_logp)
    off_prob = _numpy_prob(off_logp)
    full_pred = full_logp.argmax(1).detach().cpu().numpy()
    native_pred = native_logp.argmax(1).detach().cpu().numpy()
    off_pred = off_logp.argmax(1).detach().cpu().numpy()
    residual = full_aux.get("dpsl", {}).get("residual")
    residual_ratio = full_aux.get("dpsl", {}).get("residual_ratio")
    if residual is None:
        residual = torch.zeros_like(native_aux["cam"])
    if residual_ratio is None:
        residual_ratio = torch.zeros(len(full_pred), device=device)
    residual_norm = residual.detach().norm(dim=1).cpu().numpy()
    residual_ratio_np = residual_ratio.detach().cpu().numpy()
    native_full_equal = bool(torch.equal(off_logp, native_logp))
    residual_mask = np.asarray(best.get("dpsl_excluded_rows", []), dtype=np.int64)
    if group == "G1" and residual_mask.size:
        if not np.array_equal(residual[torch.as_tensor(residual_mask, device=device)].detach().cpu().numpy(),
                              np.zeros_like(residual[torch.as_tensor(residual_mask, device=device)].detach().cpu().numpy())):
            raise RuntimeError(f"G1 residual is nonzero for {group} fold {fold}")
        if not torch.equal(full_logp[torch.as_tensor(residual_mask, device=device)],
                           native_logp[torch.as_tensor(residual_mask, device=device)]):
            raise RuntimeError(f"G1 Full/Native mismatch for {group} fold {fold}")
    if not native_full_equal:
        raise RuntimeError(f"Residual-Off did not restore Native for {group} fold {fold}")

    pred_path = ROOT / "groups" / group / "predictions" / f"fold{fold:02d}.csv"
    stored = pd.read_csv(pred_path).set_index("sample_index")
    test_rows = np.asarray(best["test_idx"], dtype=np.int64)
    for row in test_rows:
        if row not in stored.index:
            raise RuntimeError(f"Stored prediction is missing row {row} for {group} fold {fold}")
    stored_pred = stored.loc[test_rows, "pred_label"].to_numpy(np.int64)
    if not np.array_equal(stored_pred, full_pred[test_rows]):
        raise RuntimeError(f"Best replay prediction differs for {group} fold {fold}")
    stored_prob = stored.loc[test_rows, ["prob_NC", "prob_MCI", "prob_AD"]].to_numpy(float)
    if not np.allclose(stored_prob, full_prob[test_rows], atol=2e-6, rtol=0.0):
        raise RuntimeError(f"Best replay probability differs for {group} fold {fold}")

    target_rows = np.asarray(best.get("added_idx", []), dtype=np.int64)
    target_records = []
    for row in target_rows:
        target_records.append({
            "group": group, "fold": int(fold), "sample_index": int(row),
            "native_pred": int(native_pred[row]), "full_pred": int(full_pred[row]),
            "residual_off_pred": int(off_pred[row]),
            "native_prob_NC": float(native_prob[row, 0]),
            "native_prob_MCI": float(native_prob[row, 1]),
            "native_prob_AD": float(native_prob[row, 2]),
            "full_prob_NC": float(full_prob[row, 0]),
            "full_prob_MCI": float(full_prob[row, 1]),
            "full_prob_AD": float(full_prob[row, 2]),
            "residual_ratio": float(residual_ratio_np[row]),
            "residual_l2": float(residual_norm[row]),
            "allowed": bool(row not in residual_mask),
        })

    def next_step_hashes(state: dict):
        model, opts = load_model(group, fold, state, config, device)
        def reset_nonpersistent_diagnostics():
            if model.darg is not None:
                for graph in model.gfr.graphs:
                    for attribute in ("score431", "last_score", "last_mask"):
                        if hasattr(graph, attribute):
                            delattr(graph, attribute)
                model.darg.core.last = {}

        def step():
            reset_nonpersistent_diagnostics()
            model.load_state_dict(state["model"], strict=True)
            for name, optimizer in opts.items():
                optimizer.load_state_dict(copy.deepcopy(state["optimizers"][name]))
            runner.historical.restore_rng(state["rng"])
            model.train()
            runner.zero_optimizers(opts)
            _, aux = model(x, labels, train_t, pair, same, dpsl_enabled=True,
                           dpsl_idx=dpsl_t)
            kind = runner.active_supervision_kind(config, int(state["epoch"]) + 1)
            coefficient = runner.configured_supervision_coefficient(config)
            _, historical_total, _, _ = runner.historical_loss(
                aux, labels, train_t, model, kind, coefficient)
            runner.dpsl_optimizer_step(model, opts, historical_total,
                                       aux["scmr_objectives"],
                                       float(config.get("dpsl_shared_cap", 0.001)))
            return (sha_state(model.state_dict()),
                    sha_state({name: opt.state_dict() for name, opt in opts.items()}),
                    sha_state(runner.historical.capture_rng_state()))
        first = step()
        second = step()
        del model, opts
        return first, second

    next_first, next_second = next_step_hashes(latest)
    replay = {
        "group": group, "fold": int(fold), "status": "PASS",
        "best_checkpoint": str(best_path), "best_sha256": best_sha,
        "latest_checkpoint": str(latest_path), "latest_sha256": latest_sha,
        "audit_checkpoint_sha256": audit["checkpoint_sha256"],
        "audit_latest_sha256": audit["latest_sha256"],
        "prediction_replay_exact": True,
        "prediction_probability_max_abs": float(np.max(np.abs(stored_prob - full_prob[test_rows]))),
        "residual_off_exact_native": native_full_equal,
        "residual_off_native_logit_max_abs": float((off_logp - native_logp).abs().max()),
        "g1_mask_exact": bool(group != "G1" or not residual_mask.size or (
            torch.count_nonzero(residual[torch.as_tensor(residual_mask, device=device)]) == 0 and
            torch.equal(full_logp[torch.as_tensor(residual_mask, device=device)],
                        native_logp[torch.as_tensor(residual_mask, device=device)]))),
        "target_rows": target_records,
        "latest_restore": {
            "model_state_loaded": True, "optimizer_state_loaded": True,
            "epoch": int(latest["epoch"]),
            "rng_sha256": sha_state(latest["rng"]),
        },
        "deterministic_next_step": {
            "state_hash_1": next_first[0], "state_hash_2": next_second[0],
            "optimizer_hash_1": next_first[1], "optimizer_hash_2": next_second[1],
            "rng_hash_1": next_first[2], "rng_hash_2": next_second[2],
            "exact": next_first == next_second,
        },
        "source_seal": {
            "checkpoint_implementation_sha256": audit["implementation_sha256"],
            "training_seal_epoch_execution_sha256": json.loads(
                (ROOT / "audits/training_seal_epoch_execution.json").read_text()
            )["implementation_sha256"],
            "training_seal_g2_sha256": json.loads(
                (ROOT / "audits/training_seal_g2.json").read_text()
            )["implementation_sha256"],
            "matches_registered_seal": bool(
                audit["implementation_sha256"] == (
                    json.loads((ROOT / "audits/training_seal_epoch_execution.json").read_text())["implementation_sha256"]
                    if group == "G1" else
                    json.loads((ROOT / "audits/training_seal_g2.json").read_text())["implementation_sha256"]
                )
            ),
        },
    }
    return replay


def main():
    runner.configure_worker()
    x_np, y_np, _, _ = runner.load_data()
    device = torch.device("cuda:0")
    x = torch.from_numpy(x_np).to(device)
    labels = torch.from_numpy(y_np).long().to(device)
    reports = []
    for group in ("G1", "G2"):
        for fold in (7, 10):
            print(f"replay {group} fold {fold:02d}", flush=True)
            reports.append(run_fold(group, fold, x, labels, y_np, device))
    out = {"experiment": "Experiment 83.9", "status": "PASS", "folds": reports}
    (ROOT / "audits/checkpoint_replay.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
    print("CHECKPOINT_REPLAY_PASS")


if __name__ == "__main__":
    main()
