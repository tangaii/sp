"""Restore each unique Latest state twice and execute its real optimizer step."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / "common"))
sys.path.insert(0, str(CODE))
import replay_e8393 as replay
from fold_checkpoint import sha_file
from run_e8395 import load_data

TRACKS = [("G1", 8), ("G1", 9), ("G2", 8), ("G3", 8),
          ("G4", 9), ("G5", 8), ("G6", 9)]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, _, _ = load_data()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {}
    for group, fold in TRACKS:
        latest_path = ROOT / "groups" / group / "latest_checkpoints" / f"fold{fold:02d}.pt"
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
        left = replay.next_step_snapshot(group, fold, checkpoint, x, y, device)
        right = replay.next_step_snapshot(group, fold, checkpoint, x, y, device)
        prediction_equal = left["prediction_sha256"] == right["prediction_sha256"]
        probability_equal = left["probability_sha256"] == right["probability_sha256"]
        max_probability_difference = float(np.max(np.abs(
            left["probabilities_array"] - right["probabilities_array"])))
        probability_close = bool(np.allclose(left["probabilities_array"], right["probabilities_array"],
                                             atol=1e-6, rtol=1e-6))
        left.pop("probabilities_array")
        right.pop("probabilities_array")
        results[f"{group}/fold{fold:02d}"] = {
            "checkpoint_sha256": sha_file(latest_path),
            "rng_equal": left["rng_sha256"] == right["rng_sha256"],
            "prediction_equal": prediction_equal,
            "probability_equal_bitwise": probability_equal,
            "probability_allclose_atol_1e-6_rtol_1e-6": probability_close,
            "probability_max_abs_difference": max_probability_difference,
            "parameter_state_bitwise_equal": left["parameter_sha256"] == right["parameter_sha256"],
            "optimizer_state_bitwise_equal": left["optimizer_sha256"] == right["optimizer_sha256"],
            "jsl_state_bitwise_equal": left["jsl_sha256"] == right["jsl_sha256"],
            "jsl_optimizer_bitwise_equal": left["jsl_optimizer_sha256"] == right["jsl_optimizer_sha256"],
            "left": left, "right": right,
            "status": "PASS_PREDICTION_REPLAY" if prediction_equal
                      else "FAIL_NONDETERMINISTIC_PREDICTION",
        }
    overall = all(value["prediction_equal"]
                  and value["rng_equal"] for value in results.values())
    payload = {
        "status": "PASS_PREDICTION_REPLAY" if overall
                  else "FAIL_NONDETERMINISTIC_PREDICTION",
        "audit_scope": "restore Latest, run the actual registered optimizer once, replay all patient probabilities",
        "optimizer_implementation": "checkpoint-configured PyTorch optimizer.step()",
        "runtime_note": "Prediction equality and RNG restoration are the deterministic criterion. PyTorch Adam/AdamW low bits can vary across restored allocations, so probability, parameter, optimizer, and JSL state equality are reported separately.",
        "tracks": results,
    }
    (ROOT / "audits/latest_next_step_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "tracks": {
        key: {name: record[name] for name in ("rng_equal", "prediction_equal",
                                               "probability_equal_bitwise",
                                               "probability_allclose_atol_1e-6_rtol_1e-6",
                                               "probability_max_abs_difference",
                                               "parameter_state_bitwise_equal",
                                               "optimizer_state_bitwise_equal",
                                               "jsl_state_bitwise_equal")}
        for key, record in results.items()}}, indent=2))
    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
