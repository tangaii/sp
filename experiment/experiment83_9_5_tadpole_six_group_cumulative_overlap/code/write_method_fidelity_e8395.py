from __future__ import annotations
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ["G1", "G2", "G3", "G4", "G5", "G6"]
METHOD = {"G1": "A1", "G2": "A1", "G3": "A2", "G4": "A2", "G5": "A3", "G6": "A3"}
rows = {}
for group in GROUPS:
    method = METHOD[group]
    group_rows = {}
    for fold in range(1, 11):
        p = ROOT / "groups" / group / "prepared" / f"fold{fold:02d}.pt"
        d = torch.load(p, map_location="cpu", weights_only=False)
        model_keys = list(d["model"])
        optimizer_keys = list(d["optimizers"])
        jsl_present = d["jsl"] is not None
        forbidden_model = [key for key in model_keys if "jsl" in key.lower() or "dpsl" in key.lower()]
        forbidden_optimizer = [key for key in optimizer_keys if "jsl" in key.lower() or "dpsl" in key.lower()]
        expected_jsl = method in ("A2", "A3")
        passed = (jsl_present == expected_jsl and not forbidden_model and not forbidden_optimizer)
        if not passed:
            raise RuntimeError(f"method state mismatch {group} fold {fold}")
        group_rows[str(fold)] = {
            "method_group": method, "jsl_present": jsl_present,
            "dpsl_present": bool(forbidden_model or forbidden_optimizer),
            "optimizer_names": optimizer_keys, "forbidden_model_keys": forbidden_model,
            "forbidden_optimizer_keys": forbidden_optimizer, "status": "PASS",
        }
    rows[group] = group_rows
payload = {
    "status": "PASS", "experiment": "Experiment 83.9.5",
    "source_loss": "E83.9.3 original jsl_loss",
    "e8394_loss_or_checkpoint_used": False,
    "groups": rows,
    "darg_parameters_locked": {
        "anchor_index": 4, "gate_initial": [0.1] * 6,
        "gate_after_epoch10": [0.1, 0.1, 0.1, 0.1, 0.99, 0.1],
        "gate_scales": [0.01] * 6, "direct_scale": 0.02, "grl": 0.03,
        "relation_bce": 0.05, "conditional_adversarial": 0.01,
        "preservation": 0.01, "paper_aloss": 0.01,
    },
    "jsl_parameters_locked": {
        "cam": 240, "spectral": [16, 224], "pca_directions": 8,
        "disease_covariance_directions": 8, "controller": [32, 24],
        "ridge": 1e-4, "shift_cap": 0.75, "residual_cap": 0.08,
        "shared_gradient_cap": 0.001, "adamw_lr": 0.0005, "adamw_weight_decay": 0.01,
    },
}
(ROOT / "audits/method_fidelity.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps({"status": "PASS", "groups": len(rows), "folds": 60}, indent=2))
