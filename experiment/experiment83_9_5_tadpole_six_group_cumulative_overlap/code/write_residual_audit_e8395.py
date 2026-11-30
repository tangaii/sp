from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ["G1", "G2", "G3", "G4", "G5", "G6"]
METHOD = {"G1": "A1", "G2": "A1", "G3": "A2", "G4": "A2", "G5": "A3", "G6": "A3"}
records = {}
for group in GROUPS:
    method = METHOD[group]
    for fold in range(1, 11):
        p = ROOT / "groups" / group / "prepared" / f"fold{fold:02d}.pt"
        d = torch.load(p, map_location="cpu", weights_only=False)
        added = np.asarray(d.get("added_idx", []), dtype=np.int64)
        mask = np.asarray(d["jsl_added_residual_mask"], dtype=bool)
        if method == "A1":
            added_allowed = []
            expected = "no_jsl"
        elif method == "A2":
            added_allowed = mask[added].tolist() if added.size else []
            if added.size and any(added_allowed):
                raise RuntimeError(f"A2 added residual open {group} fold {fold}")
            expected = "new_additions_zero_historical_scope_preserved"
        else:
            added_allowed = mask[added].tolist() if added.size else []
            if added.size and not all(added_allowed):
                raise RuntimeError(f"A3 added residual closed {group} fold {fold}")
            expected = "new_additions_open"
        records[f"{group}/fold{fold:02d}"] = {
            "method_group": method, "added_idx": added.tolist(),
            "added_residual_allowed": added_allowed,
            "expected_behavior": expected,
            "mask_true_count": int(mask.sum()), "mask_false_count": int((~mask).sum()),
            "status": "PASS",
        }
payload = {
    "status": "PASS", "experiment": "Experiment 83.9.5", "tracks": records,
    "note": "For inherited A2/A3 folds, the E83.9.3 historical mask is retained. New additions are checked separately.",
}
(ROOT / "audits/residual_mask_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps({"status": "PASS", "tracks": len(records)}, indent=2))
