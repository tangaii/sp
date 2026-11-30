from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ["G1", "G2", "G3", "G4", "G5", "G6"]
METHOD = {"G1": "A1", "G2": "A1", "G3": "A2", "G4": "A2", "G5": "A3", "G6": "A3"}
oof = pd.read_csv(ROOT / "results/oof_predictions.csv")
hist = pd.read_csv(ROOT / "results/historical_reference_oof.csv")
truth = oof.sort_values("index_0based").label.to_numpy(dtype=np.int64)
out = {"status": "PASS", "groups": {}}
for group in GROUPS:
    part = oof[oof.group == group].sort_values("index_0based")
    base = hist[hist.group == METHOD[group]].sort_values("index_0based")
    if not np.array_equal(part.index_0based.to_numpy(), base.index_0based.to_numpy()):
        raise RuntimeError(group)
    y = part.label.to_numpy(dtype=np.int64)
    old = base.full_prediction.to_numpy(dtype=np.int64)
    native = part.native_prediction.to_numpy(dtype=np.int64)
    full = part.full_prediction.to_numpy(dtype=np.int64)
    old_ok, native_ok, full_ok = old == y, native == y, full == y
    out["groups"][group] = {
        "historical_to_native_training_effect": {
            "changed": int(np.sum(old != native)), "corrected": int(np.sum(~old_ok & native_ok)),
            "harmed": int(np.sum(old_ok & ~native_ok)), "net": int(np.sum(native_ok) - np.sum(old_ok)),
        },
        "same_checkpoint_native_to_full_jsl_effect": {
            "changed": int(np.sum(native != full)), "corrected": int(np.sum(~native_ok & full_ok)),
            "harmed": int(np.sum(native_ok & ~full_ok)), "net": int(np.sum(full_ok) - np.sum(native_ok)),
        },
    }
(ROOT / "audits/mechanism_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
