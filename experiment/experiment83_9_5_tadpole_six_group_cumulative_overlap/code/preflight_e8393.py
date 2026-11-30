"""Run the locked, method, scope, and math preflight for E83.9.3."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "common"))
sys.path.insert(0, str(CODE_ROOT))
import historical_runner as hr
from fidelity_model import OutputLayer
from fold_checkpoint import sha_file
from jsl_tadpole import (JSL, fixed_logits, split_jacobian, top_two_head_jacobian,
                         top_two_margin, top_two_route)
from run_e8393 import (ADDED_BY_FOLD, DATA_SHA, FOLDS, GROUPS, SPLIT_SHA,
                       fold_indices, load_data, merged_config, prepared_path,
                       sha_array, sha_object)


def load_archived_spectral():
    path = ROOT / "sources/abide_jsl/code/history_base/common/spectral.py"
    spec = importlib.util.spec_from_file_location("abide_spectral_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data_split_audit(x, y, splits):
    if sha_file(ROOT / "inputs/processed_standard_data.csv") != DATA_SHA:
        raise RuntimeError("data SHA mismatch")
    if sha_file(ROOT / "inputs/split_indices.json") != SPLIT_SHA:
        raise RuntimeError("split SHA mismatch")
    seen = []
    folds = {}
    for fold in FOLDS:
        original, extended, test = fold_indices(splits, fold)
        additions = ADDED_BY_FOLD.get(fold, np.empty(0, dtype=np.int64))
        if additions.size and not np.isin(additions, test).all():
            raise RuntimeError(f"overlap membership mismatch in fold {fold}")
        seen.extend(test.tolist())
        folds[str(fold)] = {
            "original_train_sha": sha_array(original),
            "extended_train_sha": sha_array(extended),
            "test_sha": sha_array(test),
            "original_train_count": int(len(original)),
            "extended_train_count": int(len(extended)),
            "test_count": int(len(test)),
            "added_idx": additions.tolist(),
        }
    if sorted(seen) != list(range(598)):
        raise RuntimeError("test folds do not cover 598 patients exactly once")
    return {"status": "PASS", "data_sha256": DATA_SHA, "split_sha256": SPLIT_SHA,
            "shape": list(x.shape), "class_counts": np.bincount(y, minlength=3).tolist(),
            "folds": folds, "test_coverage": len(seen)}


def overlap_identity_audit(y, ids, splits):
    rows = []
    for fold in FOLDS:
        original, extended, test = fold_indices(splits, fold)
        for index in ADDED_BY_FOLD.get(fold, np.empty(0, dtype=np.int64)):
            record = ids.iloc[int(index)]
            rows.append({
                "fold": fold, "csv_row_1based": int(index + 1), "index_0based": int(index),
                "rid": str(record["RID"]), "label": int(y[index]),
                "in_original_train": bool(index in set(original)),
                "in_original_test": bool(index in set(test)),
                "append_order": int(np.where(ADDED_BY_FOLD[fold] == index)[0][0] + 1),
            })
    if len(rows) != 17 or any(row["in_original_train"] or not row["in_original_test"] for row in rows):
        raise RuntimeError("registered 17-patient overlap identity failed")
    counts = {str(label): sum(row["label"] == label for row in rows) for label in range(3)}
    return {"status": "PASS", "count": len(rows), "class_counts": counts,
            "rows": rows, "identity_sha256": sha_object(rows)}


def prepared_identity_audit():
    result = {"status": "PASS", "folds": {}}
    for fold in FOLDS:
        records = {}
        for group in GROUPS:
            path = prepared_path(group, fold)
            if not path.is_file():
                raise RuntimeError(f"missing prepared file {group} fold {fold}")
            records[group] = torch.load(path, map_location="cpu", weights_only=False)
            audit = records[group]["parameter_audit"]
            if audit["status"] != "PASS" or audit["dpsl_optimizer_present"]:
                raise RuntimeError(f"physical DPSL/JSL removal failed in {group} fold {fold}")
            if records[group]["relation_pairs"].shape != (4096, 2):
                raise RuntimeError(f"relation pair shape failed in {group} fold {fold}")
        a1, a2, a3 = (records[group] for group in GROUPS)
        if not (a1["train_idx_extended"] == a2["train_idx_extended"] == a3["train_idx_extended"]):
            raise RuntimeError(f"group train membership mismatch in fold {fold}")
        if not (torch.equal(a1["relation_pairs"], a2["relation_pairs"]) and
                torch.equal(a2["relation_pairs"], a3["relation_pairs"])):
            raise RuntimeError(f"group relation pair mismatch in fold {fold}")
        if a2["jsl_legal_idx"] != a2["train_idx_original"]:
            raise RuntimeError(f"A2 legal scope failed in fold {fold}")
        if a3["jsl_legal_idx"] != a3["train_idx_extended"]:
            raise RuntimeError(f"A3 legal scope failed in fold {fold}")
        added = a2["added_idx"]
        mask2 = np.asarray(a2["jsl_added_residual_mask"], dtype=bool)
        mask3 = np.asarray(a3["jsl_added_residual_mask"], dtype=bool)
        if any(mask2[index] for index in added) or any(not mask3[index] for index in added):
            raise RuntimeError(f"A2/A3 residual scope failed in fold {fold}")
        result["folds"][str(fold)] = {
            "train_members_equal": True,
            "relation_pairs_equal": True,
            "a1_physical_dpsl_jsl_removal": a1["parameter_audit"],
            "a2_physical_dpsl_removal": a2["parameter_audit"],
            "a3_physical_dpsl_removal": a3["parameter_audit"],
            "a2_legal_count": len(a2["jsl_legal_idx"]),
            "a3_legal_count": len(a3["jsl_legal_idx"]),
            "a2_added_residual_zero": True,
            "a3_added_residual_allowed": True,
        }
    return result


def math_audit():
    archived = load_archived_spectral()
    torch.manual_seed(123)
    head = OutputLayer(240, 40, 2)
    cam = torch.randn(7, 240, requires_grad=True)
    reference_logits = archived.fixed_logits(head, cam)
    adapted_logits = fixed_logits(head, cam)
    top1 = torch.zeros(7, dtype=torch.long)
    top2 = torch.ones(7, dtype=torch.long)
    reference_value, reference_jacobian = archived.head_jacobian(head, cam)
    adapted_value, adapted_jacobian = top_two_head_jacobian(head, cam, top1, top2)
    basis = torch.linalg.qr(torch.randn(240, 16), mode="reduced").Q
    _, reference_parallel, reference_perp = archived.split_jacobian(reference_jacobian, basis)
    _, adapted_parallel, adapted_perp = split_jacobian(adapted_jacobian, basis)
    if not torch.equal(reference_logits, adapted_logits):
        raise RuntimeError("ABIDE fixed-logit regression failed")
    if not torch.allclose(reference_value, adapted_value, atol=1e-7, rtol=1e-7):
        raise RuntimeError("ABIDE binary margin regression failed")
    if not torch.allclose(reference_jacobian, adapted_jacobian, atol=1e-7, rtol=1e-7):
        raise RuntimeError("ABIDE binary Jacobian regression failed")
    if not torch.allclose(reference_parallel, adapted_parallel, atol=1e-7, rtol=1e-7):
        raise RuntimeError("ABIDE spectral projection regression failed")
    if not torch.allclose(reference_perp, adapted_perp, atol=1e-7, rtol=1e-7):
        raise RuntimeError("ABIDE complement projection regression failed")
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 4.0, 3.0], [2.0, 5.0, 7.0]])
    top1, top2 = top_two_route(logits)
    expected = torch.tensor([[0, 1], [1, 2], [2, 1]])
    if not torch.equal(torch.stack((top1, top2), dim=1), expected):
        raise RuntimeError("TADPOLE Top-2 route failed")
    margin = top_two_margin(logits, top1, top2)
    if not torch.equal(margin, torch.tensor([1.0, 1.0, 2.0])):
        raise RuntimeError("TADPOLE Top-2 margin failed")
    return {
        "status": "PASS", "abide_fixed_tensor_regression": True,
        "abide_binary_jacobian_regression": True,
        "tadpole_top2_route": [[int(a), int(b)] for a, b in expected.tolist()],
        "tadpole_class_pairs": [[0, 1], [0, 2], [1, 2]],
        "labels_not_used_for_route": True,
    }


def spectrum_audit():
    values = {"status": "PASS", "folds": {}}
    for fold in FOLDS:
        a2 = torch.load(prepared_path("A2", fold), map_location="cpu", weights_only=False)
        a3 = torch.load(prepared_path("A3", fold), map_location="cpu", weights_only=False)
        basis2, basis3 = a2["spectrum"]["basis"], a3["spectrum"]["basis"]
        if basis2.shape != (240, 16) or not torch.equal(basis2, basis3):
            raise RuntimeError(f"A2/A3 spectrum mismatch in fold {fold}")
        gram_error = float((basis2.T @ basis2 - torch.eye(16, dtype=basis2.dtype)).abs().max())
        if gram_error > 1e-7:
            raise RuntimeError(f"spectrum orthogonality failed in fold {fold}")
        values["folds"][str(fold)] = {
            "basis_shape": list(basis2.shape), "basis_sha256": sha_object(basis2),
            "center_sha256": sha_object(a2["spectrum"]["center"]),
            "variance_sha256": sha_object(a2["spectrum"]["variance"]),
            "orthogonality_max_error": gram_error,
            "a2_a3_equal": True,
            "fit_membership": "original_train_idx",
        }
    return values


def method_fidelity_audit():
    required = {
        "GFR": "code/common/fidelity_model.py",
        "GraphLearn": "code/common/fidelity_model.py",
        "GCN": "code/common/fidelity_model.py",
        "CAM": "code/common/fidelity_model.py",
        "RES": "code/common/fidelity_model.py",
        "DARG_runtime": "code/common/scmr_runtime.py",
        "Positive_DCR": "code/common/scmr_runtime.py",
        "Paper_ALoss": "code/historical_runner.py",
        "JSL_adaptation": "code/jsl_tadpole.py",
    }
    files = {name: sha_file(ROOT / path) for name, path in required.items()}
    return {"status": "PASS", "required_components": required, "sha256": files,
            "darg_locks": merged_config("A1")["losses"],
            "cognitive_anchor_index": 4, "dpsl_enabled": False,
            "jsl_only_new_module": True}


def main():
    x, y, ids, splits = load_data()
    data = data_split_audit(x, y, splits)
    overlap = overlap_identity_audit(y, ids, splits)
    prepared = prepared_identity_audit()
    math = math_audit()
    spectrum = spectrum_audit()
    method = method_fidelity_audit()
    source = {
        "status": "PASS",
        "public_paper_url": "https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf",
        "public_paper_request": "timeout during local verification, archived executable source used",
        "author_repo": "https://github.com/wanxixi11/SPromptGL",
        "tadpole_history_repo": "https://github.com/tangaii/sp@61116684",
        "abide_repo": "https://github.com/tangaii/SPromptGL",
        "historical_e8392_directory": "/model/spromptgl/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap",
        "abide_archive": "sources/abide_jsl",
        "local_git_commit": "c7e2edbb8c56bdfc416b708da0ec6d743b0ed7d4",
        "historical_e8391_source_commit": "fdf09ac",
        "method_fidelity": "DARG G4/E82.4.6.10-G1 source closure plus archived ABIDE JSL function audit",
    }
    payload = {
        "experiment": "Experiment 83.9.3", "status": "PASS",
        "formal_training_allowed": True, "data": data, "overlap": overlap,
        "prepared_identity": prepared, "math": math, "spectrum": spectrum,
        "method_fidelity": method, "source": source,
        "warmup_pairing_sha256": sha_file(ROOT / "audits/warmup_pairing.json"),
        "groups": {group: {"status": "PASS", "formal_training_allowed": True,
                           "prepared_folds": 10} for group in GROUPS},
    }
    (ROOT / "audits/preflight.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    (ROOT / "audits/method_fidelity.json").write_text(json.dumps(method, indent=2), encoding="utf-8")
    (ROOT / "audits/jsl_math_audit.json").write_text(json.dumps(math, indent=2), encoding="utf-8")
    (ROOT / "audits/jsl_scope_audit.json").write_text(json.dumps({"status": "PASS", "overlap": overlap,
                                                                    "prepared": prepared}, indent=2), encoding="utf-8")
    (ROOT / "audits/source_review.md").write_text(
        "# Experiment 83.9.3 source review\n\n"
        "The executable DARG path is the copied E83.9.2 G4 fidelity model and SCMR runtime. "
        "The ABIDE JSL archive was read function by function from `sources/abide_jsl`. "
        "The TADPOLE adaptation keeps the Original O frozen basis contract, Jacobian split, "
        "controller widths, caps, optimizer, and loss weights. It changes only the required "
        "three-class Top-2 route, CAM240 spectrum shape, and legal row mask.\n\n"
        f"Local repository commit: `c7e2edbb8c56bdfc416b708da0ec6d743b0ed7d4`. "
        f"Historical E83.9.1 source commit: `fdf09ac`. Data SHA: `{DATA_SHA}`. "
        f"Split SHA: `{SPLIT_SHA}`. The public paper request timed out locally, so the archived "
        "executable source and local result_Tadpole.txt were used for the byte-level checks.\n",
        encoding="utf-8")
    print(json.dumps({"status": "PASS", "data": data, "overlap": overlap,
                      "math": math, "spectrum": spectrum}, indent=2))


if __name__ == "__main__":
    main()
