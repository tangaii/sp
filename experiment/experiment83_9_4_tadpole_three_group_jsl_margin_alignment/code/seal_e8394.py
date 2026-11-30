"""Create the immutable E83.9.4 formal-training seal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = "0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc"
SPLIT_SHA = "7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def files() -> dict[str, str]:
    selected = []
    for relative in ("code", "configs", "sources", "inputs"):
        selected.extend(path for path in (ROOT / relative).rglob("*")
                        if path.is_file() and "__pycache__" not in path.parts)
    selected.extend(ROOT / relative for relative in ("protocol.json", "data_manifest.json"))
    return {str(path.relative_to(ROOT)): sha(path)
            for path in sorted(selected) if path.is_file()}


def main() -> None:
    required = {
        "preflight": ROOT / "audits/preflight.json",
        "resource_probe": ROOT / "audits/resource_probe.json",
        "warmup_pairing": ROOT / "audits/warmup_pairing.json",
        "margin_alignment": ROOT / "audits/jsl_margin_alignment_audit.json",
        "source_review": ROOT / "audits/source_review.md",
    }
    for name, path in required.items():
        if not path.is_file():
            raise RuntimeError(f"missing {name} evidence")
    preflight = json.loads(required["preflight"].read_text())
    resource = json.loads(required["resource_probe"].read_text())
    margin = json.loads(required["margin_alignment"].read_text())
    if preflight.get("status") != "PASS":
        raise RuntimeError("preflight is not PASS")
    if resource.get("status") != "PASS" or not resource.get("selected_workers"):
        raise RuntimeError("resource probe is not PASS")
    if margin.get("status") != "PASS":
        raise RuntimeError("JSL margin alignment audit is not PASS")
    hashes = files()
    implementation = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    base = {
        "experiment": "Experiment 83.9.4",
        "status": "SEALED_BEFORE_TRAINING",
        "files": hashes,
        "implementation_sha256": implementation,
        "preflight_sha256": sha(required["preflight"]),
        "resource_probe_sha256": sha(required["resource_probe"]),
        "warmup_pairing_sha256": sha(required["warmup_pairing"]),
        "jsl_margin_alignment_sha256": sha(required["margin_alignment"]),
        "source_review_sha256": sha(required["source_review"]),
        "data_sha256": DATA_SHA,
        "split_sha256": SPLIT_SHA,
        "history_warmup_source": "E83.8.5.2-S02 reconstructed from seed with 10 true warmup epochs",
        "jsl_margin_alignment_repair": {
            "wrong_mask": "native_argmax != y",
            "wrong_gain": "true_class_margin(full, y) - true_class_margin(native, y)",
            "right_gain": "historical detached native Top-2 margin gain",
            "candidate_terms": "same wrong/right rule for spectral and complement candidates",
            "weights_and_temperature_unchanged": True,
        },
        "author_commit": "ba3b9446fa451fde6864d6555bdf324de0c4b64a",
        "e8393_commit": "948b4c4b10842107363421f54dde87093df75354",
        "training_authorized": True,
        "formal_training_folds": 30,
        "selected_spawn_workers": int(resource["selected_workers"]),
    }
    for group in ("A1", "A2", "A3"):
        payload = dict(base)
        payload["group_scope"] = [group]
        (ROOT / "audits" / f"training_seal_{group}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ROOT / "audits/training_seal.json").write_text(
        json.dumps({**base, "group_scope": ["A1", "A2", "A3"]},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": base["status"], "implementation_sha256": implementation,
                      "groups": ["A1", "A2", "A3"],
                      "selected_spawn_workers": resource["selected_workers"]}, indent=2))


if __name__ == "__main__":
    main()
