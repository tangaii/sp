"""Create the immutable pre-training source and input receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files():
    selected = []
    for relative in ("code", "configs", "sources", "inputs"):
        selected.extend(path for path in (ROOT / relative).rglob("*")
                        if path.is_file() and "__pycache__" not in path.parts)
    selected.extend(ROOT / relative for relative in ("protocol.json",))
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(selected) if path.is_file()}


def main():
    hashes = files()
    implementation = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    preflight = ROOT / "audits/preflight.json"
    resource = ROOT / "audits/resource_probe.json"
    warmup = ROOT / "audits/warmup_pairing.json"
    if not preflight.is_file() or not resource.is_file() or not warmup.is_file():
        raise RuntimeError("preflight evidence is incomplete")
    if json.loads(preflight.read_text())["status"] != "PASS":
        raise RuntimeError("preflight is not PASS")
    for group in ("A1", "A2", "A3"):
        payload = {
            "experiment": "Experiment 83.9.3",
            "status": "SEALED_BEFORE_TRAINING",
            "group_scope": [group],
            "files": hashes,
            "implementation_sha256": implementation,
            "preflight_sha256": sha(preflight),
            "resource_probe_sha256": sha(resource),
            "warmup_pairing_sha256": sha(warmup),
            "data_sha256": "0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc",
            "split_sha256": "7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5",
            "training_authorized": True,
        }
        (ROOT / "audits" / f"training_seal_{group}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "SEALED_BEFORE_TRAINING", "implementation_sha256": implementation,
                      "groups": ["A1", "A2", "A3"]}, indent=2))


if __name__ == "__main__":
    main()
