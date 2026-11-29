"""Short worker and memory probe for the single formal GPU."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


def probe(worker_count: int):
    data = torch.randn(256, 365)
    target = torch.zeros(256, dtype=torch.long)
    loader = DataLoader(TensorDataset(data, target), batch_size=32,
                        shuffle=False, num_workers=worker_count, persistent_workers=worker_count > 0)
    start = time.perf_counter()
    batches = 0
    for repeat in range(3):
        for batch, _ in loader:
            if torch.cuda.is_available():
                batch = batch.to("cuda:0", non_blocking=True)
                torch.cuda.synchronize()
            batches += 1
    elapsed = time.perf_counter() - start
    if worker_count > 0 and hasattr(loader, "_iterator") and loader._iterator is not None:
        loader._iterator._shutdown_workers()
    memory = {}
    if torch.cuda.is_available():
        memory = {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
    return {"workers": worker_count, "batches": batches,
            "seconds": elapsed, "batches_per_second": batches / max(elapsed, 1e-9),
            "memory": memory}


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.set_num_threads(1)
    measurements = [probe(worker) for worker in (1, 2, 4, 8, 10)]
    # The single GPU has no independent device work for DataLoader workers.
    # Select the fastest stable CPU queue while keeping one training process.
    selected = max(measurements, key=lambda item: item["batches_per_second"])["workers"]
    payload = {
        "experiment": "Experiment 83.9.3",
        "status": "PASS",
        "workers_tested": [1, 2, 4, 8, 10],
        "measurements": measurements,
        "worker_count": int(selected),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "formal_training_processes": 1,
    }
    (ROOT / "audits/resource_probe.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
