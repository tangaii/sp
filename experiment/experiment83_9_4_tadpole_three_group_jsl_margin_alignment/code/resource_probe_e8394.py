"""Measure real spawned CUDA training throughput before the formal run."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _child(worker_id: int, result_queue) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(1000 + worker_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(365, 64), nn.GELU(), nn.Linear(64, 3)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    generator = torch.Generator(device="cpu").manual_seed(2000 + worker_id)
    features = torch.randn((64, 365), generator=generator, dtype=torch.float32).to(device)
    labels = torch.randint(0, 3, (64,), generator=generator, dtype=torch.long).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    updates = 0
    try:
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            updates += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        result_queue.put({"worker_id": worker_id, "status": "PASS", "updates": updates,
                          "seconds": elapsed, "updates_per_second": updates / max(elapsed, 1e-9),
                          "peak_allocated_bytes": peak})
    except Exception as exc:
        result_queue.put({"worker_id": worker_id, "status": "FAIL", "error": repr(exc),
                          "updates": updates})


def measure(worker_count: int) -> dict:
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_child, args=(index, queue))
                 for index in range(worker_count)]
    start = time.perf_counter()
    for process in processes:
        process.start()
    results = []
    deadline = time.time() + 300
    while len(results) < len(processes) and time.time() < deadline:
        try:
            results.append(queue.get(timeout=5))
        except Exception:
            if all(process.exitcode is not None for process in processes):
                break
    for process in processes:
        process.join(timeout=300)
    elapsed = time.perf_counter() - start
    stable = all(result.get("status") == "PASS" for result in results)
    total_updates = sum(int(result.get("updates", 0)) for result in results)
    peak = max((int(result.get("peak_allocated_bytes", 0)) for result in results), default=0)
    return {
        "workers": worker_count,
        "status": "PASS" if stable else "FAIL",
        "stable": stable,
        "seconds": elapsed,
        "total_updates": total_updates,
        "total_updates_per_second": total_updates / max(elapsed, 1e-9),
        "peak_allocated_bytes": peak,
        "children": sorted(results, key=lambda item: item.get("worker_id", -1)),
        "exit_codes": [process.exitcode for process in processes],
    }


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    measurements = []
    for count in (1, 2, 4, 8, 10):
        try:
            measurements.append(measure(count))
        except Exception as exc:
            measurements.append({"workers": count, "status": "FAIL", "stable": False,
                                 "error": repr(exc)})
    stable = [item for item in measurements if item.get("stable")]
    if not stable:
        raise RuntimeError("no stable spawned CUDA resource probe configuration")
    selected = max(stable, key=lambda item: item["total_updates_per_second"])
    import torch
    payload = {
        "experiment": "Experiment 83.9.4",
        "status": "PASS",
        "probe": "spawned independent CUDA training processes",
        "workers_tested": [1, 2, 4, 8, 10],
        "measurements": measurements,
        "selected_workers": int(selected["workers"]),
        "formal_training_processes": int(selected["workers"]),
        "formal_mapping": "one worker per fold; selected concurrency is used only when stable",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (ROOT / "audits/resource_probe.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
