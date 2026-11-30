"""Launch and supervise the seven pre-audited independent training tracks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKS = [("G1", 8), ("G1", 9), ("G2", 8), ("G3", 8),
          ("G4", 9), ("G5", 8), ("G6", 9)]


def main():
    log_dir = ROOT / "logs" / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    children = []
    for group, fold in TRACKS:
        path = log_dir / f"{group}_fold{fold:02d}.stdout.log"
        stream = path.open("w", encoding="utf-8")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "0"
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        command = [sys.executable, str(ROOT / "code/run_e8395.py"), "--phase", "train",
                   "--groups", group, "--folds", str(fold)]
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, text=True)
        children.append({"group": group, "fold": fold, "pid": process.pid,
                         "command": command, "log": str(path),
                         "process": process, "stream": stream})
    started = time.time()
    (ROOT / "audits/training_launch.json").write_text(json.dumps({
        "status": "RUNNING", "started_unix": started,
        "gpu": "CUDA_VISIBLE_DEVICES=0", "workers": len(children),
        "tracks": [{key: value for key, value in child.items()
                    if key in ("group", "fold", "pid", "command", "log")} for child in children],
    }, indent=2), encoding="utf-8")
    last_report = 0
    while any(child["process"].poll() is None for child in children):
        time.sleep(30)
        now = time.time()
        if now - last_report >= 60:
            status = [{"group": child["group"], "fold": child["fold"],
                       "returncode": child["process"].poll()} for child in children]
            print(json.dumps({"elapsed_seconds": round(now - started), "tracks": status}), flush=True)
            last_report = now
    results = []
    for child in children:
        code = child["process"].returncode
        child["stream"].close()
        results.append({"group": child["group"], "fold": child["fold"],
                        "returncode": code, "log": child["log"]})
    payload = {"status": "PASS" if all(row["returncode"] == 0 for row in results) else "FAIL",
               "started_unix": started, "finished_unix": time.time(),
               "elapsed_seconds": time.time() - started, "workers": len(children),
               "tracks": results}
    (ROOT / "audits/training_launch.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
