#!/usr/bin/env python3
"""Run every server experiment, then bundle results for return.

Produces:
  results/*.json          raw results per experiment
  figures/                (copied/generated if matplotlib available)
  logs/run_all.log        console log (also printed)
  environment.txt         python/package/GPU info
  qrpsm-server-results.zip  all of the above, ready to send back
Usage: python3 scripts/run_all_server.py [--quick]
"""
import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, environment_info  # noqa: E402

SCRIPTS = ["scaling.py", "noise.py", "sweep.py", "ablation_long.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke-test sizes only")
    args = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "logs" / "run_all.log"
    env = environment_info()
    (ROOT / "environment.txt").write_text(json.dumps(env, indent=2))
    print(json.dumps({k: v for k, v in env.items()
                      if k != "nvidia_smi"}, indent=2))
    t0 = time.time()
    with open(log_path, "w") as log:
        for script in SCRIPTS:
            cmd = [sys.executable, str(ROOT / "scripts" / script)]
            if args.quick:
                cmd.append("--quick")
            print(f"\n===== {script} =====", flush=True)
            log.write(f"\n===== {script} =====\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            proc.wait()
            log.write(f"[exit code {proc.returncode}]\n")
            if proc.returncode != 0:
                print(f"WARNING: {script} exited {proc.returncode}; "
                      "continuing with remaining scripts")
        log.write(f"\ntotal wall seconds: {time.time() - t0:.1f}\n")
    zip_path = ROOT / "qrpsm-server-results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["results", "figures", "logs"]:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(ROOT))
        zf.write(ROOT / "environment.txt", "environment.txt")
    print(f"\nDone in {time.time() - t0:.1f}s. Return this file: {zip_path}")


if __name__ == "__main__":
    main()
