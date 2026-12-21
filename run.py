import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(PROJECT_DIRECTORY)}

SCRIPTS = [
    "preparation/download.py",
    "preparation/flatten.py",
    "experiments/1_compare_models.py",
    "experiments/2_independence.py",
    "experiments/3_robustness.py",
    "experiments/4_contrasts.py",
]

print("[LOOP OPTIMIZATIONS] Boris Marinkovic")

missing = [script for script in SCRIPTS if not (PROJECT_DIRECTORY / script).is_file()]

if missing:
    sys.exit(f"[LOOP OPTIMIZATIONS] Missing scripts: {', '.join(missing)}")

(PROJECT_DIRECTORY / "data").mkdir(exist_ok = True)
(PROJECT_DIRECTORY / "results").mkdir(exist_ok = True)

total_start = time.time()

for number, script in enumerate(SCRIPTS, start = 1):
    print(f"\n[LOOP OPTIMIZATIONS] ({number}/{len(SCRIPTS)}) {script}", flush = True)

    start = time.time()
    
    result = subprocess.run([sys.executable, str(PROJECT_DIRECTORY / script)], cwd = PROJECT_DIRECTORY, env = ENV)

    if result.returncode != 0:
        sys.exit(f"\n[LOOP OPTIMIZATIONS] Fail: {script} (exit code {result.returncode})")

    print(f"[LOOP OPTIMIZATIONS] {script} done in {time.time() - start:.0f}s", flush = True)

print(f"\n[LOOP OPTIMIZATIONS] All scripts have been executed in {(time.time() - total_start) / 60:.1f} min")