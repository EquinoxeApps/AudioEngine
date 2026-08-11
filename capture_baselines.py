#!/usr/bin/env python3
"""Capture pre-refactor baselines: render the current engine's stock configs
(300 s each) and analyze them with the noise-analysis tool. Saved under
baselines/ so post-refactor behavior can be checked for regressions."""
import json
import os
import subprocess
import sys

from app import BabyNoiseEngineOptimized

ANALYZER_PY = r"C:\Users\alexa\Desktop\noise-analysis\.venv\Scripts\python.exe"
ANALYZER = r"C:\Users\alexa\Desktop\noise-analysis\analysis.py"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines")
os.makedirs(OUT_DIR, exist_ok=True)

CONFIGS = [
    ("white_baby_standard", dict(noise_type="white", audience="baby", profile="standard")),
    ("white_baby_classic", dict(noise_type="white", audience="baby", profile="classic")),
    ("white_baby_tinnitus", dict(noise_type="white", audience="baby", profile="tinnitus")),
    ("white_adult_standard", dict(noise_type="white", audience="adult", profile="standard")),
    ("pink_baby", dict(noise_type="pink", audience="baby")),
    ("pink_adult", dict(noise_type="pink", audience="adult")),
    ("brown_classic_baby", dict(noise_type="brown", audience="baby", brown_variant="classic")),
    ("brown_deep_baby", dict(noise_type="brown", audience="baby", brown_variant="deep")),
    ("brown_classic_adult", dict(noise_type="brown", audience="adult", brown_variant="classic")),
    ("brown_deep_adult", dict(noise_type="brown", audience="adult", brown_variant="deep")),
    ("white_adult_classic", dict(noise_type="white", audience="adult", profile="classic")),
    ("white_adult_tinnitus", dict(noise_type="white", audience="adult", profile="tinnitus")),
]

for name, kw in CONFIGS:
    path = os.path.join(OUT_DIR, f"baseline_{name}.flac")
    if not os.path.exists(path):
        print(f"=== rendering {name} ===", flush=True)
        e = BabyNoiseEngineOptimized(duration_str="300 sec", seed=12345, **kw)
        e.generate_and_save_optimized(path)
    print(f"=== analyzing {name} ===", flush=True)
    json_path = os.path.join(OUT_DIR, f"baseline_{name}.json")
    if os.path.exists(json_path):
        print(f"skip analysis {name} (json exists)", flush=True)
        continue
    r = subprocess.run([ANALYZER_PY, ANALYZER, path], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"ANALYZER FAILED for {name}: {r.stderr}", flush=True)
        sys.exit(1)
    data = json.loads(r.stdout)
    with open(json_path, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"done {name}", flush=True)

print("ALL BASELINES CAPTURED", flush=True)
