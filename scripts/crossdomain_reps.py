# -*- coding: utf-8 -*-
"""Cross-domain replication: 4 additional independent seeds of the
baseline + RC1 pipeline on SEED and Sleep-EDF. Each repeat is archived to
outputs/{seed_main,sleep_main}_rep{i}/; resumable via markers.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
PY = sys.executable


def run_rep(script, src_dir, n_rep=4):
    src = os.path.join(ROOT, "outputs", src_dir)
    for i in range(1, n_rep + 1):
        rep = os.path.join(ROOT, "outputs", f"{src_dir}_rep{i}")
        done_mark = os.path.join(rep, "DONE")
        if os.path.exists(done_mark):
            continue
        for f in ("p1.done", "p2.done", "p3.done", "p4.done"):
            p = os.path.join(src, f)
            if os.path.exists(p):
                os.remove(p)
        r = subprocess.run([PY, "-X", "utf8", "-u", os.path.join(ROOT, "experiments", script)],
                           cwd=ROOT, capture_output=True, text=True)
        os.makedirs(rep, exist_ok=True)
        for f in ("rc1.json", "rc2.json", "baseline.json", "seed_champion.pt"):
            p = os.path.join(src, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(rep, f))
        open(done_mark, "w").write("ok")
        print(f"[rep] {src_dir} rep{i} done rc={r.returncode}", flush=True)


if __name__ == "__main__":
    run_rep("seed_main.py", "seed_main")
    run_rep("sleep_main.py", "sleep_main")
    print("ALL REPS DONE", flush=True)
