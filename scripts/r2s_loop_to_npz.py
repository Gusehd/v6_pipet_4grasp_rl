"""실기 loop csv (deg·mA·hPa, run_push_tip.py) -> real2sim_probe.py --real / r2s_fit_pipette.py --q 형식 npz (rad).
deg -> rad 는 bundle.json 의 관절별 deg_per_rad (손 단위가 일반 각도가 아님). 촉각 18 = P1..P3 순서 그대로 (12-14 분석과 같음).
    python scripts/r2s_loop_to_npz.py <loop.csv> <out.npz> [--phase 대기]   # phase 를 주면 그 구간 행만
"""
import csv
import json
import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
phase = sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else None
dpr = np.array(json.load(open(os.path.join(os.path.dirname(__file__), "..", "deploy/bundles/P4H_d2_S/bundle.json")))["deg_per_rad"])
rows = [r for r in csv.DictReader(open(src, encoding="utf-8")) if phase is None or r["phase"] == phase]
F = ["Thumb", "Index", "Middle", "Ring", "Pinky", "Palm"]
col = lambda pre, n: np.array([[float(r[f"{pre}{i}"]) for i in range(n)] for r in rows])
d = {"q": col("q_deg_", 20) / dpr, "current": col("cur_ma_", 20),
     "tactile": np.array([[float(r[f"hpa_{f}_P{p}"]) for f in F for p in (1, 2, 3)] for r in rows]),
     "t": np.array([float(r["t"]) for r in rows]), "wall": np.array([float(r["wall"]) for r in rows])}
if "goal_deg_0" in rows[0]:
    d["target"] = col("goal_deg_", 20) / dpr
np.savez(out, **d)
print(f"[loop2npz] {out}: {len(rows)} 행{' (' + phase + ')' if phase else ''}, q 엄지 J04 {np.degrees(d['q'][:, 3]).mean():.1f}°")
