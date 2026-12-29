"""12-17: 밀림 기준을 완화하면 성공률이 어떻게 되나 (p4_traj 궤적에서 다시 셈). 20 Hz 기록이라 '0.1 s 유지' = 연속 2 step 근사.
    python scripts/relax_sweep_1217.py <npz> [<npz> ...]"""
import sys, warnings
import numpy as np
from scipy.spatial.transform import Rotation as Rot
warnings.filterwarnings("ignore")
G = [(5, 5), (6, 6), (7, 7), (8, 8), (9, 8), (10, 8), (10, 10), (12, 12), (15, 15), (1e9, 1e9)]
for f in sys.argv[1:]:
    d = np.load(f)
    k, btn, p, q = d["k"], d["btn"] * 1e3, d["p"] * 1e3, d["q"]
    fail = d["fail"]; T, N = btn.shape
    click = k > int(d["n_policy"]); i0 = np.argmax(click, 0); ar = np.arange(N)
    mm = np.linalg.norm(p - p[i0, ar][None], axis=-1)
    q0 = np.repeat(q[i0, ar][None], T, 0).reshape(-1, 4); qf = q.reshape(-1, 4)
    ok = np.isfinite(qf).all(1) & np.isfinite(q0).all(1) & (np.linalg.norm(qf, axis=1) > .5)
    deg = np.full(T * N, np.nan); deg[ok] = (Rot.from_quat(qf[ok]) * Rot.from_quat(q0[ok]).inv()).magnitude() * 180 / np.pi
    deg = deg.reshape(T, N)
    pr = click & (btn >= 10)
    # 에피소드마다 '누른 상태로 2 step 연속' 창에서 max(mm),max(deg) 의 최소 (기준 비율 1:1)
    w = pr[1:] & pr[:-1]
    wm = np.maximum(mm[1:], mm[:-1]); wd = np.maximum(deg[1:], deg[:-1])
    sc = np.where(w, np.maximum(wm, wd), np.inf); ib = np.argmin(sc, 0)
    bm, bd = wm[ib, ar], wd[ib, ar]; has = np.isfinite(sc.min(0)) & (fail == 0)
    print(f"\n## {f.split('/')[-1]}  (n={N}, 10 mm 누름 {pr.any(0).mean()*100:.1f} %, 실패 종료 {int((fail>0).sum())})")
    print("누른 에피소드의 '가장 덜 밀린 0.1 s' 분포: mm p50/p90/p95/p99 =", np.percentile(bm[has], [50, 90, 95, 99]).round(1), " deg =", np.percentile(bd[has], [50, 90, 95, 99]).round(1))
    print("기준 (mm, deg) -> 성공 %:", "  ".join(f"({a:g},{b:g}) {100*np.mean(has & (w & (wm < a) & (wd < b)).any(0)):.1f}" if a < 1e8 else f"(없음) {100*np.mean(has):.1f}" for a, b in G))
