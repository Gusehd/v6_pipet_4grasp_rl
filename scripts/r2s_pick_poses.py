"""격자 판정 npz 에서 '실기 같은' env (딸깍 + 누르는 동안 밀림 < 5 mm·5° + 안 놓침) 의 정착 뒤 손 안 피펫 자세를 모은다 (12-15).
    python scripts/r2s_pick_poses.py <judge.npz> <out.npz>"""
import sys

import numpy as np

d = np.load(sys.argv[1])
T = d["q"].shape[0] - 5
b, s, g = d["btn_mm"][:T], d["slip_mm"][:T], d["slip_deg"][:T]
i2 = 39
good = (b.max(0) >= 10) & (s[i2:].max(0) - s[i2] < 5) & (g[i2:].max(0) - g[i2] < 5) & (s[-1] < 30)
P, Q = d["p0_palm"][good], d["q0_palm"][good]
np.savez(sys.argv[2], p0_palm=P, q0_palm=Q)
print(f"[pick] 실기 같은 env {good.sum()} / {good.size} -> {sys.argv[2]}, 위치 중앙 {np.median(P, 0).round(4) * 1e3} mm, 퍼짐 (std) {P.std(0).round(4) * 1e3} mm")
