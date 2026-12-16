"""--pip_grid 판정 요약 (12-15): 격자 자세마다 규칙 누르기 결과. 실기 정답 = 버튼 10 mm (딸깍) + 누르는 동안 밀림 작음 + 안 놓침.
    python scripts/r2s_grid_summary.py <npz> <grid.npy> [shift_steps=4]"""
import sys

import numpy as np

d, G = np.load(sys.argv[1]), np.load(sys.argv[2])
T = d["q"].shape[0] - 5
b, s, g = d["btn_mm"][:T], d["slip_mm"][:T], d["slip_deg"][:T]
N = b.shape[1]
idx = np.arange(N) % len(G)
i2 = 39
click = b.max(0) >= 10
ds, dg = s[i2:].max(0) - s[i2], g[i2:].max(0) - g[i2]
held = s[-1] < 30
settle = s[i2]
rows = []
for k in range(len(G)):
    m = idx == k
    good = click & (ds < 5) & (dg < 5) & held
    rows.append((*G[k], m.sum(), click[m].mean() * 100, good[m].mean() * 100, np.median(ds[m]), np.median(dg[m]), (~held[m]).mean() * 100, np.median(settle[m])))
R = np.array(rows)
o = np.argsort(-(R[:, 6] * 1000 + R[:, 5]))
print(" dx  dy  dz roll  n | 딸깍% 실기같음% | 누를때밀림 mm ° | 놓침% | 정착밀림 mm")
for r in R[o[:15]]:
    print(f"{r[0]:3.0f} {r[1]:3.0f} {r[2]:3.0f} {r[3]:4.0f} {r[4]:3.0f} | {r[5]:5.1f} {r[6]:6.1f} | {r[7]:5.1f} {r[8]:5.1f} | {r[9]:5.1f} | {r[10]:5.1f}")
print(f"전체 딸깍 {click.mean() * 100:.1f} %")
np.save(sys.argv[1].replace(".npz", "_grid_rows.npy"), R)
