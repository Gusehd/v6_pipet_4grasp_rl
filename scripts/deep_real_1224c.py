import warnings; warnings.filterwarnings("ignore")
import io, contextlib, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import CA, CB, steps, bad
pd.set_option("display.width", 250, "display.max_columns", 80, "display.max_rows", 400)
def ins(y):
    i = y.index[y.step.str.startswith("arm:movec")]
    return y.loc[i[0]:], y.tc[i[0]], y.tc[i[-1]]
print("원 그리기 시작=0 s. 엄지 P1 / 중지 P1 / 손바닥 P2 (내려가기 전 = -2.9 s 대비 변화), 팔 z")
for n, D in (("rule", CA), ("pol", CB)):
    for y in D:
        c = int(y.cycle.iloc[0]); _, t0, t1 = ins(y)
        b = y[(y.tc > t0 - 3.1) & (y.tc < t0 - 2.8)]
        r = []
        for ch in ("hpa_Thumb_P1", "hpa_Middle_P1", "hpa_Palm_P2"):
            r.append([int(round(y[(y.tc >= t0 + s) & (y.tc < t0 + s + .2)][ch].astype(float).mean() - b[ch].astype(float).mean())) for s in (-1, 0, 1, 2, 3, 3.9, 4.5, 4.9, 5.2, 5.5, 6, 7)])
        up = y[(y.tc > t1) & (y.tc < t1 + 1)]
        print(n, c, "X" if (n == "rule" and c in bad) else " ", r, "xy", y.loc[y.tc >= t0, "arm_x_mm"].iloc[0].round(0), y.loc[y.tc >= t0, "arm_y_mm"].iloc[0].round(0), "zmin", y[(y.tc > t0) & (y.tc < t0 + 7)].arm_z_mm.min().round(1))
print("\n== 정책 회 팁 버리기 엄지 J2 최대각·최대전류")
print([(int(y.cycle.iloc[0]), round(y[y.step == "push_tip:push"].pos_deg_Thumb_J2.max(), 1), int(y[y.step == "push_tip:push"].cur_mA_Thumb_J2.max())) for y in CB])
print("\n== 내려놓기 단계 끝 손 관절·촉각 : 15 회 vs 정상")
ch = [c for c in CA[0] if c.startswith(("pos_deg", "hpa", "cur_mA"))]
good = [y for y in CA if int(y.cycle.iloc[0]) not in bad]
for k in range(36, 54):
    f = lambda y: y[y.k == k].tail(15)[ch].astype(float).mean()
    G = pd.DataFrame([f(y) for y in good]); m, lo, hi = G.median(), G.min(), G.max()
    v = f(CA[14]); out = [(c, round(v[c] - m[c], 1)) for c in ch if (v[c] > hi[c] or v[c] < lo[c]) and abs(v[c] - m[c]) > (1.5 if c[0] == "p" else 6 if c[0] == "h" else 40)]
    print(k, steps[k], out)
print("\n== 사람 대기 (restart 구간 s)", [(int(y.cycle.iloc[0]), round(y[y.step == "arm:movel:restart"].dt.sum(), 1)) for y in CA], [round(y[y.step == "arm:movel:restart"].dt.sum(), 1) for y in CB])
