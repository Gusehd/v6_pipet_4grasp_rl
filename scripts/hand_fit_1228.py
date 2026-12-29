"""12-28: 실기 빈손 재파지 1 회 (push_tip_20261223_152556) 의 손 목표 -> 관절각·전류로 손 모터를 맞춘다.
모형 (관절마다 같은 값): 명령 지연 D 뒤 kd q' = kp (g - q) - 마찰 jf, |토크| <= 상한. kp = 2.4 N·m/rad, 전류 = 토크 / 1.125 [A]"""
import json, itertools, numpy as np, pandas as pd
D = np.array(json.load(open("deploy/bundles/RGSd/bundle.json"))["deg_per_rad"])
x = pd.read_csv("deploy/logs/push_tip_20261223_152556/regrasp_01.csv"); a = lambda c: x[[f"{c}_{i}" for i in range(20)]].to_numpy(float)  # noqa: E731
g, q, I, lim, t = a("goal_deg") / D, a("q_deg") / D, np.abs(a("cur_ma")) / 1e3, a("goal_ma") / 1e3 * 1.125, x.t.to_numpy(float)
KP, h, free = 2.4, 0.0025, [j for j in range(20) if not 4 <= j < 8]
def sim(kd, jf, dl):
    T = np.arange(t[0], t[-1], h); y = q[0].copy(); Y, U = np.empty((len(T), 20)), np.empty((len(T), 20))
    for i, tt in enumerate(T):
        k = max(np.searchsorted(t, tt - dl, side="right") - 1, 0); u = KP * (g[k] - y); m = lim[k]
        # 목표를 q ± 상한/kp 로 묶는 sim 방식 그대로 (P 항만 묶임)
        u = np.clip(u, -m, m); v = np.sign(u) * np.maximum(np.abs(u) - jf, 0) / kd; Y[i], U[i] = y, u - kd * v; y = y + v * h
    at = np.searchsorted(T, t).clip(max=len(T) - 1); return Y[at], np.abs(U[at]) / 1.125
s = slice(48, None); res = []
for kd, jf, dl in itertools.product((.03, .068, .1, .16, .25, .4), (.0186, .04, .06, .08, .12), (0., .02, .04, .06)):
    Y, U = sim(kd, jf, dl); res.append((np.degrees(np.sqrt(np.square(Y - q)[s][:, free].mean())), kd, jf, dl, U[s].sum(1).mean() * 1e3, np.degrees(np.abs(g - Y)[s].mean())))
res.sort(); print("실기: |목표-관절| %.2f°, 전류합 %.0f mA" % (np.degrees(np.abs(g - q)[s].mean()), I[s].sum(1).mean() * 1e3))
b = min(res, key=lambda r: abs(r[1] - .068) + abs(r[2] - .0186) + r[3])
for n, r in [("지금 sim", b)] + [("맞춤 %d" % i, r) for i, r in enumerate(res[:6])]: print("%s: 각도 오차 %.2f° | kd %.3f 마찰 %.3f 지연 %.2f s | 전류합 %.0f mA, |목표-관절| %.2f°" % ((n,) + r))
e, i = (g - q)[s][:, free].ravel(), I[s][:, free].ravel()
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 20)):
    m = (np.degrees(np.abs(e)) >= lo) & (np.degrees(np.abs(e)) < hi); print("  |목표-관절| %d-%d°: 실기 전류 중앙 %.0f mA, sim 식 (kp x 차이) %.0f mA, n %d" % (lo, hi, np.median(i[m]) * 1e3, np.median(np.abs(e[m])) * KP / 1.125 * 1e3, m.sum()))
