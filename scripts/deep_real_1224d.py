import warnings; warnings.filterwarnings("ignore")
import io, contextlib, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import CA, CB, A, B, mt
cur = [c for c in A[0] if c.startswith("cur_mA")]
Q = lambda x: ((x[cur].astype(float) / 1e3) ** 2).sum(axis=1) * x.dt
for n, D, s0 in (("rule", CA, "hand:push_tip"), ("pol", CB, "push_tip:push")):
    r = []
    for y in D:
        t0 = y.tc[y.index[y.step == s0][0]]; z = y[(y.tc >= t0) & (y.tc < t0 + 6)]
        J, I = z.pos_deg_Thumb_J2, z.cur_mA_Thumb_J2
        f = lambda m: (z.tc[m.idxmax()] - t0) if m.any() else np.nan
        r.append([f(J > 58), f(J > 60.5), f(I > 600), z.dt[I > 600].sum(), Q(z).sum()])
    print(n, "J2>58 도달, >60.5 도달, 600mA 도달, 600mA 넘는 시간, 발열 6 s:", np.nanmedian(r, axis=0).round(2))
y = CB[6]; t0 = y.tc[y.index[y.step == "push_tip:push"][0]]; z = y[(y.tc > t0) & (y.tc < t0 + 5)].iloc[::15]
print(z.assign(t=z.tc - t0)[["t", "pos_deg_Thumb_J2", "cur_mA_Thumb_J2", "hpa_Thumb_P2"]].round(2).to_string())
for n, D in (("rule", A), ("pol", B)):
    x = pd.concat(D); t = (x.unix_time - x.unix_time.iloc[0]) / 60; T = x[mt].astype(float)
    m = lambda a: T[(t > a - .25) & (t < a + .25)].mean()
    print(n, "5/10/15/20.5 분 평균", [round(m(a).mean(), 1) for a in (5, 10, 15, 20.5)], "최고", [round(m(a).max(), 1) for a in (5, 10, 15, 20.5)])
    w = x[(x.step == "arm:movel:restart")]; print("   일하는 시간만 평균 전력", round((Q(x).sum() - Q(w).sum()) / (x.dt.sum() - w.dt.sum()), 4), "시간당 회(대기 제외)", round(3600 * len(D) / (x.dt.sum() - w.dt.sum()), 1), "총 발열", round(Q(x).sum(), 1))
