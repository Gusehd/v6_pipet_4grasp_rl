"""12-24: 피펫을 쥐는 손가락만 (재파지 = 5 지, 엄지 누르기 = 검지~소지 4 지). 합계와 시간 뺀 지표, 손가락별, 회별. docs/artifact_1224_sprint/grip.json"""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, json, sys, numpy as np
sys.path.insert(0, "scripts")
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import CA, CB
    from time_free_1224 import SEL, cur, KT
F4 = [f"{f}_J{j}" for f in ("검지", "중지", "약지", "소지") for j in range(4)]
def row(I, d):                                                            # I [T, 16]
    T = d.sum(); m = lambda a: (a * d.reshape(-1, *[1] * (a.ndim - 1))).sum(0) / T; j = m(I)
    return np.r_[T, m(I.sum(1)) * 1e3, m(I.sum(1)) * KT, m((I ** 2).sum(1)), I.max() * 1e3, j.max() * 1e3, m((I ** 2).sum(1)) * T, m(I.sum(1)) * KT * T], j * 1e3
out = {}
for k in ("pt", "pt_all", "rg"):
    for n, D in (("rule", CA), ("pol", CB)):
        V, J, C, W = [], [], [], []
        for y in D:
            x = SEL[k](y); I = np.abs(x[cur].to_numpy(float)) / 1e3; I = I if k == "rg" else I[:, 4:]; d = x.dt.to_numpy(); v, j = row(I, d); V.append(v); J.append(j)
            u = np.cumsum(d) / d.sum() * 100; C.append(np.interp(np.arange(0, 101, 2), u, np.convolve(np.pad(I.sum(1), 5, "edge"), np.ones(11) / 11, "valid"))); W.append(round(float(x.unix_time.iloc[0] - D[0].unix_time.iloc[0])))
        V = np.array(V); out[f"{k}_{n}"] = np.median(V, 0).tolist(); out[f"{k}_{n}_c"] = np.median(C, 0).round(3).tolist(); out[f"{k}_{n}_cyc"] = [W, V[:, 3].round(4).tolist()]
        print("%-7s %-5s" % (k, n), np.median(V, 0).round(3).tolist(), "1초당 발열 범위", V[:, 3].min().round(3), V[:, 3].max().round(3))
        if k != "rg": jm = np.median(J, 0); print("      관절", {F4[i]: int(round(jm[i])) for i in np.argsort(-jm)[:5]})
print("== sim 누르기 4 지")
S = "logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/eval_1024_S600s2_idxrule.npz"; R = "logs/rsl_rl/grasp3_press/2026-12-16_13-20-00_P4H_rr0z0/eval_1024_rule7148_t3c.npz"
for n, f in (("rule", R), ("idx", S)):
    z = np.load(f); c = z["cur_j_ma"][:, 4:].mean(0)
    print(n, "전류합", c.sum().round(), "누르는 중 Στ", np.nanmean(z["t4_press"]).round(3), "나머지", np.nanmean(z["t4_rest"]).round(3), "피크", np.median(z["torque_peak_j"][:, 4:].max(1)).round(3), "평균전류² 합 A2", ((c / 1e3) ** 2).sum().round(4), {F4[i]: int(round(c[i])) for i in np.argsort(-c)[:4]})
json.dump(out, open("docs/artifact_1224_sprint/grip.json", "w"))
