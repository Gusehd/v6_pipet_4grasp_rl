"""12-24: 모듈 비교에서 실행 시간의 영향을 뺀 지표 (평균 전류·평균 토크·1 초당 발열·최대, 손가락별, 진행률 곡선). docs/artifact_1224_sprint/tf.json"""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, json, sys, numpy as np
sys.path.insert(0, "scripts")
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import CA, CB
KT = 1.125; F = ["Thumb", "Index", "Middle", "Ring", "Pinky"]; cur = [f"cur_mA_{f}_J{j}" for f in F for j in range(4)]
SEL = {"rg": lambda y: y[(y.seg == "재파지") & ~y.step.str.contains("index_out")], "rg_all": lambda y: y[y.seg == "재파지"],
       "pt": lambda y: y[(y.seg == "팁 버리기") & (y.pos_deg_Thumb_J2 > 58) & (y.cur_mA_Thumb_J2 > 400)], "pt_all": lambda y: y[y.seg == "팁 버리기"]}
def row(I, d):                                                            # I [T, 5, 4] A, d [T] s
    T = d.sum(); m = lambda a: (a * d.reshape(-1, *[1] * (a.ndim - 1))).sum(0) / T
    return np.r_[T, m(I.sum((1, 2))) * 1e3, m(I.sum((1, 2))) * KT, m((I ** 2).sum((1, 2))), I.max() * 1e3, m(I).max() * 1e3, m(I.sum(2)) * 1e3, m((I ** 2).sum(2))]
out = {}
for k, s in SEL.items():
    for n, D in (("rule", CA), ("pol", CB)):
        V = []; C = []
        for y in D:
            x = s(y); I = np.abs(x[cur].to_numpy(float)).reshape(-1, 5, 4) / 1e3; d = x.dt.to_numpy(); V.append(row(I, d))
            u = np.cumsum(d) / d.sum() * 100; C.append(np.interp(np.arange(0, 101, 2), u, np.convolve(np.pad(I.sum((1, 2)), 5, "edge"), np.ones(11) / 11, "valid")))
        out[k + "_" + n] = np.median(V, 0).tolist(); out[k + "_" + n + "_iqr"] = [np.percentile(np.array(V)[:, 3], q) for q in (0, 100)]
        out[k + "_" + n + "_c"] = np.median(C, 0).round(3).tolist()
for n, f in (("rule", "logs/rg/rule1x_eval_traj.npz"), ("pol", "logs/rg/rb_RGSd_delay0_traj.npz")):
    z = np.load(f); k = int(z["k_pol"]) - int(z["k_start"]); ok = np.where(z["fail"] < .5)[0]; I = np.abs(z["tau"][:k]) / KT
    out["simrg_" + n] = np.median([row(I[:, i].reshape(-1, 5, 4), np.full(k, float(z["dt"]))) for i in ok], 0).tolist()
for k, v in out.items():
    if not k.endswith("_c"): print("%-14s" % k, np.round(v, 3).tolist())
json.dump(out, open("docs/artifact_1224_sprint/tf.json", "w"))
