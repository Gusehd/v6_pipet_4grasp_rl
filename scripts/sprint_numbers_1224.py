"""12-24 sprint 보고서 숫자: sim 재파지 (규칙 1배속 / RGSd), sim 엄지 누르기 (규칙 / S600s2+검지고정), 실기 두 구간. 전류 합·토크 합·I2t."""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
KT = 1.125
print("== sim 재파지 (놓치지 않은 회)")
for n, f in (("rule", "logs/rg/rule1x_eval_traj.npz"), ("RGSd", "logs/rg/rb_RGSd_delay0_traj.npz")):
    z = np.load(f); k = int(z["k_pol"]) - int(z["k_start"]) if int(z["k_pol"]) > int(z["k_start"]) else int(z["k_pol"]); dt = float(z["dt"])
    ok = z["fail"] < .5; t = z["tau"][:k][:, ok].reshape(k, ok.sum(), 5, 4); I = np.abs(t) / KT
    print(n, "k_start/pol", int(z["k_start"]), int(z["k_pol"]), "s", k * dt, "n", ok.sum())
    print("   전류합 평균 mA", round(np.median(I.sum((2, 3)).mean(0)) * 1e3), "토크·시간 N·m·s", np.median(np.abs(t).sum((0, 2, 3)) * dt).round(2), "I2t", np.median((I ** 2).sum((0, 2, 3)) * dt).round(3), "최대관절토크", np.median(np.abs(t).max((0, 2, 3))).round(3))
    print("   손가락 I2t", np.median((I ** 2).sum((0, 3)) * dt, 0).round(3), "손가락 전류 mA", (np.median(I.sum(3).mean(0), 0) * 1e3).round())
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import CA, CB
F = ["Thumb", "Index", "Middle", "Ring", "Pinky"]; cur = [f"cur_mA_{f}_J{j}" for f in F for j in range(4)]
def st(D, sel):
    R = []
    for y in D:
        x = sel(y); I = np.abs(x[cur].to_numpy(float).reshape(-1, 5, 4)) / 1e3; d = x.dt.to_numpy()
        T = d.sum(); R.append(np.r_[T, (I.sum((1, 2)) * d).sum() / T * 1e3, (I.sum((1, 2)) * d).sum() * KT, ((I ** 2).sum((1, 2)) * d).sum(), (I.sum(2) * d[:, None]).sum(0) / T * 1e3, ((I ** 2).sum(2) * d[:, None]).sum(0)])
    m = np.median(R, 0); return "%.2f s | 전류합 %.0f mA | 토크시간 %.2f | I2t %.2f | 손가락 mA %s | I2t %s" % (m[0], m[1], m[2], m[3], m[4:9].round(), m[9:].round(2))
after = lambda y: y[(y.seg == "재파지") & ~y.step.str.contains("index_out")]
hold = lambda y: y[(y.seg == "팁 버리기") & (y.pos_deg_Thumb_J2 > 58) & (y.cur_mA_Thumb_J2 > 400)]
good = [y for y in CA if int(y.cycle.iloc[0]) not in (5, 8, 9)]
for n, s in (("재파지 전체 (고리 떼기 포함)", lambda y: y[y.seg == "재파지"]), ("재파지 고리 뗀 뒤", after), ("팁 버리기 전체", lambda y: y[y.seg == "팁 버리기"]), ("누르고 있는 동안만", hold), ("한 회 (대기 제외)", lambda y: y[y.step != "arm:movel:restart"])):
    print("==", n); print("  rule", st(CA, s)); print("  rule 5·8·9 뺌", st(good, s)); print("  pol ", st(CB, s))
