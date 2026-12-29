import glob, warnings, numpy as np, pandas as pd, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from deep_real_1224 import A, B, bad, mt
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
def clean(x):
    n = x.groupby("g").g.transform("size"); y = x[n > 5].copy()
    y["k"] = (y.step != y.step.shift()).cumsum() - 1
    return y
CA, CB = [clean(x) for x in A], [clean(x) for x in B]
def tail(y, k, c, n=15): return y[y.k == k].tail(n)[c].astype(float).mean()
steps = CA[0].groupby("k").step.first().tolist()
print("== 규칙 단계", list(enumerate(steps)))
print([len(y.k.unique()) for y in CA])
W = ["hpa_Thumb_P1", "hpa_Thumb_P2", "hpa_Middle_P1", "hpa_Middle_P2", "hpa_Ring_P2", "hpa_Pinky_P2", "hpa_Index_P2", "hpa_Palm_P1", "hpa_Palm_P2", "pos_deg_Thumb_J1", "pos_deg_Middle_J1", "cur_mA_Thumb_J1"]
i0 = steps.index("hand:grasp4")
for k in range(i0, i0 + 10):
    print("--", k, steps[k])
    t = pd.DataFrame({int(y.cycle.iloc[0]): {c.replace("hpa_", "p").replace("pos_deg_", "q").replace("cur_mA_", "I"): tail(y, k, c) for c in W} for y in CA}).T
    t["X"] = ["X" if c in bad else "" for c in t.index]
    print(t.round(1).to_string())
print("\n== push_tip 때 엄지 J2 각·전류 (끝 0.3 s)")
k = steps.index("hand:push_tip")
print([(int(y.cycle.iloc[0]), round(tail(y, k, "pos_deg_Thumb_J2"), 1), round(tail(y, k, "cur_mA_Thumb_J2"))) for y in CA])
print("\n== push_button (흡입, 분주) 엄지 J2 각·전류")
for k in [i for i, s in enumerate(steps) if s == "hand:push_button"]:
    print(k, "rule", [(int(y.cycle.iloc[0]), round(tail(y, k, "pos_deg_Thumb_J2"), 1), round(tail(y, k, "cur_mA_Thumb_J2"))) for y in CA])
for n, D in (("pol", CB),):
    for nth in (0, 1):
        r = []
        for y in D:
            st = y.groupby("k").step.first(); kk = [i for i in st.index if st[i] == "hand:push_button"]
            r.append((int(y.cycle.iloc[0]), round(tail(y, kk[nth], "pos_deg_Thumb_J2"), 1), round(tail(y, kk[nth], "cur_mA_Thumb_J2"))))
        print(nth, n, r)
print("\n== 팁 버리기 구간 단계·시간·엄지 발열")
for n, y in (("rule", CA[6]), ("pol", CB[6])):
    e = y[y.seg == "팁 버리기"]; q = ((e[[c for c in e if c.startswith("cur_mA")]].astype(float) / 1e3) ** 2).sum(axis=1) * e.dt
    print(n, [(s, round(e.dt[e.k == k].sum(), 2), round(q[e.k == k].sum(), 2), int(e[e.k == k].cur_mA_Thumb_J2.abs().max())) for k, s in e.groupby("k").step.first().items()])
print("   엄지 J2 >400 / >600 mA 시간 [s] 중앙값", {n: [round(np.median([x[(x.cur_mA_Thumb_J2.abs() > th) & (x.seg == '팁 버리기')].dt.sum() for x in D]), 2) for th in (400, 600)] for n, D in (("rule", A), ("pol", B))})
x = B[0]; i = x.index[x.hand_status.astype(str).map(lambda s: int(s, 0)) != 0][0]
print("\n== 과부하 비트 처음 켜질 때", x.loc[i - 60:i + 5:5, ["tc", "step", "cur_mA_Thumb_J2", "pos_deg_Thumb_J2", "hand_status"]].to_string())
print("\n== 중지 J1 (정책 2→3 회)")
for x in (B[1], B[2]):
    m = x.cur_mA_Middle_J1.abs() > 250
    z = x[x.step.isin(["hand:ready", "arm:movel:restart", "arm:movej:home", "wait:1.0"])]
    print(int(x.cycle.iloc[0]), z.iloc[::25][["tc", "step", "cur_mA_Middle_J1", "pos_deg_Middle_J1", "motor_temp_Middle_J1"]].to_string())
print("다른 회 restart 중지 J1:", [(int(x.cycle.iloc[0]), round(x[x.step == "arm:movel:restart"].cur_mA_Middle_J1.astype(float).abs().max()), round(x[x.step == "arm:movel:restart"].pos_deg_Middle_J1.astype(float).mean(), 1)) for x in A + B])
print("\n== 온도 모델 dT/dt = g*q - (T-Tenv)/tau, 두 실행 같이 맞춤 (손 전체 평균)")
def ser(D):
    x = pd.concat(D); t = (x.unix_time - x.unix_time.iloc[0]).to_numpy(); T = x[mt].astype(float).mean(axis=1).to_numpy()
    q = ((x[[c for c in x if c.startswith("cur_mA")]].astype(float) / 1e3) ** 2).sum(axis=1).to_numpy() / 1.0
    g = np.arange(0, t[-1], 5.0); return g, np.interp(g, t, T), np.interp(g, t, np.concatenate([[0], np.cumsum(q[:-1] * np.diff(t))]))
from scipy.optimize import least_squares
S = [ser(A), ser(B)]
def sim(p, T0, Q):
    T = [T0]; dq = np.diff(Q)
    for d in dq: T.append(T[-1] + p[0] * d - (T[-1] - p[1]) / p[2] * 5)
    return np.array(T)
f = least_squares(lambda p: np.concatenate([sim(p, s[1][0], s[2]) - s[1] for s in S]), [.05, 28, 900], x_scale=[.01, 5, 300])
print("g %.4f Tenv %.1f tau %.0f s" % tuple(f.x), "rmse", np.sqrt(np.mean(f.fun ** 2)).round(2))
for n, s in zip(("rule", "pol"), S): print(n, "평균 전력(A2)", round(s[2][-1] / s[0][-1], 4), "끝", s[1][-1].round(1), "모델", sim(f.x, s[1][0], s[2])[-1].round(1), "31.0 에서 시작했다면", sim(f.x, 31.0, s[2])[-1].round(2))
