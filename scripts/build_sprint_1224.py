"""12-24 sprint 보고서 데이터 만들기: 실기 두 실행을 5 s 칸 / 한 회 (80 s) 이동 평균으로 줄여 docs/artifact_1224_sprint/index.html 에 넣는다."""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, json, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
with contextlib.redirect_stdout(io.StringIO()):
    from deep_real_1224b import A, B, CA, CB
F = ["Thumb", "Index", "Middle", "Ring", "Pinky"]; KT, W, END = 1.125, 5.0, 1270
cur = [f"cur_mA_{f}_J{j}" for f in F for j in range(4)]; tmp = [f"motor_temp_{f}_J{j}" for f in F for j in range(4)]
def run(D):
    x = pd.concat(D, ignore_index=True); t = (x.unix_time - x.unix_time.iloc[0]).to_numpy(); dt = np.clip(np.diff(t, append=t[-1]), 0, .1)
    I = np.abs(x[cur].to_numpy(float)).reshape(-1, 5, 4) / 1e3; T = x[tmp].to_numpy(float).reshape(-1, 5, 4)
    six = lambda a: np.c_[a.sum((1, 2)), a.sum(2)]                      # 손 전체 + 다섯 손가락
    i, q = six(I), six(I ** 2); g = np.arange(0, END + 1, W); b = np.minimum((t / W).astype(int), len(g) - 1)
    n = np.bincount(b, minlength=len(g)); m = lambda a: np.array([np.bincount(b, a[:, k], len(g)) / np.maximum(n, 1) for k in range(a.shape[1])])
    cum = np.cumsum(q * dt[:, None], 0); H = np.array([np.interp(g, t, cum[:, k]) for k in range(6)])
    ci = np.cumsum(i * dt[:, None], 0); Ci = np.array([np.interp(g, t, ci[:, k]) for k in range(6)]); h = 8            # 앞뒤 40 s = 한 회
    lo, hi = np.clip(np.arange(len(g)) - h, 0, None), np.clip(np.arange(len(g)) + h, None, len(g) - 1); mv = (Ci[:, hi] - Ci[:, lo]) / (g[hi] - g[lo])
    Tm = m(np.c_[T.mean((1, 2)), T.mean(2)])
    ok = n > 0; last = np.where(ok)[0][-1]
    r = lambda a, d: [[round(float(v), d) if j <= last else None for j, v in enumerate(row)] for row in a]
    return dict(heat=r(H, 2), cur=r(m(i), 3), curm=r(mv, 3), tau=r(m(i) * KT, 3), taum=r(mv * KT, 3), temp=r(Tm, 2), starts=[round(float(y.unix_time.iloc[0] - D[0].unix_time.iloc[0]), 1) for y in D])
def one(y):                                                              # 한 회 (7 회째), 0.5 s 칸
    t = y.tc.to_numpy(); i = np.abs(y[cur].to_numpy(float)).sum(1) / 1e3; g = np.arange(0, t[-1], .5); b = (t / .5).astype(int)
    v = np.bincount(b, i, len(g) + 1)[:len(g)] / np.maximum(np.bincount(b, minlength=len(g) + 1)[:len(g)], 1)
    s = [[k, round(float(y.tc[y.seg == k].min()), 1), round(float(y.tc[y.seg == k].max()), 1)] for k in ["집기", "재파지", "팁 끼우기", "흡입·분주", "팁 버리기", "내려놓기"]]
    return dict(v=[round(float(a), 3) for a in v], seg=s)
R, P = run(A), run(B)
D = dict(grip=json.load(open("docs/artifact_1224_sprint/grip.json")), tf=json.load(open("docs/artifact_1224_sprint/tf.json")), w=W, rule=R, pol=P, one=dict(rule=one(CA[6]), pol=one(CB[6])))
print("시작 온도", R["temp"][0][0], P["temp"][0][0], "끝", [next(v for v in reversed(z["temp"][0]) if v) for z in (R, P)], "끝 누적", [next(v for v in reversed(z["heat"][0]) if v) for z in (R, P)])
print("손가락 온도 시작/끝", [[(r[0], next(v for v in reversed(r) if v)) for r in z["temp"]] for z in (R, P)])
print("손가락 누적", [[next(v for v in reversed(r) if v) for r in z["heat"]] for z in (R, P)])
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/artifact_1224_sprint"   # 피드백 반영본 = docs/artifact_1228_sprint_fb
s = open(OUT + "/src.html").read(); assert "/*DATA*/" in s
import base64, re
MIME = {"mp4": "video/mp4", "jpg": "image/jpeg"}                          # {{이름}} = video/ 의 파일을 HTML 안에 넣는다 (파일 하나로 공유)
s = re.sub(r"\{\{([\w.]+)\}\}", lambda m: "data:%s;base64,%s" % (MIME[m[1].split(".")[-1]], base64.b64encode(open(OUT + "/video/" + m[1], "rb").read()).decode()), s)
open(OUT + "/index.html", "w").write(s.replace("/*DATA*/", "const D=" + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";"))
