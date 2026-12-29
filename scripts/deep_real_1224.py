"""12-24 규칙 20 분 vs 12-23 정책 20 분 심층: 회마다 단계 끝 촉각·관절, 과부하 비트 구간, 관절별 발열·온도."""
import warnings; warnings.filterwarnings("ignore")
import glob, numpy as np, pandas as pd, sys
sys.path.insert(0, "scripts")
from compare_real_runs import segments, SEG
pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 400)
R, P = "deploy/logs/push_tip_20261224_150046", "deploy/logs/push_tip_20261223_155236"
def load(d):
    out = []
    for f in sorted(glob.glob(d + "/sensor/cycle_*.csv")):
        x = pd.read_csv(f); x["step"] = x.step.astype(str)
        x["seg"] = segments(x.step.to_numpy(), x.cycle.to_numpy())
        x["g"] = (x.step != x.step.shift()).cumsum()
        x["dt"] = x.unix_time.diff().shift(-1).fillna(0).clip(0, .1)
        x["tc"] = x.unix_time - x.unix_time.iloc[0]
        out.append(x)
    return out
A, B = load(R), load(P)
bad = {5, 8, 9, 15}
mt = [c for c in A[0] if c.startswith("motor_temp")]
def hs(v):
    s = str(v); return int(s, 0) if not s.replace('.', '').isdigit() else int(float(s))
def main():
    print("== 과부하 비트")
    for n, D in (("rule", A), ("pol", B)):
        for x in D:
            k = x[x.hand_status.map(hs) != 0]
            if len(k): print(n, x.cycle.iloc[0], len(k), "행", k.groupby(["seg", "step"], sort=False).tc.agg(["min", "max", "count"]).round(1).reset_index().values.tolist())
    print("\n== 규칙: 단계 끝 0.3 s 평균, 정상 회 중앙값과 가장 다른 채널 (z = 차/정상 MAD)")
    ch = [c for c in A[0] if c.startswith(("pos_deg", "hpa_", "cur_mA"))]
    steps = A[0].groupby("g").step.first().tolist()
    def ends(x):
        st = x.groupby("g").step.first().tolist()
        v = [x[x.g == g].tail(15)[ch].astype(float).mean() for g in x.g.unique()]
        return st, v
    E_ = {int(x.cycle.iloc[0]): ends(x) for x in A}
    good = [c for c in E_ if c not in bad]
    ref = E_[good[0]][0]
    print("단계 순서 같음:", {c: E_[c][0][:len(ref)] == ref for c in E_})
    for i, s in enumerate(ref):
        try: G = pd.DataFrame([E_[c][1][i] for c in good if E_[c][0][i] == s])
        except IndexError: continue
        med = G.median(); mad = (G - med).abs().median()
        line = []
        for c in sorted(bad):
            if i >= len(E_[c][0]) or E_[c][0][i] != s: continue
            dlt = E_[c][1][i] - med
            fl = dlt.index.map(lambda n: 1.0 if n.startswith("pos") else 4.0 if n.startswith("hpa") else 40.0)
            z = dlt / np.maximum(mad * 1.48, fl)
            top = z.abs().sort_values(ascending=False).index[:5]
            line.append("   회%d " % c + " ".join("%s %+.1f(z%.0f)" % (t.replace("pos_deg_", "").replace("cur_", "I_").replace("hpa_", "p_"), dlt[t], z[t]) for t in top if abs(z[t]) > 5))
        if any(len(l) > 9 for l in line): print(i, s); print("\n".join(line))
    print("\n== 관절별 구간 발열 중앙값 (A2s)")
    F = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    for sg in SEG:
        r = {}
        for n, D in (("rule", A), ("pol", B)):
            r[n] = [np.median([((x[x.seg == sg][[f"cur_mA_{f}_J{j}" for j in range(4)]].to_numpy(float) / 1e3) ** 2 * x[x.seg == sg].dt.to_numpy()[:, None]).sum() for x in D]) for f in F]
        print(sg, {k: np.round(v, 2).tolist() for k, v in r.items()})
    print("\n== 전류 최대 (mA) / 구간, 회 중앙값")
    cur = [c for c in ch if c.startswith("cur")]
    for sg in SEG:
        print(sg, {n: (int(np.median([x[x.seg == sg][cur].abs().to_numpy().max() for x in D])), pd.Series([x[x.seg == sg][cur].abs().max().idxmax() for x in D]).mode()[0]) for n, D in (("rule", A), ("pol", B))})
    print("\n== 관절 온도 시작/끝/ΔT")
    mt = [c for c in A[0] if c.startswith("motor_temp")]
    a0, a1, b0, b1 = A[0][mt].head(25).mean(), A[-1][mt].tail(25).mean(), B[0][mt].head(25).mean(), B[-1][mt].tail(25).mean()
    print(pd.DataFrame({"r0": a0, "r1": a1, "rd": a1 - a0, "p0": b0, "p1": b1, "pd": b1 - b0}).round(1).to_string())
    print("mean", a0.mean(), a1.mean(), b0.mean(), b1.mean())
    st = [c for c in A[0] if c.startswith("sensor_temp")]
    print("센서온도 시작/끝", [D[i][st].mean().mean().round(1) for D in (A, B) for i in (0, -1)])
    print("\n== 정책 2·3 회 튐: 단계별 발열")
    for c, sg in ((2, "내려놓기"), (3, "집기")):
        for cc in (c, 7):
            x = B[cc - 1]; k = x[x.seg == sg]
            q = (k[cur].to_numpy(float) / 1e3) ** 2 * k.dt.to_numpy()[:, None]
            s = pd.DataFrame(q, columns=cur, index=k.index)
            print(cc, sg, s.sum().sort_values(ascending=False).head(4).round(2).to_dict(), s.sum(axis=1).groupby([k.g, k.step], sort=False).sum().round(2).to_dict())

if __name__ == "__main__":
    main()
