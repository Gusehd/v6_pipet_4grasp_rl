"""12-28: 승헌님 팁 빼기 기록 (run_2026*) 에서 누름마다 누르기 직전 상태와 누른 뒤 엄지 J2 를 뽑는다. python scripts/eject_stuck_1228.py <풀어 둔 폴더> -> logs/eject/push_table.csv"""
import glob, os, sys, numpy as np, pandas as pd
F5 = ("Thumb", "Index", "Middle", "Ring", "Pinky"); J = [f"{f}_J{j}" for f in F5 for j in range(4)]; H = [f"{f}_P{i}" for f in F5 + ("Palm",) for i in (1, 2, 3)]
def pushes(f, base=None, tag=""):
    x = pd.read_csv(f)
    if len(x) < 500: return []
    k = (x.step != x.step.shift()).cumsum() - 1; st = x.groupby(k).step.first().tolist(); out = []
    b = x[k == 0][[f"hpa_{h}" for h in H]].astype(float).median()          # 집기 전 접근 = 빈손
    ins = sum(s.startswith("arm:movec") for s in st)
    for i, s in enumerate(st):
        if s != "hand:push_tip": continue
        q = x[k == i - 1].tail(10)                                         # 누르기 직전 0.2 s
        e = x[(k == i) | (k == i + 1)] if i + 1 < len(st) else x[k == i]; p = e.tail(15)
        r = dict(run=tag, cyc=int(x.cycle.iloc[0]), t=float(q.t_cycle_s.iloc[-1]), n=1 + sum(o["cyc"] == int(x.cycle.iloc[0]) for o in out), ins=ins, prev=st[i - 1], after=st[i + 1] if i + 1 < len(st) else "", j2=float(e.pos_deg_Thumb_J2.max()), ima=float(e.cur_mA_Thumb_J2.abs().max()))
        r.update({f"pre_{h}": float(q[f"hpa_{h}"].astype(float).mean() - b[f"hpa_{h}"]) for h in H}); r.update({f"on_{h}": float(p[f"hpa_{h}"].astype(float).mean() - b[f"hpa_{h}"]) for h in H})
        r.update({f"q_{j}": float(q[f"pos_deg_{j}"].mean()) for j in J}); r.update({f"i_{j}": float(q[f"cur_mA_{j}"].abs().mean()) for j in J}); r.update({f"e_{j}": float(p[f"pos_deg_{j}"].mean()) for j in J})
        out.append(r)
    return out
if __name__ == "__main__":
    T = []
    for f in sorted(glob.glob(sys.argv[1] + "/run_*/cycle_*.csv")): T += pushes(f, tag=f.split("run_")[1][:15])
    T = pd.DataFrame(T); os.makedirs("logs/eject", exist_ok=True); T.to_csv("logs/eject/push_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    T["ok"] = T.j2 >= 58; print(T[["run", "cyc", "n", "ins", "prev", "after", "j2", "ima", "pre_Middle_P1", "pre_Middle_P2", "pre_Ring_P1", "pre_Pinky_P1", "pre_Thumb_P1", "on_Thumb_P1", "on_Middle_P1", "pre_Palm_P2"]].round(1).to_string())
    a = T[T.n == 1]; c = [q for q in T if q.startswith(("pre_", "q_", "i_"))]
    from scipy.stats import mannwhitneyu
    R = pd.DataFrame([(q, a[a.ok][q].median(), a[~a.ok][q].median(), mannwhitneyu(a[a.ok][q], a[~a.ok][q]).statistic / (a.ok.sum() * (~a.ok).sum())) for q in c], columns=["특징", "들어감", "걸림", "AUC"]); R["d"] = (R.AUC - .5).abs()
    print("첫 누름: 들어감 %d, 걸림 %d" % (a.ok.sum(), (~a.ok).sum())); print(R.sort_values("d", ascending=False).head(22).round(2).to_string(index=False))
