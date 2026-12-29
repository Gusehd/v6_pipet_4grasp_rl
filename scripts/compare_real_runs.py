"""실기 실행 두 개 (규칙 / 모듈) 를 같은 시간축에 겹쳐 그린다 (2026-12-23). 손가락별 + 손 전체: 모터 온도, 누적 I2t, 전류, 토크. 회별·구간별 표도 찍는다.

    python scripts/compare_real_runs.py --a deploy/logs/push_tip_<규칙> --b deploy/logs/push_tip_<모듈> --out docs/real_1223
토크 = 전류 x 1.125 N·m/A (잰 값이 아님). 팁 재시도 (tip_find 원을 한 회에 두 번째 이상 그림) 가 있는 회는 표에서 따로 뺀다. 확인 대기 (confirm) 시간은 뺀다.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

for p in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"], "axes.unicode_minus": False, "font.size": 9})
F, FK = ["Thumb", "Index", "Middle", "Ring", "Pinky"], ["엄지", "검지", "중지", "약지", "소지"]
KT, SEG = 1.125, ["집기", "재파지", "팁 끼우기", "흡입·분주", "팁 버리기", "내려놓기"]


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "sensor", "cycle_*.csv")))
    keep = lambda c: c in ("unix_time", "cycle", "step") or c.startswith("cur_mA") or c.startswith("motor_temp")      # noqa: E731
    x = pd.concat([pd.read_csv(f, usecols=keep) for f in fs], ignore_index=True)
    x = x[x.cycle > 0].sort_values("unix_time").reset_index(drop=True)
    t = x.unix_time.to_numpy() - x.unix_time.iloc[0]
    I = x[[c for c in x if c.startswith("cur_mA")]].to_numpy(float) / 1e3
    T = x[[c for c in x if c.startswith("motor_temp")]].to_numpy(float)
    dt = np.clip(np.diff(t, append=t[-1]), 0, 0.1)
    return {"t": t, "I": I.reshape(-1, 5, 4), "T": T.reshape(-1, 5, 4), "dt": dt, "cycle": x.cycle.to_numpy(), "seg": segments(x.step.astype(str).to_numpy(), x.cycle.to_numpy()), "step": x.step.astype(str).to_numpy()}


def segments(st, cyc):
    out, cur, last = np.empty(len(st), object), "집기", None
    for i, s in enumerate(st):
        if cyc[i] != last:
            cur, last = "집기", cyc[i]
        if s.startswith("confirm"):
            out[i] = "대기"
            continue
        if s in ("hand:index_out", "regrasp:index_out"):
            cur = "재파지"
        elif cur == "재파지" and s == "hand:rdy_tip_insert":
            cur = "팁 끼우기"
        elif cur == "팁 끼우기" and s == "arm:movel:move_suction":
            cur = "흡입·분주"
        elif cur == "흡입·분주" and s == "arm:movel:move_remove_tip":
            cur = "팁 버리기"
        elif cur == "팁 버리기" and s == "arm:movel:lifting":
            cur = "내려놓기"
        out[i] = cur
    return out


def table(d, name):
    rows, q = [], (d["I"] ** 2).sum((1, 2)) * d["dt"]
    for c in np.unique(d["cycle"]):
        m = d["cycle"] == c
        st = d["step"][m]
        tries = sum(1 for i in range(len(st)) if st[i].startswith("arm:movec") and (i == 0 or not st[i - 1].startswith("arm:movec")))   # 원 그리기 = 끼우기 시도 1 번
        r = {"회": c, "끼우기 시도": tries}
        for s in SEG:
            k = m & (d["seg"] == s)
            r[s + " s"], r[s + " A2s"] = d["dt"][k].sum(), q[k].sum()
        r["합 s"], r["합 A2s"] = sum(r[s + " s"] for s in SEG), sum(r[s + " A2s"] for s in SEG)
        r["끝까지"] = bool((d["seg"][m] == "내려놓기").any())
        rows.append(r)
    x = pd.DataFrame(rows)
    ok = x[x["끝까지"] & (x["끼우기 시도"] <= 1)]
    print("\n== %s: %d 회, 끝까지 %d, 첫 시도에 끼움 %d, %.1f 분" % (name, len(x), x["끝까지"].sum(), (x["끝까지"] & (x["끼우기 시도"] <= 1)).sum(), d["t"][-1] / 60))
    print("   재시도 없는 회 중앙값: " + "  ".join("%s %.1fs/%.2f" % (s, ok[s + " s"].median(), ok[s + " A2s"].median()) for s in SEG + ["합"]))
    return x


def smooth(t, y, w=1.0):
    g = np.arange(0, t[-1], w)
    k = np.clip(np.searchsorted(t, g), 0, len(t) - 1)
    c = np.concatenate([[0], np.cumsum(y)])
    e = np.append(k[1:], len(t))
    n = np.maximum(e - k, 1)
    return g / 60, (c[np.maximum(e, k + 1)] - c[k]) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="규칙 실행 폴더")
    ap.add_argument("--b", required=True, help="모듈 실행 폴더")
    ap.add_argument("--names", nargs=2, default=["규칙", "정책 모듈"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D, C = [load(a.a), load(a.b)], ["#f47230", "#257de0"]
    for d, n, f in zip(D, a.names, "ab"):
        table(d, n).to_csv(os.path.join(a.out, "cycles_%s.csv" % f), index=False)
    fig = {"temp": ("모터 온도 [°C] (손가락 안 최고 관절)", lambda d, j: smooth(d["t"], (d["T"][:, j] if j < 5 else d["T"].reshape(len(d["t"]), -1)).max(-1).astype(float), 5)),
           "heat": ("누적 발열 I²t [A²s]", lambda d, j: (d["t"] / 60, np.cumsum(((d["I"][:, j] if j < 5 else d["I"].reshape(len(d["t"]), -1)) ** 2).sum(-1) * d["dt"]))),
           "current": ("전류 크기 합 [A] (1 초 평균)", lambda d, j: smooth(d["t"], np.abs(d["I"][:, j] if j < 5 else d["I"].reshape(len(d["t"]), -1)).sum(-1))),
           "torque": ("토크 크기 합 [N·m] = 전류 x 1.125 (1 초 평균)", lambda d, j: smooth(d["t"], KT * np.abs(d["I"][:, j] if j < 5 else d["I"].reshape(len(d["t"]), -1)).sum(-1)))}
    for k, (title, fn) in fig.items():
        f, ax = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)
        for j, x in enumerate([ax[i, m] for m in range(2) for i in range(3)]):
            for d, n, c in zip(D, a.names, C):
                g, y = fn(d, j)
                x.plot(g, y, color=c, lw=1.6 if k in ("temp", "heat") else 0.8, alpha=1 if k in ("temp", "heat") else .75, label=n)
            x.set_title((FK + ["손 전체"])[j], loc="left", fontsize=10, fontweight="bold")
            x.grid(color="#e3e8ed", lw=.6)
            x.spines[["top", "right"]].set_visible(False)
        ax[0, 0].legend(frameon=False, loc="upper left")
        for m in range(2):
            ax[2, m].set_xlabel("시작부터 [분]")
        f.suptitle(title, x=.02, ha="left", fontsize=12, fontweight="bold")
        f.tight_layout()
        f.savefig(os.path.join(a.out, k + ".png"), dpi=130)
        plt.close(f)
    print("\n저장:", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
