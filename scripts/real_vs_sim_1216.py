"""12-16: 실기 push 6 초 구간 (loop_*.csv) 과 sim 결정적 평가 궤적 (p4_traj_*.npz, 외란 0) 을 정책별로 나란히.
    python scripts/real_vs_sim_1216.py --out <폴더>
그림 1 (ts.png): 행 = 규칙 / P4H_d2_S / P4H_r2s_S, 열 = 엄지 J0 (옆 돌림), 엄지 J2 (누름), 검지 J3 (관절 6), 손가락 접촉 수.
  sim = 중앙값 + 25–75 % 띠 (새 시작, d2 는 옛 시작도), 실기 = 회마다 선.
그림 2 (cur.png): 실기 엄지 J2 전류 (정책 vs 규칙) — sim 은 step 별 전류를 기록하지 않아 손가락별 평균 |전류| 막대 (cur_bar.png) 로만 비교.
표 (table.json): sim 성공·딸깍·놓침, 실기 관찰.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matplotlib import font_manager  # noqa: E402
for _f in glob.glob("/usr/share/fonts/**/NotoSansCJK-Regular.ttc", recursive=True)[:1]:
    font_manager.fontManager.addfont(_f)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
G = "logs/rsl_rl/grasp3_press/"
SIM = {  # 이름: (traj, eval)
    "rule_new": (G + "2026-12-15_22-35-35_P4H_r2s/p4_traj_1024_rule_R2S_noDist.npz", G + "2026-12-15_22-35-35_P4H_r2s/eval_1024_rule_R2S_noDist.npz"),
}
for R, S in [("P4H_d2_S", "old"), ("P4H_d2_S", "new"), ("P4H_r2s_S", "new")]:
    t = glob.glob(G + f"*_{R}/p4_traj_512_{R}_{S}_noDist_cmp.npz")
    if t:
        SIM[f"{R}_{S}"] = (t[0], t[0].replace("p4_traj_", "eval_"))
REAL = [("rule", "real_data/1215/robot_logs/push_tip_20261215_2*"), ("P4H_d2_S", "real_data/1216/robot_logs/push_tip_20261216_112228"),
        ("P4H_r2s_S", "real_data/1216/robot_logs/push_tip_20261216_114813"), ("P4H_d2_S", "real_data/1216/robot_logs/push_tip_20261216_115936")]
# 사용자 관찰 (real_data/1216/README.md, 1215 README): 누름 / 팁 빠짐 / 놓침. None = 모름
OBS = {"201426-01": (1, 1, 0), "202435-01": (1, 1, 0), "202435-02": (1, 1, 0), "203120-01": (1, 1, 0),
       "112228-01": (None, None, 0), "112228-02": (None, 0, None), "112228-03": (None, None, None),
       "114813-01": (0, 0, 1), "114813-02": (0, 0, 1), "114813-03": (0, 0, 1),
       "115936-01": (1, 0, 1), "115936-02": (1, 1, 0), "115936-03": (1, 0, 1)}
BFS = [6 + f + 5 * k for f in range(5) for k in range(4)]   # sim joint_pos 순서 -> 실기 관절 0..19
FING = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
C_SIM, C_SIM2, C_REAL = "#257de0", "#6a4ce2", "#f47230"
HPA_THR = 10.0   # 실기 접촉: 시작 대비 +10 hPa (추측 임계값 — 규칙 실기에서 검지만 20–66 hPa)
FF_THR = 0.5     # sim 접촉: 손가락 힘 0.5 N


def load_real():
    out = []
    for pol, pat in REAL:
        for f in sorted(glob.glob(pat + "/loop_*.csv")):
            x = pd.read_csv(f)
            name = f.split("/")[-2][-6:] + "-" + f[-6:-4]
            q = x[[f"q_deg_{i}" for i in range(20)]].values
            c = x[[f"cur_ma_{i}" for i in range(20)]].values
            h = x[[f"hpa_{g}_P{k}" for g in FING for k in (1, 2, 3)]].values
            dh = (h - h[0]).reshape(len(h), 5, 3).max(-1)
            out.append(dict(pol=pol, name=name, t=x.t.values, q=q, c=c, ncon=(dh > HPA_THR).sum(-1), obs=OBS.get(name)))
    return out


def load_sim(k):
    d = np.load(SIM[k][0])
    jq = np.degrees(d["jq"])[..., BFS]          # (T, N, 20)
    ncon = (d["ff"] > FF_THR).sum(-1).astype(float)
    ncon[~np.isfinite(d["jq"][..., 0])] = np.nan
    t = (np.arange(jq.shape[0]) + 1) * float(d["step_dt"])
    e = np.load(SIM[k][1])
    return dict(t=t, q=jq, ncon=ncon, btn=d["btn"], pressed=float(d["pressed_m"]), success=d["success"], fail=d["fail"], ev=e)


def band(ax, t, y, col, lab):
    with np.errstate(all="ignore"):
        lo, md, hi = np.nanpercentile(y, 25, 1), np.nanmedian(y, 1), np.nanpercentile(y, 75, 1)
    ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(t, md, color=col, lw=2, label=lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    real = load_real()
    sims = {k: load_sim(k) for k in SIM}
    rows = [("rule", ["rule_new"], "규칙 (엄지 규칙 push_tip)"), ("P4H_d2_S", ["P4H_d2_S_old", "P4H_d2_S_new"], "P4H_d2_S_tact0"),
            ("P4H_r2s_S", ["P4H_r2s_S_new"], "P4H_r2s_S_tact0")]
    cols = [(0, "엄지 J0 (옆 돌림) [deg]"), (2, "엄지 J2 (누름) [deg]"), (6, "검지 J3 (관절 6) [deg]"), ("ncon", "접촉 손가락 수 (실기 촉각은 참고만*)")]
    fig, axs = plt.subplots(3, 4, figsize=(17, 10), sharex=True)
    for r, (pol, sk, title) in enumerate(rows):
        for c, (j, lab) in enumerate(cols):
            ax = axs[r, c]
            for i, k in enumerate(sk):
                if k not in sims:
                    continue
                s = sims[k]
                y = s["ncon"] if j == "ncon" else s["q"][..., j]
                band(ax, s["t"], y, C_SIM if i == len(sk) - 1 else C_SIM2, "sim " + ("새 시작" if k.endswith("new") else "옛 시작") + " 중앙·IQR")
            for n, x in enumerate([x for x in real if x["pol"] == pol]):
                y = x["ncon"] if j == "ncon" else x["q"][:, j]
                ax.plot(x["t"], y, color=C_REAL, lw=1, alpha=0.8, label="실기 (회마다)" if n == 0 else None)
            ax.axvline(2.0, color="#999", lw=0.8, ls="--")
            ax.grid(alpha=0.25)
            if r == 0:
                ax.set_title(lab, fontsize=11)
            if c == 0:
                ax.set_ylabel(title, fontsize=11)
            if r == 2:
                ax.set_xlabel("시간 [s] (0–2 대기, 2–6 누르기)")
        axs[r, 0].legend(fontsize=8, loc="best")
    fig.suptitle("sim (외란 0, 결정적) vs 실기 — 누르기 6 초 구간", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ts.png"), dpi=110)

    # 실기 엄지 J2 전류
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, (pol, _, title) in zip(axs, rows):
        for x in [x for x in real if x["pol"] == pol]:
            ax.plot(x["t"], x["c"][:, 2], lw=1.2, label=x["name"])
        ax.axvline(2.0, color="#999", lw=0.8, ls="--")
        ax.axhline(800, color="#dc3c3d", lw=0.8, ls=":")
        ax.set_title(title + " — 실기 엄지 J2 전류")
        ax.set_xlabel("시간 [s]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("mA (점선 = 800 mA 한도)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "cur.png"), dpi=110)

    # 손가락별 평균 |전류|: sim (cur_j_ma, 에피소드 평균) vs 실기 (6 초 평균)
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    xx = np.arange(5)
    for ax, (pol, sk, title) in zip(axs, rows):
        if sk[-1] not in sims:
            continue
        s = sims[sk[-1]]["ev"]["cur_j_ma"].reshape(-1, 5, 4).sum(-1) / 4
        rr = np.array([np.abs(x["c"]).reshape(-1, 5, 4).mean((0, 2)) for x in real if x["pol"] == pol])
        ax.bar(xx - 0.2, np.nanmean(s, 0), 0.38, color=C_SIM, label="sim 새 시작 (1024/512 평균)")
        ax.bar(xx + 0.2, rr.mean(0), 0.38, color=C_REAL, label=f"실기 ({len(rr)} 회 평균)")
        ax.set_xticks(xx, ["엄지", "검지", "중지", "약지", "소지"])
        ax.set_title(title)
        ax.grid(alpha=0.25, axis="y")
    axs[0].set_ylabel("손가락 평균 |전류| [mA/관절]")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "cur_bar.png"), dpi=110)

    # 표
    tab = {}
    for k, s in sims.items():
        click = np.nanmax(np.where(np.isfinite(s["btn"]), s["btn"], 0), 0) >= s["pressed"]
        N = len(s["success"])
        q0 = s["q"][:, :, 0]
        i2 = int(round(2.0 / (s["t"][1] - s["t"][0]))) - 1
        tab[k] = dict(n=N, success=float(np.mean(s["success"] > 0)), click=float(click.mean()), drop=float(np.mean(s["fail"] == 1)),
                      j0_2s=float(np.nanmedian(q0[i2])), j0_end=float(np.nanmedian([c[np.isfinite(c)][-1] for c in q0.T if np.isfinite(c).any()])), idx6_2s=float(np.nanmedian(s["q"][i2, :, 6])),
                      cur_thumb=float(np.nanmean(s["ev"]["cur_j_ma"][:, :4])), cur_idx=float(np.nanmean(s["ev"]["cur_j_ma"][:, 4:8])))
    for x in real:
        i2 = int(np.argmin(abs(x["t"] - 2.0)))
        tab["real_" + x["pol"] + "_" + x["name"]] = dict(obs=x["obs"], j0_2s=float(x["q"][i2, 0]), j0_end=float(x["q"][-1, 0]), idx6_2s=float(x["q"][i2, 6]),
                                                          curJ2_max=float(x["c"][:, 2].max()), T=float(x["t"][-1]))
    json.dump(tab, open(os.path.join(a.out, "table.json"), "w"), indent=1, ensure_ascii=False)
    for k, v in tab.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
