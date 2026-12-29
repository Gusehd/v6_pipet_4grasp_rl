"""12-16: 실기 누르기 6 초 구간의 손가락별 전류 — 정책별 회 평균 (규칙 12-15 4 회, P4H_d2_S_tact0 6 회, P4H_r2s_S_tact0 3 회).
손가락마다 그림 하나 (cur_<손가락>.png). 값 = 그 손가락 4 관절 |전류| 합 [mA], 선 = 회 평균, 띠 = 회 최소–최대.
    python scripts/real_current_1216.py --out <폴더>
"""
import argparse
import glob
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

POL = [("규칙 (12-15, 4 회)", ["real_data/1215/robot_logs/push_tip_20261215_2*"], "#257de0"),
       ("P4H_d2_S_tact0 (12-16, 6 회)", ["real_data/1216/robot_logs/push_tip_20261216_112228", "real_data/1216/robot_logs/push_tip_20261216_115936"], "#f47230"),
       ("P4H_r2s_S_tact0 (12-16, 3 회)", ["real_data/1216/robot_logs/push_tip_20261216_114813"], "#00b894")]
FING = [("thumb", "엄지"), ("index", "검지"), ("middle", "중지"), ("ring", "약지"), ("pinky", "소지")]
TG = np.arange(0.05, 6.0001, 0.05)


def runs(pats):
    out = []
    for p in pats:
        for f in sorted(glob.glob(p + "/loop_*.csv")):
            x = pd.read_csv(f)
            c = np.abs(x[[f"cur_ma_{i}" for i in range(20)]].values).reshape(len(x), 5, 4).sum(-1)   # (T, 5)
            g = np.full((len(TG), 5), np.nan)
            m = TG <= x.t.values[-1] + 0.051                     # 일찍 멈춘 회 (112228-2, 5.3 s) 는 뒤를 비움
            for k in range(5):
                g[m, k] = np.interp(TG[m], x.t.values, c[:, k])
            out.append(g)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = [(lab, runs(p), col) for lab, p, col in POL]
    for k, (key, name) in enumerate(FING):
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for lab, d, col in data:
            y = d[:, :, k]
            with np.errstate(all="ignore"):
                ax.fill_between(TG, np.nanmin(y, 0), np.nanmax(y, 0), color=col, alpha=0.15, lw=0)
                mu = np.nanmean(y, 0)
            ax.plot(TG, mu, color=col, lw=2, label="%s · 6 초 평균 %.0f mA" % (lab, np.nanmean(mu)))
        ax.axvspan(0, 2, color="#efefef", zorder=0)
        ax.text(1.0, 0.97, "대기 2 초", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#666")
        ax.text(4.0, 0.97, "누르기", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#666")
        ax.set_xlim(0, 6.0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("시간 [s] (정책·규칙이 손을 움직이는 6 초)")
        ax.set_ylabel(f"{name} 4 관절 |전류| 합 [mA]")
        ax.set_title(f"{name} 전류 — 실기, 회 평균 (띠 = 회 최소–최대)", fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"cur_{key}.png"), dpi=110)
        plt.close(fig)
        print(name, " | ".join("%s %.0f" % (lab.split(" ")[0], np.nanmean(d[:, :, k])) for lab, d, _ in data))


if __name__ == "__main__":
    main()
