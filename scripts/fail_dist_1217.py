"""12-17: 최고 teacher (P4H_rr0c model_7350) 실패 분포. RECORD_POSE 평가 궤적 (p4_traj_*.npz) 으로
(1) 끝까지 못 누른 에피소드의 최대 눌린 깊이, (2) 눌렀는데 밀린 에피소드의 손 안 피펫 6DoF 변화 (누르기 시작 순간 기준, 손바닥 좌표).

성공 판정 (env._click_update): 누르기 구간에서 [버튼 >= 10 mm, 밀림 < 5 mm, 회전 < 5°] 가 0.1 초 유지되는 순간이 한 번이라도 있으면 성공.
그래서 '밀림 실패' 의 대표값은 10 mm 이상 눌린 step 가운데 판정에 가장 가까웠던 순간 (max(mm/5, deg/5) 가 최소) 의 6DoF 로 잡는다.
    python scripts/fail_dist_1217.py --npz <p4_traj.npz> --out <폴더> [--title ...]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
C_FAIL, C_OK, C_ROT = "#e0662f", "#2f7fd6", "#7a5bd6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="P4H_rr0c model_7350 (최고 teacher)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.npz)
    k, btn, p, q = d["k"], d["btn"] * 1e3, d["p"] * 1e3, d["q"]          # mm, quat xyzw (손바닥 기준 피펫 root)
    succ, fail = d["success"] > 0.5, d["fail"]
    n_pol, pressed = int(d["n_policy"]), float(d["pressed_m"]) * 1e3
    T, N = btn.shape
    click = k > n_pol                                                       # 누르기 구간 step
    i0 = np.argmax(click, axis=0)                                           # env 마다 누르기 첫 step
    ar = np.arange(N)
    p0, q0 = p[i0, ar], q[i0, ar]
    dp = p - p0[None]                                                       # (T, N, 3) 손바닥 좌표 이동 mm
    qf = q.reshape(-1, 4)
    ok = np.isfinite(qf).all(1) & (np.linalg.norm(qf, axis=1) > 0.5)
    rv = np.full((T * N, 3), np.nan)
    rq0 = Rot.from_quat(np.repeat(q0[None], T, 0).reshape(-1, 4)[ok])
    rv[ok] = (Rot.from_quat(qf[ok]) * rq0.inv()).as_rotvec(degrees=True)  # 손바닥 좌표에서 본 회전 (deg)
    rv = rv.reshape(T, N, 3)
    mm = np.linalg.norm(dp, axis=-1)
    deg = np.linalg.norm(rv, axis=-1)
    with np.errstate(all="ignore"):
        bmax = np.nanmax(np.where(click, btn, np.nan), axis=0)
    unpressed = ~succ & (bmax < pressed)
    slipfail = ~succ & (bmax >= pressed)
    # 판정에 가장 가까웠던 순간 (10 mm 이상 눌린 step 가운데)
    score = np.maximum(mm / 5.0, deg / 5.0)
    score = np.where(click & (btn >= pressed) & np.isfinite(score), score, np.inf)
    ib = np.argmin(score, axis=0)
    best = {"mm": mm[ib, ar], "deg": deg[ib, ar], "dp": dp[ib, ar], "rv": rv[ib, ar]}
    sf = slipfail
    pos_only = sf & (best["mm"] >= 5) & (best["deg"] < 5)
    rot_only = sf & (best["mm"] < 5) & (best["deg"] >= 5)
    both = sf & (best["mm"] >= 5) & (best["deg"] >= 5)
    edge = sf & (best["mm"] < 5) & (best["deg"] < 5)                        # 정책 step (20 Hz) 기록으로는 기준 안인 순간이 있었지만 0.1 초 연속 유지는 못함
    forced = ~succ & ~np.isfinite(bmax)                                     # 누르기 전에 힘 초과 등으로 끝남
    nf = int((~succ).sum())
    summ = {"n": N, "success": int(succ.sum()), "fail": nf,
            "unpressed": int(unpressed.sum()), "unpressed_force_term": int((unpressed & (fail == 3)).sum()),
            "slip_fail": int(sf.sum()), "slip_pos_only": int(pos_only.sum()), "slip_rot_only": int(rot_only.sum()), "slip_both": int(both.sum()), "slip_edge_hold": int(edge.sum()), "ended_before_press": int(forced.sum()),
            "unpressed_bmax_mm": np.percentile(bmax[unpressed], [10, 50, 90]).round(2).tolist() if unpressed.any() else None,
            "slip_best_mm_med": float(np.median(best["mm"][sf])), "slip_best_deg_med": float(np.median(best["deg"][sf])),
            "slip_best_dp_med_mm": np.median(best["dp"][sf], 0).round(2).tolist(), "slip_best_rv_med_deg": np.median(best["rv"][sf], 0).round(2).tolist(),
            "slip_best_dp_absmed_mm": np.median(np.abs(best["dp"][sf]), 0).round(2).tolist(), "slip_best_rv_absmed_deg": np.median(np.abs(best["rv"][sf]), 0).round(2).tolist()}
    json.dump(summ, open(os.path.join(a.out, "fail_summary.json"), "w"), ensure_ascii=False, indent=1)

    # 그림 1: 실패 구성
    fig, ax = plt.subplots(figsize=(10, 3.0))
    parts = [("끝까지 못 누름 (10 mm 미만)", summ["unpressed"], C_FAIL), ("밀림: 위치만 ≥ 5 mm", summ["slip_pos_only"], "#f0a35e"),
             ("밀림: 회전만 ≥ 5°", summ["slip_rot_only"], C_ROT), ("밀림: 위치·회전 모두", summ["slip_both"], "#b07cc6"),
             ("경계 (기준 안 순간이 0.1 초 못 감)", summ["slip_edge_hold"], "#9aa4ae"), ("누르기 전 힘 초과로 끝남", summ["ended_before_press"], "#57606a")]
    x = 0
    for lab, v, c in parts:
        ax.barh(0, v, left=x, color=c, edgecolor="white", lw=2)
        if v:
            ax.text(x + v / 2, 0, f"{v}\n{100 * v / nf:.0f}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        x += v
    ax.set_yticks([])
    ax.set_xlim(0, nf)
    ax.set_xlabel("실패 에피소드 수")
    ax.set_title(f"{a.title}: 실패 {nf} / {N} 의 구성 (성공 {100 * succ.mean():.1f} %)", loc="left", color=INK)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts], [l for l, _, _ in parts], ncol=3, fontsize=8, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.35))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fail_breakdown.png"), dpi=140)
    plt.close(fig)

    # 그림 2: 끝까지 못 누른 에피소드의 최대 깊이 (+ 전체 분포)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(0, 12.75, 0.5)
    ax.hist(bmax[succ | slipfail], bins=bins, color=C_OK, alpha=0.35, label=f"10 mm 넘게 누름 ({int((succ | slipfail).sum())})")
    ax.hist(bmax[unpressed], bins=bins, color=C_FAIL, label=f"끝까지 못 누름 ({int(unpressed.sum())})")
    ax.axvline(pressed, color=INK, ls="--", lw=1)
    ax.text(pressed, ax.get_ylim()[1] * 0.95, " 기준 10 mm", color=INK, va="top")
    ax.set_xlabel("누르기 구간 최대 버튼 깊이 [mm]")
    ax.set_ylabel("에피소드 수")
    ax.set_title("끝까지 못 누른 에피소드는 얼마나 눌렀나", loc="left", color=INK)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "unpressed_depth.png"), dpi=140)
    plt.close(fig)

    # 그림 3: 밀림 실패 - 위치 mm vs 회전 deg (판정에 가장 가까웠던 순간), 성공은 옅게
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.scatter(best["mm"][succ], best["deg"][succ], s=10, color=C_OK, alpha=0.35, label=f"성공 ({int(succ.sum())})")
    ax.scatter(best["mm"][sf], best["deg"][sf], s=16, color=C_FAIL, label=f"밀림 실패 ({int(sf.sum())})")
    ax.axvline(5, color=INK, ls="--", lw=1)
    ax.axhline(5, color=INK, ls="--", lw=1)
    ax.set_xlabel("위치 변화 [mm]  (누르기 시작 순간 대비)")
    ax.set_ylabel("회전 변화 [°]")
    ax.set_title("밀림 실패: 판정에 가장 가까웠던 순간의 위치·회전", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "slip_pos_rot.png"), dpi=140)
    plt.close(fig)

    # 그림 4: 밀림 실패의 6DoF 성분 (손바닥 좌표 x y z 이동, x y z 축 회전)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, key, lab, unit, c in ((axs[0], "dp", ["x", "y", "z"], "mm", C_FAIL), (axs[1], "rv", ["x 축", "y 축", "z 축"], "°", C_ROT)):
        vs = [best[key][sf, j] for j in range(3)]
        vo = [best[key][succ, j] for j in range(3)]
        pos = np.arange(3)
        b1 = ax.boxplot(vo, positions=pos - 0.18, widths=0.3, patch_artist=True, showfliers=False)
        b2 = ax.boxplot(vs, positions=pos + 0.18, widths=0.3, patch_artist=True, showfliers=False)
        for b, col in ((b1, C_OK), (b2, c)):
            for box in b["boxes"]:
                box.set(facecolor=col, alpha=0.55, edgecolor=col)
            for m in b["medians"]:
                m.set(color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(pos)
        ax.set_xticklabels(lab)
        ax.set_ylabel(f"변화 [{unit}]")
        ax.set_title(("이동 (손바닥 좌표)" if key == "dp" else "회전 (손바닥 좌표 축 둘레)"), loc="left", color=INK, fontsize=11)
        style(ax)
    axs[1].legend([b1["boxes"][0], b2["boxes"][0]], ["성공", "밀림 실패"], frameon=False)
    fig.suptitle("밀림 실패의 6DoF 성분 (누르기 시작 순간 대비, 판정에 가장 가까웠던 순간)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "slip_6dof.png"), dpi=140)
    plt.close(fig)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
