"""학습 로그 (rsl_rl 텍스트 출력) -> 학습 곡선 그림 (작은 그림 여러 개, 한 그림 한 지표).

    source ~/env_isaaclab/bin/activate && python scripts/plot_train_log.py logs/train_direct_v6fr.log docs/runs/img/direct_v6fr_curves.png
"""
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (로그 이름, 제목, 배율, 단위)
PANELS = [
    # 2026-11-20 부터의 로그 이름 (task/*, pipet_rl 과 같은 이름). 로그에 있는 것만, 앞에서부터 6 개를 그린다
    ("task/is_success", "성공률", 100, "%"),
    ("task/press_peak_mm", "버튼 최대 깊이", 1, "mm"),
    ("task/torque_sum_nms", "토크 합", 1, "N·m·s"),
    ("task/pre_press_mm", "딸깍 전에 눌린 깊이", 1, "mm"),
    ("task/hold_s", "성공 조건 유지 시간", 1, "s"),
    ("Mean latent loss", "z 추정 오차 (2 단계)", 1, ""),
    ("task/held", "끝까지 쥐고 있음", 100, "%"),
    ("task/episode_return", "에피소드 보상 합", 1, ""),
    ("Mean episode success_rate", "성공률", 100, "%"),
    ("Mean episode fail_force", "힘 초과 실패", 100, "%"),
    ("Mean episode fail_drop", "놓침 실패", 100, "%"),
    ("Mean episode button_max_mm", "버튼 최대 변위", 1, "mm"),
    ("Mean episode current_A_mean", "평균 손 전류 (추정)", 1, "A"),
    ("Mean action std", "행동 std (탐색 폭)", 1, ""),
    ("Mean behavior loss", "teacher 와 행동 차이 (증류 손실)", 1, ""),
]
INK, INK2, GRID, SURF, SERIES = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6"


def parse(path):
    it, rows, cur = None, [], {}
    for line in open(path, errors="ignore"):
        m = re.search(r"Learning iteration (\d+)/", line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"it": int(m.group(1))}
            continue
        if cur:
            for key, *_ in PANELS:
                if line.strip().startswith(key + ":"):
                    cur[key] = float(line.split(":")[-1])
    if cur:
        rows.append(cur)
    return rows


def main(log, out):
    rows = parse(log)
    for fam in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):          # CJK JP 글꼴에 한글 포함
        if any(fam in f.name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams["axes.unicode_minus"] = False
    panels = [p for p in PANELS if any(p[0] in r for r in rows)]          # 로그에 있는 지표만
    if any("Mean behavior loss" in r for r in rows):                     # 증류: std 는 고정이라 의미 없음 -> 손실
        panels = [p for p in panels if p[0] != "Mean action std"]
    panels = panels[:6]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), facecolor=SURF)
    for ax in axs.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (key, title, k, unit) in zip(axs.flat, panels):
        xs = [r["it"] for r in rows if key in r]
        ys = [r[key] * k for r in rows if key in r]
        ax.set_facecolor(SURF)
        ax.plot(xs, ys, color=SERIES, lw=2, solid_capstyle="round")
        if key == "Mean behavior loss":                                  # 0.5 -> 0.004: log 축
            ax.set_yscale("log")
            title += " (log)"
        ax.set_title(title + (f" [{unit}]" if unit else ""), loc="left", color=INK, fontsize=11)
        ax.grid(True, color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_xlabel("학습 회차", color=INK2, fontsize=9)
        if ys:                                                            # 마지막 값만 직접 표시
            ax.annotate((f"{ys[-1]:.2g}" if abs(ys[-1]) < 0.1 else f"{ys[-1]:.2f}") if abs(ys[-1]) < 10 else f"{ys[-1]:.1f}", (xs[-1], ys[-1]),
                        textcoords="offset points", xytext=(-4, 6), ha="right", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor=SURF)
    print("그림:", out, "회차", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
