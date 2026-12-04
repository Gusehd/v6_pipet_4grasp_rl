#!/usr/bin/env python3
"""학습 중 자동 평가 ([eval] 줄, pipet_regrasp/rl/train_eval.py) 에서 성공률이 가장 높았던 checkpoint 를 <run>/best.pt 로 복사해 둔다.

    python3 scripts/track_best.py --log logs/train_<RUN>.log --run logs/rsl_rl/grasp3_press/<run 폴더> [--watch 60]

'[eval] iter N' 에서 평가한 정책 = model_<N-1>.pt (learn 구간이 끝날 때 저장된 것). 성공률이 같으면 에피소드가 짧은 쪽.
--watch 초 를 주면 학습이 끝날 때까지 그 간격으로 다시 본다 (Isaac 을 쓰지 않는다). 결과는 <run>/best.json, 평가 기록은 <run>/eval_history.csv.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

PAT = re.compile(r"^\[eval\] iter (\d+): 성공률 ([\d.]+) % \((\d+) / (\d+)\), 에피소드 ([\d.]+) 초 \(성공한 것 ([\d.na]+) 초\), 버튼 최대 ([\d.]+) mm, 유지 ([\d.]+) s, "
                 r"실패 놓침 ([\d.]+) / 기울기 ([\d.]+) / 힘 ([\d.]+) %")


def scan(log, run, by="auto"):
    rows = []
    for line in open(log, errors="ignore"):
        m = PAT.match(line)
        if m:
            it = int(m.group(1))
            rows.append({"iter": it, "success_pct": float(m.group(2)), "n": int(m.group(4)), "episode_s": float(m.group(5)),
                         "success_time_s": float(m.group(6)) if m.group(6) != "nan" else float("nan"), "press_peak_mm": float(m.group(7)),
                         "hold_s": float(m.group(8)), "fail_drop_pct": float(m.group(9)), "fail_tilt_pct": float(m.group(10)),
                         "fail_force_pct": float(m.group(11)), "checkpoint": "model_%d.pt" % (it - 1)})
    if not rows:
        return None
    # H 계열 (2026-11-26): [eval6] 줄이 있으면 1 순위 지표 = 정답 6DoF 범위 안 비율로 고른다 (같으면 위치 오차가 작은 쪽)
    pat6 = re.compile(r"^\[eval6\] iter (\d+): 범위 안 ([\d.]+) %, 위치 오차 ([\d.na]+) mm, 자세 오차 ([\d.na]+) deg, 누르는 동안 범위 안 ([\d.na]+) %")
    six = {}
    for line in open(log, errors="ignore"):
        m6 = pat6.match(line)
        if m6:
            six[int(m6.group(1))] = (float(m6.group(2)), float(m6.group(3)), float(m6.group(4)), float(m6.group(5)))
    for r in rows:
        if r["iter"] in six:
            r["pose_in_pct"], r["pose_mm"], r["pose_deg"], r["pose_click_in_pct"] = six[r["iter"]]
    with open(os.path.join(run, "eval_history.csv"), "w") as f:
        keys = list(rows[0])
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    have = [r for r in rows if os.path.isfile(os.path.join(run, r["checkpoint"]))]
    if not have:
        return None
    if by == "auto" and all("pose_in_pct" in r for r in have):
        # 2026-11-30 (1차조언 2.4): '범위 안' 은 0–2 % 대라 잡음으로 고르게 된다 -> 실패 합이 가장 적은 것 + 3 %p 안에서 6DoF 위치 오차 중앙이 가장 작은 것
        fs = lambda r: r["fail_drop_pct"] + r["fail_tilt_pct"] + r["fail_force_pct"]   # noqa: E731
        lo = min(fs(r) for r in have)
        best = min([r for r in have if fs(r) <= lo + 3.0], key=lambda r: (r["pose_mm"], r["pose_deg"]))
    else:
        best = max(have, key=lambda r: (r["success_pct"], -r["episode_s"]))
    meta = os.path.join(run, "best.json")
    old = json.load(open(meta)) if os.path.isfile(meta) else None
    if old is None or old["iter"] != best["iter"]:
        shutil.copy2(os.path.join(run, best["checkpoint"]), os.path.join(run, "best.pt"))
        json.dump(best, open(meta, "w"), ensure_ascii=False, indent=1)
        print(time.strftime("%H:%M"), "best -> iter %d (%s): 성공률 %.1f %%, 에피소드 %.1f 초" % (best["iter"], best["checkpoint"], best["success_pct"], best["episode_s"]), flush=True)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--watch", type=float, default=0.0)
    ap.add_argument("--by", default="auto", choices=["auto", "success"], help="auto: [eval6] 가 있으면 6DoF, success: 성공률 (H2 누르기 정책)")
    a = ap.parse_args()
    while True:
        scan(a.log, a.run, a.by)
        if not a.watch:
            break
        alive = subprocess.run(["pgrep", "-f", "rsl_rl/trai[n].py"], capture_output=True).returncode == 0
        if not alive:
            scan(a.log, a.run, a.by)
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
