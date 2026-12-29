#!/usr/bin/env python3
"""run_push_tip.py — 팁 버리기 (rdy_push_tip -> push_tip) 구간을 실기에서 정책 (P4G_a_S) 또는 규칙으로 돌리고, 사람이 키로 관찰 태그를 단다.

CES_2027/motion_sequence_vision.py 의 손·팔·센서 기록을 그대로 가져다 쓴다 (그 파일은 고치지 않는다).

    python deploy/run_push_tip.py --dry-run            # 하드웨어 없이 순서·화면만
    python deploy/run_push_tip.py --empty              # 빈손: 팔은 안 움직이고 손만 rdy_push_tip -> 6 초 루프 (첫 안전 확인)
    python deploy/run_push_tip.py                      # (기본 = 전체 순서) 집기 -> 팁 끼우기·흡입·분주 -> 팁 버리기 자리 -> 정책 6 초 -> 내려놓기
    python deploy/run_push_tip.py --rule               # 같은 순서, 4지는 규칙 rdy_push_tip 그대로 (비교 기준)
    python deploy/run_push_tip.py --short              # 팁 끼우기·흡입·분주를 건너뛰는 축약 순서 (디버그용)
    옵션: --runs N (집기부터 N 회), --yes (확인 안 묻기), --ces-dir, --bundle, --log

순서 (한 회)
    1. 손 ready, 압력 영점 (아무것도 안 닿은 값)
    2. 규칙: 피펫 집기·고쳐 잡기 (st_grasp, st_regrasp) -> rdy_push_button3 -> 팔 lifting -> move_remove_tip (st_return_lift 의 반대 직선)
       --full 이면 그 사이에 손목 돌리기·팁 끼우기 (압력센서 판단, 애매하면 y/n)·흡입·분주 -> move_remove_tip (CES sequence() 와 같다)
    3. 규칙: 손 rdy_push_tip, 팔 remove_tip_down (CES st_remove_tip 과 같다)
    4. 쥔 상태 메모 (사진 대신) -> 시작 확인
    5. 6 초 루프 (20 Hz): 0-2 초 대기 (4지 = 정책 / 규칙, 엄지 = rdy_push_tip), 2 초부터 엄지 규칙 push_tip (0.5 초 램프, 800 mA)
    6. 엄지 J2 로 버튼 판정 (CES 와 같은 58°) -> 엄지 rdy_push_tip 으로 복귀 -> 한 줄 요약
    7. 규칙: 팔 move_remove_tip -> lifting -> 내려놓기 (st_return_lift, st_place)

팔은 루프 동안 remove_tip_down 에 멈춰 있다 (sim P4G 도 팔이 고정된 채 외력만 받는다).
기록 (deploy/logs/push_tip_<시각>/): sensor/ (CES SensorLogger 50 Hz, events.csv 에 태그도), loop_NN.csv (20 Hz 관측·목표), tags.csv, runs.csv, place.csv (거치대 내려놓기)
"""
import argparse
import csv
import os
import select
import sys
import termios
import threading
import time
import tty

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hw import PRESSURE_NAMES, FakeHand, HandFault, MsFullHand, OVERLOAD_BIT  # noqa: E402
from policy_runner import PolicyRunner  # noqa: E402

DT = 0.05
N_WAIT, N_TOTAL = 40, 120          # 2 초 대기 뒤 누르기, 모두 6 초 (묶음 k_snap 564 -> n_policy 604 -> n_act 684)
RAMP_S = 0.5                       # 엄지 push_tip 램프 (CES hand.pose("push_tip", ms=500))
FINGER_MA, THUMB_MA = 300.0, 800.0
MAX_STEP_DEG = 15.0                # 4지 목표 한 step 변화 제한 (run_policy_core.py 와 같다)
J2_MAX_DEG = 70.0                      # 12-28: 정상 60-65°, 버튼을 못 만난 회 75-77° (실기 5 회)

# 키 -> 태그. 루프 동안 한 글자로 누른다 (엔터 필요 없음)
KEYS = {
    "0": "그대로",
    "1": "조금 밀림 (<5mm)",
    "2": "크게 밀림 (>5mm)",
    "t": "기울어짐",
    "k": "딸깍 (끝까지 눌림)",
    "h": "반만 눌림",
    "d": "놓침",
    "v": "떨림/튐",
    "m": "메모 (끝나고 적기)",
    " ": "표시 (뭔가 있었음)",
}
KEY_HELP = "  키: " + " / ".join(f"{'␣' if k == ' ' else k} {v}" for k, v in KEYS.items())


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Tagger:
    """루프 동안 키 한 글자를 읽어 태그로 남긴다 (터미널을 cbreak 로 바꾸고, 끝나면 되돌린다).
    태그는 tags.csv 와 CES 센서 기록 events.csv (mark_step "tag:...") 에 같은 시각으로 들어간다."""

    def __init__(self, ms, path):
        self.ms, self.on = ms, sys.stdin.isatty()
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(["run", "mode", "t_s", "phase", "key", "tag", "memo"])
        self.run = self.mode = None
        self.t0, self.phase, self.tags = None, "", []
        self._stop = threading.Event()
        self._th = None

    def start(self, run, mode):
        self.run, self.mode, self.tags = run, mode, []
        self.t0 = time.monotonic()
        if not self.on:
            print("[tag] 터미널이 아니라 키 태그를 받지 않는다")
            return
        self._old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while not self._stop.is_set():
            if select.select([sys.stdin], [], [], 0.05)[0]:
                c = sys.stdin.read(1).lower()
                if c in KEYS:
                    self.add(c, KEYS[c])

    def add(self, key, tag):
        t = time.monotonic() - self.t0
        self.tags.append([t, self.phase, key, tag, ""])
        self.ms.mark_step(f"tag:{tag}")
        print(f"    [tag {t:4.1f}s] {tag}", flush=True)

    def stop(self):
        if self._th is not None:
            self._stop.set()
            self._th.join(0.5)
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)
            self._th = None
        for row in self.tags:                    # m 키는 지금 적는다
            if row[2] == "m":
                row[4] = input(f"  메모 ({row[0]:.1f}s, {row[1]}): ").strip()
        for row in self.tags:
            self.w.writerow([self.run, self.mode, f"{row[0]:.2f}"] + row[1:])
        self.f.flush()
        return self.tags


def policy_step(runner, r, virtual_thumb):
    """정책 한 step. virtual_thumb 이면 관측의 엄지 관절각·속도를 실제 대신 sim 엄지 (= 정책 묶음의 엄지 목표: rdy_push_tip -> push_tip 규칙) 로 준다.
    엄지를 든 자세 (up) 로 시작할 때 쓴다 - 학습 때 엄지는 늘 rdy_push_tip 이었으므로 실제 엄지를 그대로 주면 관측이 학습 범위를 벗어난다."""
    q, qd = runner.deg_to_rad(r["q_deg"]), runner.deg_to_rad(r["qd_deg_s"])
    if virtual_thumb:
        th = runner.hand_target[:4].copy()
        prev = getattr(runner, "_vth", None)
        q[:4], qd[:4] = th, (np.zeros(4) if prev is None else (th - prev) / DT)
        runner._vth = th
    return runner.step(q, qd, r["cur_ma"], r["pressure_hpa"], "hpa")


def push_window(io, runner, rdy, push, tagger, log_path, max_step_deg, start=None, release_after=0.0, ok_deg=58.0, idle=None, wait_s=N_WAIT * DT):
    """rdy_push_tip 에 도착해 팔이 멈춘 상태에서 6 초. runner = None 이면 규칙 (4지 = rdy_push_tip 그대로).
    start: 손이 실제로 있는 시작 자세 (엄지 up 이면 rdy 와 엄지만 다르다). 엄지는 start -> push 로 누른다. 정책은 늘 CES rdy 에서 시작한다.
    release_after > 0 (12-28): 누르기 시작 뒤 엄지 J2 가 ok_deg 를 넘고 이 시간 [초] 이 지나면 6 초를 다 기다리지 않고 끝낸다. 안 넘으면 6 초 그대로.
    idle: 닿지 않을 때 압력 18 개 [hPa]. 주면 누르기 직전 중지 끝 압력을 찍는다 (12-28 분석: 15 hPa 아래면 걸리기 쉽다).
    wait_s (12-28): 누르기 전 대기 [초]. 2.0 보다 짧으면 정책의 시각을 그만큼 건너뛰어 바로 누르기 구간을 보여 준다 (sim eval_policy WAIT_SKIP 과 같다).
    돌려주는 값: (마지막 목표 deg 20, 마지막 관절각 deg 20, 멈춘 이유 또는 None)."""
    rdy, push = np.asarray(rdy, dtype=np.float64), np.asarray(push, dtype=np.float64)
    start = rdy.copy() if start is None else np.asarray(start, dtype=np.float64)
    virtual = bool(np.abs(start[:4] - rdy[:4]).max() > 0.5)
    all20 = runner is not None and runner.b.get("policy_fingers") == "all"  # P4H (12-15~): 엄지도 정책 (목표·전류 20 개 그대로, 규칙 push_tip 안 씀)
    if all20 and virtual:
        raise ValueError("엄지까지 정책인 묶음은 엄지 든 자세 (--thumb-pose up) 로 시작할 수 없다")
    if runner is not None:
        runner.start_from(hand_target=runner.deg_to_rad(rdy))
        runner._vth = None
        assert runner.n_policy - runner.k == N_WAIT and runner.n_act - runner.k == N_TOTAL, "묶음 시각표가 2 초 + 4 초가 아니다"
    n_wait = int(round(wait_s / DT))
    skip, n_total = N_WAIT - n_wait, N_TOTAL - N_WAIT + n_wait
    goal = start.copy()
    f = open(log_path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "wall", "phase"] + [f"q_deg_{i}" for i in range(20)] + [f"cur_ma_{i}" for i in range(20)] + [f"hpa_{n}" for n in PRESSURE_NAMES]
               + [f"goal_deg_{i}" for i in range(20)] + [f"goal_ma_{i}" for i in range(20)] + [f"action_{i}" for i in range(20)])
    print(f"\n[0.0 s] 대기 시작 — 피펫이 그대로 있나 보세요 ({wait_s:g} 초 뒤 엄지가 누릅니다)")
    print(KEY_HELP, flush=True)
    tagger.phase = "대기"
    tagger.ms.mark_step("push_tip:wait")
    stop_reason, slow, clipped, q = None, 0, 0, rdy.copy()
    i_ok, t_end, mid = None, n_total * DT, PRESSURE_NAMES.index("Middle_P1")
    t0 = time.monotonic()
    try:
        for i in range(n_total):
            tick = time.monotonic()
            t = i * DT
            if i == n_wait:
                if runner is not None:
                    runner.k += skip
                print(f"[{t:.1f} s] 엄지 누르기 시작 — 밀림 · 딸깍 보세요", flush=True)
                tagger.phase = "누르기"
                tagger.ms.mark_step("push_tip:push")
            r = io.read()
            q = np.asarray(r["q_deg"], dtype=np.float64)
            if not np.all(np.isfinite(q)):
                raise RuntimeError("관절각을 읽지 못했다")
            if i == n_wait and idle is not None:
                m = float(r.get("pressure_raw_hpa", r["pressure_hpa"])[mid]) - float(idle[mid])
                print(f"[쥔 상태] 누르기 직전 중지 끝 압력 +{m:.1f} hPa ({'중지에 안 얹힌 듯, 걸리기 쉬움' if m < 15.0 else '정상'})", flush=True)
            if i > n_wait and i_ok is None and q[2] >= ok_deg:
                i_ok = i
            if release_after > 0 and i_ok is not None and (i - i_ok) * DT >= release_after - 1e-6:
                t_end = t
                print(f"[{t:.1f} s] 다 눌림 ({i_ok * DT:.2f} s 에 J2 {ok_deg:g}° 넘음) + {release_after:g} s -> 바로 뗀다", flush=True)
                break
            ma = np.full(20, FINGER_MA)
            act = np.zeros(20)
            if runner is not None:
                tgt, ma_p = policy_step(runner, r, virtual)
                pol = runner.rad_to_deg(tgt)
                fingers = pol[4:20]
                ma[4:20] = ma_p[4:20]
                act = runner.prev_action
            else:
                fingers = rdy[4:20]
            d = fingers - goal[4:20]
            if np.abs(d).max() > max_step_deg:
                fingers = goal[4:20] + np.clip(d, -max_step_deg, max_step_deg)
                clipped += 1
            goal[4:20] = fingers
            if all20:                                                       # 엄지: 정책 (같은 step 제한)
                d = pol[:4] - goal[:4]
                if np.abs(d).max() > max_step_deg:
                    clipped += 1
                goal[:4] += np.clip(d, -max_step_deg, max_step_deg)
                ma[:4] = ma_p[:4]
            elif i < n_wait:                                                # 엄지: 규칙 (start -> push_tip)
                goal[:4] = start[:4]
            else:
                goal[:4] = start[:4] + (push[:4] - start[:4]) * min_jerk((t - n_wait * DT) / RAMP_S)
                ma[:4] = THUMB_MA
            io.write(goal, ma)
            w.writerow([f"{time.monotonic() - t0:.3f}", f"{time.time():.3f}", tagger.phase] + [round(float(v), 2) for v in q] + [round(float(v), 1) for v in r["cur_ma"]]
                       + [round(float(v), 1) for v in r.get("pressure_raw_hpa", r["pressure_hpa"])]
                       + [round(float(v), 2) for v in goal] + [round(float(v), 1) for v in ma] + [round(float(v), 4) for v in act])
            spent = time.monotonic() - tick
            slow = slow + 1 if spent > 2.0 * DT else 0
            if slow >= 5:
                raise RuntimeError(f"루프가 느리다 ({spent * 1e3:.0f} ms) - 멈춘다")
            time.sleep(max(0.0, DT - spent))
    except HandFault as e:
        io.hold()
        if not (i >= n_wait and e.bits == OVERLOAD_BIT):
            raise
        stop_reason = f"누르기 중 손 과부하 0x{e.bits:04X} (t = {i * DT:.1f} s)"   # run_policy_core.py 와 같게: 누르기 과부하는 끝으로 본다
        print(f"[loop] {stop_reason} - 전류를 내리고 끝낸다 (피펫은 쥔 채)")
    except (KeyboardInterrupt, RuntimeError):
        io.hold()
        print("[loop] 멈춤 - 지금 목표로 붙잡고 있다 (토크 유지)")
        raise
    finally:
        f.close()
    print(f"[{t_end:.1f} s] 끝 (목표 변화 제한에 걸린 step {clipped})")
    return goal, q, stop_reason


def regrasp_window(io, runner, tagger, log_path, grasp2_deg, max_step_deg, replay=None):
    """재파지 정책 (RG, 12-23). CES st_regrasp 를 대신한다. grasp2 자세로 피펫을 들고 팔이 멈춘 상태에서:
    규칙 index_out·index_out2 (2.4 초, 행동 0 - 정책이 볼 이력 1.5 초를 채운다) -> 정책 5 초 -> 끝 목표 = 규칙 grasp4. 돌려주는 값: (멈춘 이유 또는 None, 넘길 때 관절각).
    replay (12-28): 손 목표 [정책 step, 20] rad. 주면 정책 구간에서 정책 출력 대신 이 목표를 그대로 낸다 (반응 없음. 전류 상한은 묶음 그대로)."""
    ks, ke = int(runner.b["k_snap"]), int(runner.b["k_pol"])
    k0 = ks - int(round(2.4 / DT))
    diff = float(np.abs(runner.rad_to_deg(runner.ref[k0]) - np.asarray(grasp2_deg, dtype=np.float64)).max())
    if diff > 1.0:
        raise RuntimeError(f"CES grasp2 가 묶음의 규칙과 {diff:.1f}° 다르다 - 묶음을 다시 만들어야 한다")
    runner.start_from(hand_target=runner.ref[k0], k=k0, ref_delta=np.zeros(20), push_off=np.zeros(20))
    goal = runner.rad_to_deg(runner.ref[k0]).copy()
    if isinstance(io, FakeHand):
        io.q = goal.copy()
    f = open(log_path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "wall", "phase"] + [f"q_deg_{i}" for i in range(20)] + [f"cur_ma_{i}" for i in range(20)] + [f"hpa_{n}" for n in PRESSURE_NAMES]
               + [f"goal_deg_{i}" for i in range(20)] + [f"goal_ma_{i}" for i in range(20)] + [f"action_{i}" for i in range(20)])
    print("\n[재파지] 규칙으로 고리 떼기 2.4 초 -> 정책 5 초", flush=True)
    print(KEY_HELP, flush=True)
    tagger.phase = "고리 떼기"
    tagger.ms.mark_step("regrasp:index_out")
    why, slow, clipped, q, t0 = None, 0, 0, goal.copy(), time.monotonic()
    try:
        for i in range(ke - k0):
            tick = time.monotonic()
            if k0 + i == ks:
                print("[재파지] 정책 시작" if replay is None else "[재파지] 녹화 모션 재생 시작 (반응 없음)", flush=True)
                tagger.phase = "재파지"
                tagger.ms.mark_step("regrasp:policy")
            r = io.read()
            q = np.asarray(r["q_deg"], dtype=np.float64)
            if not np.all(np.isfinite(q)):
                raise RuntimeError("관절각을 읽지 못했다")
            tgt, ma = runner.step(runner.deg_to_rad(q), runner.deg_to_rad(r["qd_deg_s"]), r["cur_ma"], r["pressure_hpa"], "hpa")
            if replay is not None and k0 + i >= ks:
                tgt = replay[k0 + i - ks]
            d = runner.rad_to_deg(tgt) - goal
            clipped += int(np.abs(d).max() > max_step_deg)
            goal = goal + np.clip(d, -max_step_deg, max_step_deg)
            io.write(goal, ma)
            w.writerow([f"{time.monotonic() - t0:.3f}", f"{time.time():.3f}", tagger.phase] + [round(float(v), 2) for v in q] + [round(float(v), 1) for v in r["cur_ma"]]
                       + [round(float(v), 1) for v in r.get("pressure_raw_hpa", r["pressure_hpa"])]
                       + [round(float(v), 2) for v in goal] + [round(float(v), 1) for v in ma] + [round(float(v), 4) for v in runner.prev_action])
            spent = time.monotonic() - tick
            slow = slow + 1 if spent > 2.0 * DT else 0
            if slow >= 5:
                raise RuntimeError(f"루프가 느리다 ({spent * 1e3:.0f} ms) - 멈춘다")
            time.sleep(max(0.0, DT - spent))
    except HandFault as e:
        io.hold()
        why = f"재파지 중 손 이상 0x{e.bits:04X} (t = {i * DT:.1f} s)"
        print(f"[재파지] {why} - 전류를 내리고 붙잡고 있다")
    except (KeyboardInterrupt, RuntimeError):
        io.hold()
        print("[재파지] 멈춤 - 지금 목표로 붙잡고 있다 (토크 유지)")
        raise
    finally:
        f.close()
    print(f"[재파지] 끝 (목표 변화 제한 {max_step_deg:g}° 에 걸린 step {clipped})")
    return why, q


def thumb_back(io, goal, rdy, ms_=500):
    """엄지만 rdy_push_tip 으로 되돌린다 (4지는 마지막 목표 그대로, 전류 300 mA). CES 의 hand.pose("rdy_push_tip", ms=500, cur=300) 에서 4지만 뺀 것."""
    start, rdy = goal.copy(), np.asarray(rdy, dtype=np.float64)
    n = max(1, int(ms_ / 1000.0 / DT))
    for i in range(1, n + 1):
        goal[:4] = start[:4] + (rdy[:4] - start[:4]) * min_jerk(i / n)
        io.write(goal, np.full(20, FINGER_MA))
        time.sleep(DT)
    return goal


def press_test(io, goal, rdy_thumb, push_thumb, hold_s=2.0):
    """엄지만 rdy -> push 로 0.5 초 램프 (800 mA), hold_s 동안 누르고, 마지막 관절각·전류를 돌려준 뒤 rdy 로 되돌린다 (300 mA)."""
    rdy_thumb, push_thumb = np.asarray(rdy_thumb, dtype=np.float64), np.asarray(push_thumb, dtype=np.float64)
    ma = np.full(20, FINGER_MA)
    ma[:4] = THUMB_MA
    n_ramp, n = int(RAMP_S / DT), int((RAMP_S + hold_s) / DT)
    for i in range(1, n + 1):
        goal[:4] = rdy_thumb + (push_thumb - rdy_thumb) * min_jerk(i / n_ramp)
        io.write(goal, ma)
        time.sleep(DT)
    r = io.read()
    q, cur = np.asarray(r["q_deg"], dtype=np.float64), np.asarray(r["cur_ma"], dtype=np.float64)
    goal[:4] = push_thumb                                                   # thumb_back 이 여기서 rdy 로 되돌린다
    thumb_back(io, goal, np.concatenate([rdy_thumb, goal[4:]]))
    return q, cur


def teach_thumb(io, rdy, push, out_dir, runner=None, max_step_deg=MAX_STEP_DEG, start=None):
    """rdy_push_tip 에 피펫을 쥐고 멈춘 상태에서 엄지 push_tip 자세를 창에서 고친다.
    4지: runner 가 있으면 루프와 같이 정책을 2 초 (대기 구간) 돌린 뒤 그 목표에 고정 (= 엄지가 누르기 시작할 때의 정책 파지), 없으면 규칙 rdy_push_tip.
    창 (thumb_teach_gui.py) 에서 관절별 0.5° 단위로 고친다. 고치는 동안 엄지는 고친 자세로 300 mA 로 따라간다 (눌러도 약하게).
    start: 손이 있는 시작 자세 (엄지 up). 창에서 '출발 자세' 를 바꿀 수 있다 (= 분주 뒤 엄지를 들어 둘 자세).
    '눌러 보기' 로 출발 자세 -> 고친 자세를 800 mA 로 실제처럼 눌러 본다. 저장: out_dir/thumb_push_<시각>.json (real2sim 자료 - 쥔 상태 관절각·촉각, 눌러 본 결과 전부). 돌려주는 값: (마지막 목표, 저장한 파일 또는 None)."""
    import json
    rdy = np.asarray(rdy, dtype=np.float64)
    start = rdy.copy() if start is None else np.asarray(start, dtype=np.float64)
    up = start[:4].copy()                                                   # 출발 자세 (창에서 바꾼다)
    goal = start.copy()
    if runner is not None:                                                  # 정책 2 초 (엄지는 출발 자세) -> 4지 목표 고정
        print("\n[teach] 정책 4지 2 초 (루프 대기 구간과 같음) ...", flush=True)
        runner.start_from(hand_target=runner.deg_to_rad(rdy))
        runner._vth = None
        for _ in range(N_WAIT):
            tick = time.monotonic()
            r = io.read()
            tgt, ma_p = policy_step(runner, r, bool(np.abs(up - rdy[:4]).max() > 0.5))
            d = runner.rad_to_deg(tgt)[4:20] - goal[4:20]
            goal[4:20] += np.clip(d, -max_step_deg, max_step_deg)
            io.write(goal, np.concatenate([np.full(4, FINGER_MA), ma_p[4:20]]))
            time.sleep(max(0.0, DT - (time.monotonic() - tick)))
        print("[teach] 4지는 정책 목표에 고정 (변화 " + " ".join(f"{v:+.0f}" for v in goal[4:20] - rdy[4:20]) + "°)")
    r0 = io.read()                                                          # 쥔 상태 (엄지 움직이기 전)
    grip = {"q_deg": [round(float(v), 2) for v in r0["q_deg"]], "cur_ma": [round(float(v), 1) for v in r0["cur_ma"]],
            "hpa_raw": dict(zip(PRESSURE_NAMES, [round(float(v), 1) for v in r0.get("pressure_raw_hpa", r0["pressure_hpa"])]))}
    edit = up.copy()                                                        # 엄지 출발 자세에서 시작 (CES push 는 창의 버튼으로)
    trials = []

    def save(memo):
        path = os.path.join(out_dir, time.strftime("thumb_push_%Y%m%d_%H%M%S.json"))
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"what": "실기에서 고친 엄지 push_tip 자세 (run_push_tip.py --teach-thumb), 피펫 쥔 채. "
                               + ("4지 = 정책 2 초 뒤 목표 고정" if runner is not None else "4지 = CES rdy_push_tip 규칙"),
                       "fingers": "policy" if runner is not None else "rule",
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), "memo": memo,
                       "ces_rdy_push_tip_deg": [float(v) for v in rdy], "ces_push_tip_deg": [float(v) for v in push],
                       "up_thumb_deg": [round(float(v), 2) for v in up], "push_thumb_deg": [round(float(v), 2) for v in edit], "finger_goal_deg": [round(float(v), 2) for v in goal[4:20]],
                       "grip_at_rdy_push_tip": grip, "trials": trials}, f, ensure_ascii=False, indent=1)
        print(f"[teach] 저장 {path}")
        return path

    from thumb_teach_gui import ThumbTeachGUI
    print("\n[teach] 엄지 push_tip 고치기 창을 엽니다 (창을 닫거나 '끝' 을 누르면 내려놓기로 넘어감)", flush=True)
    gui = ThumbTeachGUI(io, goal, rdy, edit, push, lambda g, e: press_test(io, g, up, e), save,
                        lambda g: thumb_back(io, g, np.concatenate([up, g[4:]])), trials,
                        "정책 (2 초 뒤 고정)" if runner is not None else "규칙 rdy_push_tip", np.full(20, FINGER_MA), up)
    saved = gui.run()
    return thumb_back(io, goal, np.concatenate([up, goal[4:]])), saved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="하드웨어 없이 (흉내 손·팔)")
    ap.add_argument("--empty", action="store_true", help="빈손: 팔은 움직이지 않고 손만 rdy_push_tip -> 6 초 루프")
    ap.add_argument("--index-rule", action="store_true", help="12-22: 정책 묶음에서 검지 4 관절은 정책 행동을 무시하고 시작 자세 (rdy_push_tip) 그대로 (실기 검지 밀기 대책, sim INDEX_RULE=1 과 같음)")
    ap.add_argument("--hold-minutes", type=float, default=0.0, help="12-28: --empty 와 같이. 빈손을 ready 자세로 토크만 켠 채 이 시간 [분] 가만히 두고 모터 온도를 남긴다 (sensor/cycle_001.csv). 끝나면 토크를 끈다")
    ap.add_argument("--rule", action="store_true", help="4지를 정책 대신 규칙 rdy_push_tip 그대로 (비교 기준)")
    ap.add_argument("--full", action="store_true", default=True, help="(기본) CES 전체 순서: 손목 돌리기·팁 끼우기·흡입·분주를 거쳐 팁 버리기 (시연과 같은 시작 상태)")
    ap.add_argument("--short", dest="full", action="store_false", help="팁 끼우기·흡입·분주를 건너뛰는 축약 순서 (예전 기본, 디버그용)")
    ap.add_argument("--tip-start", type=int, default=0, help="--full: 첫 회의 팁 랙 칸 번호 (CES tip_offset, 0 = 1줄 1번째). 회마다 다음 칸")
    ap.add_argument("--tip-check", action="store_true", help="--full: 팁 끼움을 압력센서로 판정하고 실패면 다시 끼운다 (CES 와 같음). 기본은 한 번 끼우고 넘어감")
    ap.add_argument("--teach-thumb", action="store_true", help="6 초 루프 대신 엄지 push_tip 자세를 키로 고치고 눌러 본다 (4지 = 정책 2 초 뒤 고정, --rule 이면 규칙). deploy/real2sim/ 에 저장")
    ap.add_argument("--thumb-pose", default=None, help="--teach-thumb 으로 저장한 json. 엄지 push_tip 을 이 자세로, up_thumb_deg 가 rdy 와 다르면 분주 뒤 엄지를 그 자세로 들고 간다")
    ap.add_argument("--runs", type=int, default=1, help="집기부터 몇 회")
    ap.add_argument("--yes", action="store_true", help="확인을 묻지 않는다 (메모·요약은 묻는다)")
    ap.add_argument("--ces-dir", default=os.path.expanduser("~/project/pipet/CES_2027"))
    ap.add_argument("--bundle", default=os.path.join(HERE, "bundles", "P4G_a_S"))
    ap.add_argument("--regrasp-bundle", default=None, help="12-23: 재파지 정책 묶음. 주면 CES st_regrasp (약 14 초) 대신 고리 떼기 규칙 2.4 초 + 정책 5 초")
    ap.add_argument("--regrasp-replay", default=None, help="12-28: 녹화한 손 목표 npz (tgt_rad [모션, step, 20]). 재파지 정책 대신 그대로 재생한다. 회마다 다음 모션. --regrasp-bundle 과 같이 쓴다")
    ap.add_argument("--log", default=os.path.join(HERE, "logs"))
    ap.add_argument("--current-sign", type=float, default=1.0, help="실기 전류 + 가 관절각 + 방향이면 1 (run_policy_core.py 기본)")
    ap.add_argument("--max-step-deg", type=float, default=MAX_STEP_DEG)
    ap.add_argument("--regrasp-only", action="store_true", help="12-23: 처음 (home) 부터 재파지 정책 끝까지만. 끝나면 손으로 피펫을 잡고 엔터 -> 손을 편다 (거치대에서 피펫을 빼 두면 빈손 시험)")
    ap.add_argument("--eject-ces", action="store_true", help="12-23: 팁 버리기를 6 초 루프 대신 CES 규칙 (st_remove_tip) 그대로")
    ap.add_argument("--minutes", type=float, default=0.0, help="12-23: 이 시간 [분] 동안 계속 돈다 (메모·확인 없음, 매 회 거치대만 묻는다: 엔터 = 잘 놓음). 시간이 지나면 그 회를 마치고 끝. 멈추기 = Ctrl+C")
    ap.add_argument("--rg-max-step-deg", type=float, default=20.0, help="재파지 정책 손 목표의 한 step 변화 제한 (sim 최대 17.3°, 넘으면 이상한 값)")
    ap.add_argument("--release-after", type=float, default=0.0, help="12-28: 엄지 J2 가 58° 를 넘고 이 시간 [초] 뒤에 바로 뗀다 (예 1.0, 0.5). 0 = 예전처럼 6 초 다 채움")
    ap.add_argument("--wait", type=float, default=2.0, help="12-28: 누르기 전 대기 [초] (기본 2.0 = 학습 때와 같음). 줄이면 정책 시각을 건너뛴다. sim 확인 전에는 쓰지 말 것")
    ap.add_argument("--tip-inserts", type=int, default=1, help="12-28 어긋난 자리 시험: 팁 끼우기를 같은 칸에서 이만큼 일부러 되풀이 (2 = 두 번). --tip-check 와 같이 못 쓴다")
    a = ap.parse_args()
    if a.tip_inserts != 1:
        ap.error("--tip-inserts 2 이상은 막았다 (12-28 실기: 이미 꽂힌 팁을 다시 눌러 피펫이 손에서 튀었다)")
    if not 0.1 <= a.wait <= 2.0:
        ap.error("--wait 는 0.1 ~ 2.0 초")
    if a.release_after < 0 or (a.release_after > 0 and (a.eject_ces or a.teach_thumb or a.regrasp_only)):
        ap.error("--release-after 는 0 이상이고 6 초 루프에서만 쓴다 (--eject-ces, --teach-thumb, --regrasp-only 와 같이 못 쓴다)")
    if a.empty:
        a.full = False                                                    # 빈손은 팔을 안 움직이므로 전체 순서가 없다

    if a.regrasp_only and not a.regrasp_bundle:
        ap.error("--regrasp-only 는 --regrasp-bundle 과 같이 쓴다")
    if a.regrasp_replay and not a.regrasp_bundle:
        ap.error("--regrasp-replay 는 --regrasp-bundle 과 같이 쓴다")
    if a.hold_minutes and (a.hold_minutes < 0 or not a.empty):
        ap.error("--hold-minutes 는 --empty 와 같이 쓴다 (팔은 안 움직인다)")
    if a.regrasp_only and a.empty:
        ap.error("--regrasp-only 의 빈손 시험은 --empty 대신 거치대에서 피펫을 빼 두고 돌린다")
    if a.minutes > 0:
        a.yes, a.runs = True, 10 ** 6
    auto = a.minutes > 0 or a.dry_run                                     # 묻지 않는다 (메모도)

    def ask_placed(n):                                                    # 거치대 결과. 연속 (--minutes) 에서도 이것만 묻는다: 엔터 = 잘 놓음 (12-23)
        if a.dry_run:
            return ""
        if a.minutes > 0:
            return input(f"[{n} 회] 피펫을 거치대에 잘 놨나요? (엔터 = o, 아니면 x 이유): ").strip() or "o"
        return input("피펫을 거치대에 잘 놨나요? (o / x 이유, 엔터로 건너뜀): ").strip()

    sys.path.insert(0, a.ces_dir)
    import motion_sequence_vision as ms                                   # noqa: E402
    ms.CAM_STREAM = False                                                 # 카메라·SAM·대시보드는 안 쓴다
    ms.TIP_CHECK_MODE = "sensor"
    rdy, push = ms.HAND_POSES["rdy_push_tip"], ms.HAND_POSES["push_tip"]
    start = list(rdy)                                                     # 팁 버리기 자리에서 손의 실제 시작 자세 (엄지 up 이면 엄지만 다르다)
    if a.thumb_pose:
        import json
        with open(a.thumb_pose) as f:
            tp = json.load(f)
        push = list(tp["push_thumb_deg"]) + list(push[4:])
        print(f"[thumb] push_tip 엄지 = {tp['push_thumb_deg']} ({a.thumb_pose}, CES {ms.HAND_POSES['push_tip'][:4]})")
        if np.abs(np.asarray(tp.get("up_thumb_deg", rdy[:4])) - np.asarray(rdy[:4])).max() > 0.5:
            start = list(tp["up_thumb_deg"]) + list(rdy[4:])
            print(f"[thumb] 분주 뒤 엄지를 {tp['up_thumb_deg']} 로 들고 그대로 팁 버리기 자리까지 (정책 관측의 엄지는 sim 값)")
    thumb_up = start[:4] != list(rdy[:4])
    bname = "rule" if a.rule else os.path.basename(os.path.normpath(a.bundle))   # 12-22: runs.csv · place.csv 에 묶음 이름 (전에는 안 남아 동작 패턴으로 추정했다)
    mode = ("idxrule_" if (a.index_rule and not a.rule) else "") + ("teach_" if a.teach_thumb else "") + ("rule" if a.rule else "policy") + ("_full" if a.full else "") + ("_thumbfix" if a.thumb_pose else "") + (f"_rel{a.release_after:g}" if a.release_after > 0 else "") + (f"_wait{a.wait:g}" if a.wait < 2.0 else "") + (f"_ins{a.tip_inserts}" if a.tip_inserts > 1 else "")

    use_press = not (a.regrasp_only or a.eject_ces)                       # 6 초 루프를 쓰는가
    if not use_press:
        a.rule = True
        bname, mode = "-" if a.regrasp_only else "ces_rule", "regrasp_only" if a.regrasp_only else "ces_full"
    runner = None if a.rule else PolicyRunner(a.bundle)
    if runner is not None and a.index_rule:
        runner.index_rule = True
        print("[index-rule] 검지 4 관절 = 규칙 (rdy_push_tip) 고정, 정책 검지 행동 무시")
    if runner is not None:
        diff = np.abs(runner.rad_to_deg(runner.b["snap_hand_target"]) - np.asarray(rdy)).max()
        if diff > 0.5:
            sys.exit(f"CES rdy_push_tip 이 학습 시작 자세와 {diff:.1f}° 다르다 - 묶음을 다시 만들어야 한다")
        print(f"[policy] 묶음 {a.bundle} ({runner.b['task']}), 시작 자세 = CES rdy_push_tip (차이 {diff:.2f}°)")

    rg = replay = None
    if a.regrasp_bundle:
        rg = PolicyRunner(a.regrasp_bundle)
        if "k_pol" not in rg.b:
            sys.exit(f"{a.regrasp_bundle} 는 재파지 묶음이 아니다 (k_pol 없음)")
        mode += "_rg"
        if a.regrasp_replay:
            replay = np.load(a.regrasp_replay)["tgt_rad"].astype(np.float64)
            if replay.ndim != 3 or replay.shape[1:] != (rg.b["k_pol"] - rg.b["k_snap"], 20) or not np.isfinite(replay).all():
                sys.exit(f"{a.regrasp_replay}: 모양이 (모션, {rg.b['k_pol'] - rg.b['k_snap']}, 20) 이 아니다 {replay.shape}")
            mode += "_replay"
            print(f"[재파지] 녹화 모션 {len(replay)} 개를 차례로 재생 ({a.regrasp_replay})")
        print(f"[재파지] 묶음 {a.regrasp_bundle} ({rg.b['task']}), 정책 {(rg.b['k_pol'] - rg.b['k_snap']) * DT:.1f} 초")

    out = os.path.join(a.log, time.strftime("push_tip_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.txt"), "w") as f:                 # 12-22: 실행 명령 그대로 (묶음·옵션 확인용)
        f.write(" ".join(sys.argv) + "\n")
    print(f"[log] {out}/  (모드 {mode}{', 빈손' if a.empty else ''}{', dry-run' if a.dry_run else ''})")
    ask = (lambda q: True) if (a.yes or a.dry_run) else ms.confirm
    def ask_next(q):                                                      # 12-28: 다음 회 묻기만 엔터 = 예 (ms.confirm 과 같은 멈춤 처리)
        if a.yes or a.dry_run:
            return True
        ms.stop_point()
        ms._STOP["in_confirm"] = True
        try:
            return input(f"[확인] {q} (엔터 = 예, n = 여기서 끝): ").strip().lower() not in ("n", "no", "ㅜ")
        except KeyboardInterrupt:
            if ms._STOP["req"]:
                raise ms.SequenceExit()
            raise
        finally:
            ms._STOP["in_confirm"] = False

    hand = ms.V6Hand(ms.make_link(a.dry_run), base_cur=ms.HAND_CUR)
    logger = None
    if a.dry_run or a.empty:                                              # 팔 없이: 손만 연결
        hand.connect()
        if not a.dry_run:
            hand.check_status()
        arm = ms._DryArm()
    else:
        print(f"[net] 팔 {ms.ARM_IP}, 손 {ms.HAND_HOST}")
        arm = ms.check_devices(hand)
    if not a.dry_run:
        logger = ms.SensorLogger(hand, os.path.join(out, "sensor"), arm_ip=None if a.empty else ms.ARM_IP)
        logger.start()
    tagger = Tagger(ms, os.path.join(out, "tags.csv"))
    runs_f = open(os.path.join(out, "runs.csv"), "w", newline="")
    runs_w = csv.writer(runs_f)
    runs_w.writerow(["run", "mode", "bundle", "empty", "grip_memo", "thumb_j2_deg", "button_ok", "stop_reason", "n_tags", "tags", "summary"])
    place_f = open(os.path.join(out, "place.csv"), "w", newline="")   # 내려놓기 (st_place) 결과, 회마다
    place_w = csv.writer(place_f)
    place_w.writerow(["run", "mode", "bundle", "placed"])
    rg_f = open(os.path.join(out, "regrasp.csv"), "w", newline="") if rg is not None else None   # 재파지 결과, 회마다
    if rg_f:
        csv.writer(rg_f).writerow(["run", "bundle", "stop_reason", "tags", "memo", "went_on"])
    try:
        arm.enable(speed=ms.ARM_SPEED)
        t_begin = time.monotonic()
        for n in range(1, a.runs + 1):
            if a.minutes > 0 and n > 1 and time.monotonic() - t_begin >= a.minutes * 60.0:
                print(f"[시간] {a.minutes:g} 분이 지나 끝낸다 ({n - 1} 회)")
                break
            ms.mark_cycle(n)
            print(f"\n===== {n}/{a.runs} 회 ({mode}{', 빈손' if a.empty else ''}) =====")
            # 1. 시작 자세 + 압력 영점
            ms.st_start(arm, hand)
            idle = None
            if a.dry_run:
                io = FakeHand(np.asarray(rdy, dtype=np.float64), dt=DT, n_tact=18)
            else:
                io = MsFullHand(hand, tactile_channels=list(range(18)), current_sign=a.current_sign, dt=DT, base_ma=FINGER_MA)
                idle = io.tare(runner.b["idle_hpa_18"] if runner is not None else [1009.0] * 15 + [1025.0] * 3)
                print("[tare] 닿지 않을 때 [hPa]: " + " ".join(f"{p} {v:.0f}" for p, v in zip(PRESSURE_NAMES, idle)))
            if a.hold_minutes > 0:                                        # 12-28: 토크만 켜고 온도 재기
                hand.pose("ready", ms=1500)
                t_h, left = time.monotonic() + a.hold_minutes * 60.0, None
                print(f"[온도] 토크만 켜고 {a.hold_minutes:g} 분. 손을 건드리지 마세요 (Ctrl+C = 그만)", flush=True)
                while time.monotonic() < t_h:
                    m = int((t_h - time.monotonic()) // 300) * 5
                    if m != left:
                        left = m
                        print(f"[온도] {time.strftime('%H:%M:%S')} 남은 시간 {(t_h - time.monotonic()) / 60.0:.0f} 분", flush=True)
                    time.sleep(min(1.0, max(0.0, t_h - time.monotonic())))
                hand.torque_off()
                print("[온도] 끝, 손 토크를 껐다")
                break
            # 2-3. 규칙: 집기 -> 팁 버리기 자리
            if not a.empty:
                ms.st_pick_approach(arm)
                ms.st_grasp(arm, hand)
                if rg is None:
                    ms.st_regrasp(hand)
                else:                                                     # 12-23: 재파지 정책
                    if not ask("재파지 정책 시작할까요? (피펫 아래를 받칠 준비)"):
                        break
                    tagger.start(n, mode)
                    try:
                        why, _ = regrasp_window(io, rg, tagger, os.path.join(out, f"regrasp_{n:02d}.csv"), ms.HAND_POSES["grasp2"], a.rg_max_step_deg,
                                                None if replay is None else replay[(n - 1) % len(replay)])
                    finally:
                        rtags = tagger.stop()
                    memo = "" if auto else input("재파지 결과 메모 (예: 그대로 / 놓침 / 기울어짐, 엔터로 건너뜀): ").strip()
                    if a.regrasp_only:                                    # 정책까지만: 사람이 피펫을 잡은 뒤 손을 편다
                        csv.writer(rg_f).writerow([n, os.path.basename(os.path.normpath(a.regrasp_bundle)), why or "", "; ".join(f"{t[0]:.1f}s {t[3]}" for t in rtags), memo, 0])
                        rg_f.flush()
                        if not auto:
                            input("[재파지만] 피펫을 손으로 잡은 뒤 엔터 -> 로봇 손을 폅니다: ")
                        hand.pose("ready", ms=1500)
                        if why is not None or (n < a.runs and not ask_next("피펫을 거치대에 돌려놓았으면 다음 회를 할까요?")):
                            break
                        continue
                    go = why is None and ask("이어서 팁 끼우기로 갈까요? (놓쳤거나 이상하면 n)")
                    csv.writer(rg_f).writerow([n, os.path.basename(os.path.normpath(a.regrasp_bundle)), why or "", "; ".join(f"{t[0]:.1f}s {t[3]}" for t in rtags), memo, int(go)])
                    rg_f.flush()
                    if not go:
                        print("[재파지] 여기서 멈춘다 - 손은 붙잡고 있다. 피펫을 받친 뒤 손을 풀 것")
                        break
                if a.full:                                                # CES sequence() 와 같은 순서 (팁 확인은 압력센서, 애매하면 사람)
                    slot = a.tip_start + n - 1
                    dx, dy = ms.tip_offset(slot)
                    tip = ms.tip_poses(dx, dy)
                    print(f"[tip] 팁 자리 {slot // ms.TIP_ROW_LEN + 1}줄 {slot % ms.TIP_ROW_LEN + 1}번째 (x {dx:+.0f} mm, y {dy:+.0f} mm)")
                    ms.st_tip_turn(arm, hand)
                    ms.st_tip_ready(arm, hand, tip, vel=100)
                    attempt, fails = 1, 0
                    while True:
                        chk = ms.st_tip_insert(arm, hand, tip, attempt)
                        if attempt < a.tip_inserts:                       # 12-28: 일부러 한 번 더 끼워 피펫이 밀리게 한다
                            ms.tip_check_log(chk, attempt, bool(chk and chk.get("ok")), "repeat")
                            ms.st_tip_ready(arm, hand, tip, vel=None)
                            attempt += 1
                            continue
                        if not a.tip_check:                               # 한 번 끼우고 그대로 넘어간다 (센서 판단은 기록만)
                            ok = bool(chk and chk.get("ok"))
                            ms.tip_check_log(chk, attempt, ok, "skip")
                            print(f"[tip] 판정 안 하고 넘어감 (압력센서 기록상 {'끼움' if ok else '안 끼움/모름'})")
                            break
                        ok, by = ms.tip_decide(chk, fails)
                        ms.tip_check_log(chk, attempt, ok, by)
                        if ok:
                            break
                        fails += by != "human"
                        ms.st_tip_ready(arm, hand, tip, vel=None)
                        attempt += 1
                    ms.st_suction_approach(arm)
                    ms.st_suction_press(arm, hand)
                    ms.st_dispense_approach(arm)
                    ms.st_dispense_press(arm, hand)                       # 끝에 손 rdy_push_button3
                    if thumb_up:                                          # 분주 끝 -> 엄지 들기 (4지는 rdy_push_button3 그대로)
                        hand.pose(list(start[:4]) + list(ms.HAND_POSES["rdy_push_button3"][4:]), ms=800)
                    ms.st_remove_tip_approach(arm)
                else:
                    hand.pose("rdy_push_button3", ms=500)
                    if thumb_up:
                        hand.pose(list(start[:4]) + list(ms.HAND_POSES["rdy_push_button3"][4:]), ms=800)
                    if n == 1 and not ask("lifting -> move_remove_tip 직선 이동 (CES st_return_lift 의 반대 방향) 할까요?"):
                        break
                    arm.movel("move_remove_tip", vel=100)
            if a.eject_ces:                                               # 팁 버리기 = CES 규칙 그대로 -> 내려놓기
                rr = ms.st_remove_tip(arm, hand)
                runs_w.writerow([n, mode, bname, 0, "", "", "", "", 0, "", f"pushes {rr['pushes']} by {rr['by']}"])
                runs_f.flush()
                ms.st_return_lift(arm)
                ms.st_place(arm, hand)
                placed = ask_placed(n)
                place_w.writerow([n, mode, bname, placed])
                place_f.flush()
                if n < a.runs and not ask_next("다음 회를 할까요?"):
                    break
                continue
            hand.pose(start if thumb_up else "rdy_push_tip", ms=1000)
            if not a.empty:
                arm.movel("remove_tip_down", vel=100)
            hand.wait_arrive(timeout=10.0)
            # 4. 쥔 상태 메모 (사진 대신) + 시작 확인
            grip = "" if auto else input("\n쥔 상태 메모 (예: 손바닥에 붙음 / 손끝에 걸림 / 기울어짐, 엔터로 건너뜀): ").strip()
            if a.teach_thumb:                                             # 루프 대신 엄지 고치기 -> 내려놓기
                goal, saved = teach_thumb(io, rdy, push, out if a.dry_run else os.path.join(HERE, "real2sim"), runner, a.max_step_deg, start)
                runs_w.writerow([n, mode, bname, int(a.empty), grip, "", "", "", 0, "", f"saved {saved}" if saved else "저장 안 함"])
                runs_f.flush()
            else:
                if not ask(f"6 초 루프 시작할까요? ({'정책 20 관절 (엄지 포함)' if runner is not None and runner.b.get('policy_fingers') == 'all' else ('정책' if runner is not None else '규칙') + ' 4지 + 규칙 엄지'})"):
                    break
                # 5. 6 초 루프
                tagger.start(n, mode)
                try:
                    goal, q, why = push_window(io, runner, rdy, push, tagger, os.path.join(out, f"loop_{n:02d}.csv"), a.max_step_deg, start, a.release_after, ms.EJECT_J2_OK_DEG, idle, a.wait)
                finally:
                    tags = tagger.stop()
                # 6. 버튼 판정 -> 엄지 복귀 -> 요약
                j2 = float(q[2])
                ok = ms.EJECT_J2_OK_DEG <= j2 <= J2_MAX_DEG              # 12-28: 버튼을 못 만나면 엄지가 75-77° 까지 헛돈다 -> 위쪽 한계도 본다
                print(f"[button] 엄지 J2 {j2:.1f}° -> {'끝까지 눌림' if ok else ('버튼을 못 만난 듯 (너무 굽음)' if j2 > J2_MAX_DEG else '덜 눌림')} (정상 {ms.EJECT_J2_OK_DEG:g}-{J2_MAX_DEG:g}°)")
                goal = thumb_back(io, goal, start)
                summary = "" if auto else input("팁이 빠졌나요? + 한 줄 요약 (예: o 그대로 / x 걸림, 엔터로 건너뜀): ").strip()
                runs_w.writerow([n, mode, bname, int(a.empty), grip, f"{j2:.1f}", int(ok), why or "", len(tags), "; ".join(f"{t[0]:.1f}s {t[3]}" for t in tags), summary])
                runs_f.flush()
            # 7. 규칙: 올라가 내려놓기
            if a.empty:
                hand.pose("ready", ms=1000)
            else:
                arm.movel("move_remove_tip", vel=100)
                if not a.teach_thumb and not ok and not a.dry_run:        # 12-28: 덜 눌렸으면 팁이 남아 있을 수 있다 -> 거치대로 가기 전에 멈춘다
                    input("[팁] 버튼이 제대로 안 눌렸다. 팁이 남아 있으면 손으로 빼고 엔터 -> 거치대로 갑니다: ")
                ms.st_return_lift(arm)
                ms.st_place(arm, hand)
                placed = ask_placed(n)
                place_w.writerow([n, mode, bname, placed])
                place_f.flush()
            if n < a.runs and not ask_next("다음 회를 할까요?"):
                break
    except KeyboardInterrupt:
        print("\n중단 (Ctrl+C) - 손은 지금 목표를 붙잡고 있다")
        if not a.dry_run:                                                 # 12-23: 어디서 왜 무너졌나 남긴다
            with open(os.path.join(out, "stop_note.txt"), "w") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {n} 회째: " + input("왜 멈췄나요? (엔터로 건너뜀): ").strip() + "\n")
    finally:
        runs_f.close()
        place_f.close()
        if rg_f:
            rg_f.close()
        tagger.f.close()
        if logger:
            logger.stop()
        hand.close()
        arm.close()
        print(f"[log] {out}/")


if __name__ == "__main__":
    main()
