"""정책 2 개를 CES 의 st_regrasp / st_remove_tip 과 같은 모양으로 감싼 것.

    skills = PipetSkills(m)             # m = motion_sequence_vision 모듈. 처음에 한 번만 (가중치 읽기)
    skills.install()                    # m.st_regrasp, m.st_remove_tip 을 정책으로 바꿔 끼운다. 되돌리기 = skills.uninstall()

또는 바꿔 끼우지 않고 직접:
    r = skills.regrasp(hand)            # st_regrasp 자리:   lifting, 손 grasp2 -> 손 grasp4 (약 7.4 초)
    r = skills.eject_tip(arm, hand)     # st_remove_tip 자리: move_remove_tip -> move_remove_tip

순서·숫자는 deploy/run_push_tip.py (12-23 실기 18/18) 와 같다.
"""
from __future__ import annotations

import contextlib
import csv
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .hand_io import BASE_MA, OVERLOAD_BIT, HandFault, HandIO
from .policy_runner import PolicyRunner

HERE = os.path.dirname(os.path.abspath(__file__))
REGRASP_BUNDLE = os.path.join(HERE, "bundles", "regrasp_RGSd")
EJECT_BUNDLE = os.path.join(HERE, "bundles", "eject_S600s2")
DT = 0.05                               # 20 Hz. 학습 때와 같다. 바꾸지 말 것
RULE_S = 2.4                            # 재파지 앞의 규칙 (고리 떼기 index_out, index_out2). 정책이 볼 이력도 이때 채운다
N_WAIT, N_PRESS = 40, 80                # 팁 버리기: 대기 2 초 + 누르기 4 초
J2_OK_DEG, J2_MAX_DEG = 58.0, 70.0      # 엄지 J2. 아래 = 덜 눌림, 위 = 버튼을 못 만나고 헛돈 것 (실기 75-77°)
REGRASP_STEP_DEG, EJECT_STEP_DEG = 20.0, 15.0    # 손 목표가 한 step 에 바뀔 수 있는 최대
MAX_PUSH = 3


class SkillError(RuntimeError):
    """시작 조건이 안 맞거나 (손은 안 움직임) 도중에 멈춤 (손은 마지막 목표로 쥔 채, 300 mA)."""


@dataclass
class SkillResult:
    ok: bool                            # regrasp: 끝까지 돌았다 (피펫이 잘 쥐어졌는지는 모른다!) / eject_tip: 버튼이 끝까지 눌렸다
    reason: str
    data: dict = field(default_factory=dict)


@contextlib.contextmanager
def _one_thread():
    """정책이 도는 동안만 torch 1 스레드 (다른 프로그램과 겹치면 한 step 이 200 ms 까지 늘어났다). 끝나면 되돌린다."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def _min_jerk(s):
    s = min(1.0, max(0.0, s))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class _Log:
    """20 Hz 기록. 열은 deploy/logs 의 regrasp_NN.csv / loop_NN.csv 와 같다 (같은 분석 스크립트를 쓰려고)."""

    def __init__(self, path):
        self.f = open(path, "w", newline="") if path else None
        self.t0 = time.monotonic()
        if self.f:
            hpa = ["hpa_%s_P%d" % (n, k) for n in ("Thumb", "Index", "Middle", "Ring", "Pinky", "Palm") for k in (1, 2, 3)]
            self.w = csv.writer(self.f)
            self.w.writerow(["t", "wall", "phase"] + [f"q_deg_{i}" for i in range(20)] + [f"cur_ma_{i}" for i in range(20)] + hpa
                            + [f"goal_deg_{i}" for i in range(20)] + [f"goal_ma_{i}" for i in range(20)] + [f"action_{i}" for i in range(20)])

    def row(self, phase, r, goal, ma, act):
        if self.f:
            self.w.writerow([f"{time.monotonic() - self.t0:.3f}", f"{time.time():.3f}", phase] + [round(float(v), 2) for v in r["q_deg"]]
                            + [round(float(v), 1) for v in r["cur_ma"]] + [round(float(v), 1) for v in r["hpa"]] + [round(float(v), 2) for v in goal]
                            + [round(float(v), 1) for v in ma] + [round(float(v), 4) for v in act])

    def close(self):
        if self.f:
            self.f.close()


class PipetSkills:
    def __init__(self, m, log_dir=None, release_after: float = 0.0):
        """m             : CES motion_sequence_vision 모듈
        log_dir       : 주면 회마다 20 Hz csv 를 남긴다 (실기에서는 켜는 것을 추천)
        release_after : 0 = 누르기 4 초를 다 채운다 (실기 18/18, 기본). > 0 = 엄지 J2 가 58° 를 넘고 이 시간 [초] 뒤에 뗀다 (0.7-1.9 초, 실기 6/9, 확인 중)"""
        self.m, self.log_dir, self.release_after = m, log_dir, float(release_after)
        self.last: SkillResult | None = None
        self.n_regrasp = self.n_eject = 0
        self._rule = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with _one_thread():
            self.rg, self.ej = PolicyRunner(REGRASP_BUNDLE), PolicyRunner(EJECT_BUNDLE)
        if not self.ej.index_rule:
            raise SkillError("팁 버리기 묶음에 index_rule 이 꺼져 있다 - 켜지 않으면 검지가 피펫을 밀어 거치대에 못 넣는다 (실기 0/3)")
        self.k0 = int(self.rg.b["k_snap"]) - int(round(RULE_S / DT))
        self._check_poses()

    # ---- 시작 조건 ----
    def _check_poses(self):
        """CES 자세표가 학습 때와 같은지. 다르면 정책이 못 본 자세에서 시작하게 된다."""
        P = self.m.HAND_POSES
        for name, want, tol in (("grasp2", self.rg.rad_to_deg(self.rg.ref[self.k0]), 1.0),
                                ("rdy_push_tip", self.ej.rad_to_deg(self.ej.b["snap_hand_target"]), 0.5)):
            d = float(np.abs(want - np.asarray(P[name], dtype=np.float64)).max())
            if d > tol:
                raise SkillError(f"CES 손 자세 {name} 이 학습 때와 {d:.1f}° 다르다 (허용 {tol:g}°) - 정책을 쓰면 안 된다")

    def _take_over(self, hand):
        """hand.pose() 와 같은 준비: EXIT 확인, 진행 중이던 누르기 안전장치는 이어받는다."""
        self.m.stop_point()
        with hand._lock:
            hand._sq = None
        return HandIO(hand, DT)

    def _loop(self, io, n, one_step):
        """20 Hz 로 n 번. one_step(i) 가 True 를 돌려주면 일찍 끝. 어떤 이유로든 멈추면 마지막 목표로 쥔 채 예외를 올린다."""
        slow = 0
        try:
            with _one_thread():
                for i in range(n):
                    t0 = time.monotonic()
                    if one_step(i):
                        return
                    spent = time.monotonic() - t0
                    slow = slow + 1 if spent > 2.0 * DT else 0
                    if slow >= 5:
                        raise SkillError(f"루프가 느리다 ({spent * 1e3:.0f} ms, 50 ms 여야 함) - 다른 프로그램이 CPU 를 쓰는지 볼 것")
                    time.sleep(max(0.0, DT - spent))
        except BaseException:
            with contextlib.suppress(Exception):
                io.hold()
            raise

    def _path(self, kind, n):
        return os.path.join(self.log_dir, f"{kind}_{n:02d}.csv") if self.log_dir else None

    @staticmethod
    def _done(hand, io, name, start):
        hand._goal = (name, io.pulses(), start)           # CES 쪽 wait_arrive / relax_fingers 가 지금 목표를 알게

    # ---- 재파지 ----
    def regrasp(self, hand) -> SkillResult:
        """CES st_regrasp 자리. 시작: 팔 lifting 에 멈춤, st_grasp 직후 (손 grasp2, 피펫 쥠). 끝: 손 목표 = grasp4 (규칙과 같음).
        규칙으로 고리 떼기 2.4 초 -> 정책 5 초. 팔을 움직이면 안 된다."""
        m, rn = self.m, self.rg
        g0 = rn.rad_to_deg(rn.ref[self.k0])
        now = None if hand._goal is None else np.asarray(hand._goal[1], dtype=np.float64) * 360.0 / 4096.0
        if now is None or np.abs(now - g0).max() > 1.0:
            raise SkillError(f"재파지는 손이 grasp2 일 때만 시작한다 (지금 목표: {'없음' if now is None else hand._goal[0]}) - 움직이지 않음")
        self.n_regrasp += 1
        io, start = self._take_over(hand), hand.read_pos()
        rn.start_from(hand_target=rn.ref[self.k0], k=self.k0, ref_delta=np.zeros(20), push_off=np.zeros(20))
        ks, n = int(rn.b["k_snap"]), int(rn.b["k_pol"]) - self.k0
        s = {"goal": g0.copy(), "clipped": 0}
        log = _Log(self._path("regrasp", self.n_regrasp))
        print(f"[policy] 재파지: 고리 떼기 {RULE_S:g} 초 -> 정책 {(n * DT) - RULE_S:g} 초", flush=True)
        m.mark_step("regrasp:index_out")

        def one(i):
            if self.k0 + i == ks:
                m.mark_step("regrasp:policy")
            r = io.read()
            tgt, ma = rn.step(rn.deg_to_rad(r["q_deg"]), rn.deg_to_rad(r["qd_deg_s"]), r["cur_ma"], np.zeros(18), "hpa")
            d = rn.rad_to_deg(tgt) - s["goal"]
            s["clipped"] += int(np.abs(d).max() > REGRASP_STEP_DEG)
            s["goal"] = s["goal"] + np.clip(d, -REGRASP_STEP_DEG, REGRASP_STEP_DEG)
            io.write(s["goal"], ma)
            log.row("고리 떼기" if self.k0 + i < ks else "재파지", r, s["goal"], ma, rn.prev_action)

        try:
            self._loop(io, n, one)
        finally:
            log.close()
        self._done(hand, io, "grasp4", start)
        self.last = SkillResult(True, "재파지 끝 (잘 쥐었는지는 판정하지 못함)", {"clipped": s["clipped"], "log": self._path("regrasp", self.n_regrasp)})
        return self.last

    # ---- 팁 버리기 ----
    def eject_tip(self, arm, hand, ask=None) -> dict:
        """CES st_remove_tip 자리. 시작·끝: 팔 move_remove_tip. 돌려주는 값도 같다: {"pushes", "by"} + 측정값.
        덜 눌렸거나 헛돌았으면 ask 로 사람에게 묻는다 (y = 손으로 뺐다, n = 다시 누르기, 최대 3 번)."""
        m = self.m
        ask = ask or m.confirm
        dry = isinstance(arm, m._DryArm)
        self.n_eject += 1
        hand.pose("rdy_push_tip", ms=1000)
        arm.movel("remove_tip_down", vel=100)
        hand.wait_arrive(timeout=10.0)
        push, by = 0, "auto"
        while True:
            push += 1
            r = self._press(hand, push)
            if dry and not r.ok:                          # 흉내 로봇에는 버튼이 없어 엄지가 끝까지 굽는다
                r.ok, r.reason = True, "dry-run (판정 안 함)"
            self.last = r
            with contextlib.suppress(Exception):          # CES tip_ejects.csv (기록 실패로 동작을 멈추지 않는다)
                m.eject_log(push, r.data["thumb_j2_deg"], r.ok, "auto")
            if r.ok:
                break
            if ask(f"팁 버리기 {push}번째: {r.reason}. 팁이 빠졌나요? (손으로 뺐으면 y, n: 다시 누르기)"):
                by = "human"
                break
            if push >= MAX_PUSH:
                raise SkillError(f"팁 버리기 {push}번 실패 ({r.reason}) - 팔은 remove_tip_down, 손은 쥔 채")
            hand.pose("rdy_push_tip", ms=1000)
            hand.wait_arrive(timeout=10.0)
        arm.movel("move_remove_tip", vel=100)
        return {"pushes": push, "by": by, **self.last.data}

    def _press(self, hand, push) -> SkillResult:
        """rdy_push_tip 에서 대기 2 초 + 누르기 4 초, 그다음 엄지만 되돌린다. 팔은 멈춰 있어야 한다."""
        m, rn = self.m, self.ej
        rdy = np.asarray(m.HAND_POSES["rdy_push_tip"], dtype=np.float64)
        io, start = self._take_over(hand), hand.read_pos()
        rn.start_from(hand_target=rn.deg_to_rad(rdy))
        if rn.n_policy - rn.k != N_WAIT or rn.n_act - rn.k != N_WAIT + N_PRESS:
            raise SkillError("팁 버리기 묶음 시각표가 2 초 + 4 초가 아니다")
        s = {"goal": rdy.copy(), "clipped": 0, "q": rdy.copy(), "i_ok": None, "i": 0}
        path = self._path("loop", self.n_eject)
        if path and push > 1:
            path = path.replace(".csv", f"_push{push}.csv")
        log = _Log(path)
        print(f"[policy] 팁 버리기 {push}번째: 대기 {N_WAIT * DT:g} 초 -> 엄지 누르기", flush=True)
        m.mark_step("push_tip:wait")

        def one(i):
            s["i"] = i
            if i == N_WAIT:
                m.mark_step("push_tip:push")
            r = io.read()
            s["q"] = r["q_deg"]
            if i > N_WAIT and s["i_ok"] is None and r["q_deg"][2] >= J2_OK_DEG:
                s["i_ok"] = i
            if self.release_after > 0 and s["i_ok"] is not None and (i - s["i_ok"]) * DT >= self.release_after - 1e-6:
                return True
            tgt, ma = rn.step(rn.deg_to_rad(r["q_deg"]), rn.deg_to_rad(r["qd_deg_s"]), r["cur_ma"], np.zeros(18), "hpa")
            d = rn.rad_to_deg(tgt) - s["goal"]
            s["clipped"] += int(np.abs(d).max() > EJECT_STEP_DEG)
            s["goal"] = s["goal"] + np.clip(d, -EJECT_STEP_DEG, EJECT_STEP_DEG)
            io.write(s["goal"], ma)
            log.row("대기" if i < N_WAIT else "누르기", r, s["goal"], ma, rn.prev_action)

        overload = False
        try:
            self._loop(io, N_WAIT + N_PRESS, one)
        except HandFault as e:
            if not (s["i"] >= N_WAIT and e.bits == OVERLOAD_BIT):
                raise
            overload = True                               # 누르는 중 과부하 비트는 누르기의 끝으로 본다 (전류는 이미 300 mA 로 내렸다)
        finally:
            log.close()
        goal = s["goal"].copy()                           # 엄지만 0.5 초에 rdy_push_tip 으로. 네 손가락은 정책의 마지막 목표 그대로 (피펫을 쥔 채)
        try:
            for j in range(1, 11):
                goal[:4] = s["goal"][:4] + (rdy[:4] - s["goal"][:4]) * _min_jerk(j / 10)
                io.write(goal, np.full(20, BASE_MA))
                time.sleep(DT)
        except BaseException:
            with contextlib.suppress(Exception):
                io.hold()
            raise
        self._done(hand, io, "policy_eject", start)
        j2 = float(s["q"][2])
        ok = J2_OK_DEG <= j2 <= J2_MAX_DEG
        reason = "끝까지 눌림" if ok else ("버튼을 못 만난 듯 (엄지가 너무 굽음)" if j2 > J2_MAX_DEG else "덜 눌림")
        print(f"[policy] 엄지 J2 {j2:.1f}° -> {reason} (정상 {J2_OK_DEG:g}-{J2_MAX_DEG:g}°)", flush=True)
        return SkillResult(ok, reason, {"thumb_j2_deg": round(j2, 1), "overload": overload, "clipped": s["clipped"], "log": path})

    # ---- CES 함수 바꿔 끼우기 ----
    def install(self, regrasp: bool = True, eject: bool = True):
        """m.st_regrasp / m.st_remove_tip 을 정책으로 바꾼다 (CES 파일은 안 고침). m 을 통해 부르는 곳은 모두 (오케스트레이터, m.sequence) 정책을 쓴다."""
        m = self.m
        self.uninstall()
        self._rule = (m.st_regrasp, m.st_remove_tip)
        if regrasp:
            m.st_regrasp = lambda hand: self.regrasp(hand)
        if eject:
            m.st_remove_tip = lambda arm, hand, ask=None: self.eject_tip(arm, hand, ask)
        print(f"[policy] 재파지 = {'정책' if regrasp else '규칙'}, 팁 버리기 = {'정책' if eject else '규칙'}")
        return self

    def uninstall(self):
        """규칙으로 되돌린다."""
        if self._rule is not None:
            self.m.st_regrasp, self.m.st_remove_tip = self._rule
            self._rule = None
