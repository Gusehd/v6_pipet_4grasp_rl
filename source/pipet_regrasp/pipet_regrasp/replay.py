"""demo_1 동작 순서 (upstream reference/demo_1.yaml 의 sequence) 를 PipetSim 에서 물리 포함으로 재생한다.

upstream pipet_rl/replay.py 이식. 동작 의미·시간 계산은 그대로.
- arm.movej: 관절 직선 보간.  arm.movel: TCP 위치 직선 + 방향 slerp.  arm.movec: 세 점 원호.
- hand.pose: 5 차 곡선 램프 (ms) + 200 ms 정착. cur / index_cur / thumb_cur (mA) 는 토크 상한으로 바꾼다.
- 속도는 upstream configs/sim.yaml arm.mm_s_per_pct / deg_s_per_pct (가정값).
바뀐 점: 쿼터니언 대신 scipy Rotation 을 그대로 넘긴다. dt 는 PipetSim.dt (1/240).
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from pipet_regrasp.demo import circle_through, flange_world_to_tcp, smooth, tcp_to_flange_world

FINGER_SLICE = {"thumb": slice(0, 4), "index": slice(4, 8), "middle": slice(8, 12), "ring": slice(12, 16), "pinky": slice(16, 20)}
SETTLE_S = 0.2


class DemoPlayer:
    def __init__(self, sim, demo, on_step=None):
        """on_step(player): 물리 step 마다 호출 (기록·영상용). player.label = 지금 실행 중인 동작."""
        self.sc, self.demo, self.on_step = sim, demo, on_step
        self.label, self.t = "", 0.0
        self.base_cur = float(demo.data["settings"]["HAND_CUR"])
        self.boost = {}
        self.tcp_p = self.tcp_r = None                 # 마지막 TCP 목표 (base frame)
        self.hand = None

    # ---------- 내부 ----------
    def _tick(self, n=1):
        for _ in range(n):
            self.sc.physics_step()
            self.t += self.sc.dt
            if self.on_step is not None:
                self.on_step(self)

    def _steps(self, seconds):
        return max(1, int(round(seconds / self.sc.dt)))

    def _tau(self):
        """관절별 goal_curr (mA) - demo_1 의 cur / index_cur / thumb_cur."""
        ma = np.full(20, self.base_cur)
        for finger, v in self.boost.items():
            ma[FINGER_SLICE[finger]] = v
        return ma

    def _set_tcp(self, p, r):
        self.sc.set_flange_target(*tcp_to_flange_world(p, r))
        self.tcp_p, self.tcp_r = p, r

    def _sync_tcp(self):
        """관절 이동 뒤: 현재 실측 flange 를 TCP 목표로 삼는다."""
        t = flange_world_to_tcp(*self.sc.flange_world())
        self.tcp_p, self.tcp_r = t[:3], R.from_euler("xyz", t[3:], degrees=True)

    # ---------- 동작 ----------
    def reset(self, arm="home", hand="ready"):
        self.hand = self.demo.hand_rad(hand)
        self.sc.reset_state(self.demo.arm_joint_rad(arm), self.hand)
        self.sc.set_arm_joint_target(self.demo.arm_joint_rad(arm))
        self.sc.set_hand_target(self.hand, self._tau())
        self._tick(self._steps(0.3))
        self._sync_tcp()

    def wait(self, seconds):
        self._tick(self._steps(seconds))

    def movej(self, name, vel):
        q0 = self.sc.arm_q[0].cpu().numpy()
        q1 = self.demo.arm_joint_rad(name)
        dur = np.degrees(np.abs(q1 - q0)).max() / (vel * self.sc.cfg["arm"]["deg_s_per_pct"])
        n = self._steps(dur)
        for i in range(1, n + 1):
            self.sc.set_arm_joint_target(q0 + (q1 - q0) * smooth(i / n))
            self._tick()
        self._tick(self._steps(0.2))
        self._sync_tcp()

    def _move(self, path, r1, length, vel):
        ac = self.sc.cfg["arm"]
        ang = math.degrees((r1 * self.tcp_r.inv()).magnitude())
        dur = max(length * 1000.0 / (vel * ac["mm_s_per_pct"]), ang / (vel * ac["deg_s_per_pct"]), 0.1)
        sl = Slerp([0.0, 1.0], R.concatenate([self.tcp_r, r1]))
        n = self._steps(dur)
        for i in range(1, n + 1):
            s = smooth(i / n)
            self._set_tcp(path(s), sl(s))
            self._tick()
        self._tick(self._steps(0.1))

    def movel(self, name, vel):
        p0 = self.tcp_p.copy()
        p1, r1 = self.demo.tcp_base(name)
        self._move(lambda s: p0 + (p1 - p0) * s, r1, float(np.linalg.norm(p1 - p0)), vel)

    def movec(self, via, end, vel):
        p0 = self.tcp_p.copy()
        pv, _ = self.demo.tcp_base(via)
        pe, r1 = self.demo.tcp_base(end)
        f = circle_through(p0, pv, pe)
        length = sum(float(np.linalg.norm(f((k + 1) / 20) - f(k / 20))) for k in range(20))
        self._move(f, r1, length, vel)

    def pose(self, name, ms, cur=None, index_cur=None, thumb_cur=None, **_):
        if cur is not None:
            self.base_cur, self.boost = float(cur), {}
        if index_cur is not None:
            self.boost["index"] = float(index_cur)
        if thumb_cur is not None:
            self.boost["thumb"] = float(thumb_cur)
        self.pose_q(self.demo.hand_rad(name), ms)

    def pose_q(self, q1, ms):
        """손 목표 rad 20 개로 램프 (demo_1 에 없는 자세, 예: grasp2 +15°)."""
        q0 = self.hand
        tau = self._tau()
        n = self._steps(ms / 1000.0)
        for i in range(1, n + 1):
            self.sc.set_hand_target(q0 + (q1 - q0) * smooth(i / n), tau)
            self._tick()
        self.hand = np.asarray(q1, dtype=float)
        self._tick(self._steps(SETTLE_S))

    # ---------- 순서 실행 ----------
    def run(self, until=None, start=True):
        """sequence 를 차례로 실행. until = 이 이름 (손 자세 / TCP 자세) 의 동작까지 하고 멈춘다."""
        first = True
        for st in self.demo.sequence:
            dev, op, args = st["dev"], st["op"], st.get("args", [])
            # 실기 기록 (events.csv / cycle_NNN.csv 의 step 열) 과 같은 이름: hand:grasp0, arm:movel:approach, wait:1.0
            self.label = ("hand:%s" % (args[0] if args else op) if dev == "hand" else
                          "wait:%s" % args[0] if dev == "wait" else
                          "arm:%s:%s" % (op, "->".join(str(a) for a in args)))
            if dev == "arm" and op == "movej":
                if first and start:
                    self.reset(arm=args[0])
                else:
                    self.movej(args[0], st.get("vel", 50))
                first = False
            elif dev == "arm" and op == "movel":
                self.movel(args[0], st.get("vel", 50))
            elif dev == "arm" and op == "movec":
                self.movec(args[0], args[1], st.get("vel", 50))
            elif dev == "hand" and op == "pose":
                self.pose(args[0], **{k: v for k, v in st.items() if k not in ("dev", "op", "args")})
            elif dev == "hand" and op == "wait_arrive":
                self.wait(0.5)
            elif dev == "wait":
                self.wait(args[0])
            if until is not None and args and until in args:
                return True
        return until is None
