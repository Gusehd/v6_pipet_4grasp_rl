"""들기가 끝난 뒤 팁 위로 가서 내려가 원을 그리고 다시 올라오는 팔 경로 (CES_2027/motion_sequence_vision.py, 2026-12-04).

st_tip_turn -> st_tip_ready -> st_tip_insert 의 팔·손 명령을 시각표로 옮긴 것. 자세 값은 CES ARM_TCP_POSES (mm, deg, base frame, tool 0).
팔 속도는 가정값: 직선 MM_S x vel %, 방향 DEG_S x vel % (upstream sim.yaml 주석 'vel 100 = 100 mm/s, 18 deg/s' 과 CES ARM_SPEED 20 (demo_1 은 10)).
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from pipet_regrasp.demo import BASE_TO_WORLD, circle_through, smooth

MM_S, DEG_S = 1.0, 0.36            # vel 1 % 당 (assumed)
ROT = (0.0, -55.0, 35.0)
POSES = {                          # CES ARM_TCP_POSES (demo_1.yaml 과 다른 것: move_tip z 433.6 -> 353.6)
    "lifting": (-561.135, -3.0, 433.648, 98.445, -88.081, -61.213),
    "rdy_tip_insert": (-561.135, -3.0, 433.648) + ROT,
    "move_tip": (-353.0, -114.0, 353.648) + ROT,
    "tip_down": (-353.0, -114.0, 177.0) + ROT,
    "tip_find1": (-348.0, -119.0, 177.0) + ROT,
    "tip_find2": (-353.0, -124.0, 177.0) + ROT,
    "tip_find3": (-358.0, -124.0, 177.0) + ROT,
    "tip_deep": (-353.0, -114.0, 168.0) + ROT,
}
T_GRASP4_END = 19.6                # 기준 동작 (R14) 에서 grasp4 가 끝나는 시각 [s], 쥐기 시작부터. 여기까지는 R14 와 같다
T_LIFT_END = 4.2


# 손목 보정 (2026-12-04): CES 자세 그대로면 sim 에서 잘 쥔 피펫 축의 중앙이 수직에서 12.0 deg 기운다 (world 축 AXIS_RAW). 실기 팁 확인 사진에서는 거의 수직
# -> 끼우기 자세의 손목만 그만큼 되돌린다 (TCP 위치는 그대로). 규칙 동작을 바꾸면 다시 잴 것 (scripts/insert_stats.py)
AXIS_RAW = (-0.1886, -0.0889, 0.9780)


def wrist_fix():
    """world 축 AXIS_RAW 를 수직으로 돌리는 회전을 base frame 으로."""
    a = np.array(AXIS_RAW) / np.linalg.norm(AXIS_RAW)
    v = np.cross(a, [0.0, 0.0, 1.0])
    n = np.linalg.norm(v)
    if n < 1e-9:
        return R.identity()
    w = R.from_rotvec(v / n * math.atan2(n, a[2]))
    return BASE_TO_WORLD.inv() * w * BASE_TO_WORLD


def tcp(name):
    p = POSES[name]
    r = R.from_euler("xyz", p[3:], degrees=True)
    return np.array(p[:3]) / 1000.0, (wrist_fix() * r if tuple(p[3:]) == ROT else r)


class Seg:
    """팔 구간 하나: name, t0, t1 [s], pose(t) -> TCP (위치 m, Rotation) base frame."""

    def __init__(self, name, t0, p0, r0, path, r1, length_m, vel, dur=None):
        if dur is None:
            ang = math.degrees((r1 * r0.inv()).magnitude())
            dur = max(length_m * 1e3 / (vel * MM_S), ang / (vel * DEG_S), 0.1)
        self.name, self.t0, self.t1 = name, t0, t0 + dur
        self.path, self.sl = path, Slerp([0.0, 1.0], R.concatenate([r0, r1]))

    def pose(self, t):
        s = smooth((t - self.t0) / (self.t1 - self.t0))
        return self.path(s), self.sl(s)


def schedule(t_grasp4_end=None):
    """(팔 구간 목록, 손 키프레임 목록, 이름 붙은 시각 dict). 시각은 쥐기 시작부터 [s] (env_cfg reference 와 같은 눈금)."""
    segs, marks = [], {}
    cur = ["lifting"]

    def movel(name, t, vel):
        p0, r0 = tcp(cur[0])
        p1, r1 = tcp(name)
        segs.append(Seg("movel " + name, t, p0, r0, lambda s: p0 + (p1 - p0) * s, r1, float(np.linalg.norm(p1 - p0)), vel))
        cur[0] = name
        return segs[-1].t1 + 0.1

    def movec(via, end, t, vel):
        p0, r0 = tcp(cur[0])
        f = circle_through(p0, tcp(via)[0], tcp(end)[0])
        length = sum(float(np.linalg.norm(f((k + 1) / 40) - f(k / 40))) for k in range(40))
        segs.append(Seg("movec %s %s" % (via, end), t, p0, r0, f, tcp(end)[1], length, vel))
        cur[0] = end
        return segs[-1].t1 + 0.1

    c4 = {"cur": 400.0}
    hand = []
    t = T_GRASP4_END if t_grasp4_end is None else float(t_grasp4_end)     # st_tip_turn (12-22 RG: 재파지를 빨리 감으면 앞당겨진다)
    hand += [(t + 1.5, "rdy_tip_insert", c4)]
    t = movel("rdy_tip_insert", t + 1.7, 50)
    t = movel("move_tip", t, 100)                                        # st_tip_ready
    marks["above"] = t
    hand += [(t, "rdy_tip_insert", c4), (t + 1.0, "relax", {}), (t + 2.2, "rdy_tip_insert", c4)]
    t += 2.4
    marks["ready"] = t                                                   # 여기가 재파지 정책이 들어갈 자리 (다시 쥔 뒤, 내려가기 전)
    t = movel("tip_down", t, 35)                                         # st_tip_insert
    marks["down"] = t
    t = movec("tip_find1", "tip_find2", t, 5)
    t = movec("tip_find3", "tip_down", t, 5)
    marks["circle_end"] = t
    t = movel("tip_deep", t + 1.0, 10)
    marks["deep"] = t
    t = movel("move_tip", t, 70)
    marks["up"] = t
    t = math.ceil((t + 1.0) * 20) / 20                                   # 정책 step (0.05 s) 에 맞춤
    hand += [(t, "rdy_tip_insert", c4)]
    marks["end"] = t
    return segs, hand, marks


def tcp_at(segs, t):
    """시각 t 의 TCP. 구간 사이는 앞 구간의 끝 자세."""
    last = None
    for s in segs:
        if t < s.t0:
            break
        last = s
    if last is None:
        return tcp("lifting")
    return last.pose(min(t, last.t1))


def phase_at(segs, marks, t):
    for s in segs:
        if s.t0 <= t <= s.t1 + 0.1:
            return s.name
    return "hand / wait"


if __name__ == "__main__":
    segs, hand, marks = schedule()
    for s in segs:
        print("%6.2f - %6.2f  %s" % (s.t0, s.t1, s.name))
    for h in hand:
        print(h)
    print(marks)
