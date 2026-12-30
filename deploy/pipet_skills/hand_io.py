"""CES V6Hand 를 20 Hz 로 읽고 쓰는 부분 (hand.pose() 는 끝날 때까지 기다려서 정책 루프에 못 쓴다).

deploy/hw.py 의 MsFullHand 에서 촉각 부분만 뺀 것: 두 정책 모두 촉각을 보지 않는다 (묶음 tactile_off = true). 그래서 압력 영점도 필요 없다.
읽기 = 레지스터 0x0000 에서 62 개 (관절각 20, 전류 20, imu 4, 압력 18), 쓰기 = 0x0114 (전류 상한 20) 다음 0x0100 (목표 20).
"""
from __future__ import annotations

import numpy as np

ADDR_FAST, N_FAST = 0x0000, 62
ADDR_CMD_POS, ADDR_CMD_CUR = 0x0100, 0x0114
PULSE_PER_DEG = 4096.0 / 360.0
MAX_MA = 800.0
FAULT_BITS = 0x3FFF                 # hand_status bit 0-13
OVERLOAD_BIT = 0x0001
BASE_MA = 300.0                     # 평소 전류 상한
BOOST_MA, BOOST_MAX_S = 500.0, 8.0  # 손가락 하나가 500 mA 넘는 상한으로 8 초 넘게 있으면 300 mA 로 내린다


class HandFault(RuntimeError):
    """hand_status 에 시작할 때 없던 이상 비트가 켜졌다. bits = 새로 켜진 비트."""

    def __init__(self, bits):
        super().__init__("hand_status 에 새 이상 비트 0x%04X" % bits)
        self.bits = int(bits)


def _i16(v):
    return v - 0x10000 if v & 0x8000 else v


class HandIO:
    def __init__(self, hand, dt: float = 0.05):
        self.hand, self.dt = hand, dt
        self._boost_t, self._boost_cut = np.zeros(5), np.zeros(5, dtype=bool)
        self._last_q = self._last_goal = None
        self._n = 0
        self._status0 = int(hand.read_status() or 0)      # 이전 실행에서 남은 비트는 무시, 새로 켜진 것만 본다

    def read(self):
        r = self.hand._read(ADDR_FAST, N_FAST)
        if r is None or len(r) < N_FAST:
            raise RuntimeError("손 센서 읽기 실패 (레지스터 0x0000, 62 개)")
        q = np.array([_i16(v) / PULSE_PER_DEG for v in r[0:20]])
        qd = np.zeros(20) if self._last_q is None else (q - self._last_q) / self.dt
        self._last_q = q
        self._n += 1
        if self._n % 6 == 0:                              # 0.3 초마다
            st = self.hand.read_status()
            new = (int(st) & FAULT_BITS & ~self._status0) if st is not None else 0
            if new:
                raise HandFault(new)
        return {"q_deg": q, "qd_deg_s": qd, "cur_ma": np.array([float(_i16(v)) for v in r[20:40]]), "hpa": np.array([float(v) for v in r[44:62]])}

    def write(self, goal_deg, goal_ma):
        ma = np.asarray(goal_ma, dtype=np.float64).copy()
        hot = ma.reshape(5, 4).max(-1) > BOOST_MA
        self._boost_t = np.where(hot, self._boost_t + self.dt, 0.0)
        self._boost_cut = np.where(hot, self._boost_cut | (self._boost_t > BOOST_MAX_S), False)
        for f in np.nonzero(self._boost_cut)[0]:
            ma[4 * f:4 * f + 4] = np.minimum(ma[4 * f:4 * f + 4], BASE_MA)
        self._last_goal = [float(v) for v in goal_deg]
        self._send(self._last_goal, ma)

    def hold(self):
        """마지막 목표를 그대로 두고 전류 상한만 300 mA 로. (목표를 지금 자세로 바꾸면 쥐는 힘이 0 이 되어 피펫을 놓친다)"""
        if self._last_goal is not None:
            self._send(self._last_goal, np.full(20, BASE_MA))

    def pulses(self):
        """마지막 목표 [펄스 20] (V6Hand._goal 에 적어 둘 값)."""
        return self._to_pulses(self._last_goal)

    @staticmethod
    def _to_pulses(goal_deg):
        return [max(-32768, min(32767, int(d * PULSE_PER_DEG))) for d in goal_deg]

    def _send(self, goal_deg, goal_ma):
        cur = [int(max(0.0, min(MAX_MA, float(c)))) for c in goal_ma]
        with self.hand._lock:
            if not getattr(self.hand, "_torque", True):
                self.hand.torque_on()
            self.hand._write(ADDR_CMD_CUR, cur)           # 전류 먼저, 목표는 그 다음
            self.hand._write(ADDR_CMD_POS, self._to_pulses(goal_deg))
