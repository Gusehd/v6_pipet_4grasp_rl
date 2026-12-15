# 출처: ~/project/rl/pipet_rl_deploy/policy_core/hw.py (v6_core_rl 실기 배포, 2026-11-24 판) 를 2026-12-10 그대로 복사. run_push_tip.py 가 MsFullHand / FakeHand 를 쓴다.
"""실기 손·팔과 정책 사이의 접점. 정책 루프 (run_policy_core.py) 는 아래 HandIO 네 가지만 쓴다.

    read()  -> {"q_deg": 20, "qd_deg_s": 20, "cur_ma": 20, "pressure_hpa": 13}     지금 센서 값
    write(goal_deg 20, goal_ma 20)                                                 손 목표 자세 + 관절별 전류 상한 (기다리지 않고 바로 돌아온다)
    hold()                                                                         지금 자세를 목표로 (멈춤)
    close()

FakeHand        : 하드웨어 없이 도는 흉내 (--dry-run). 전류 상한만큼만 목표를 따라가는 1 차 지연.
MsFullHand      : motion_sequence_full.py 의 V6Hand 객체를 감싼다 (2026-11-24 그 파일을 받아 연결. 실기에서는 아직 한 번도 안 돌렸다).
                  읽기 = 레지스터 0x0000 에서 62 개 (pos 20, cur 20, imu 4, 압력 18), 쓰기 = 0x0114 (goal_curr 20) 다음 0x0100 (목표 펄스 20).
촉각: 실기 18 채널 (손가락당 P1–P3 + 손바닥 P1–P3) -> sim 센서 13 개 (손가락 끝·안 10 + 손바닥 3) 의 대응 (tactile_channels) 은 아직 모른다.
      deploy/probe_tactile.py 로 패드를 하나씩 눌러 찾는다. 대응 없이는 --zero-action (관측을 안 쓰는 기준 동작) 만 돌릴 수 있다.
"""
from __future__ import annotations

import numpy as np

TACTILE_NAMES = ["엄지 끝", "엄지 안", "검지 끝", "검지 안", "중지 끝", "중지 안", "약지 끝", "약지 안", "소지 끝", "소지 안", "손바닥 1", "손바닥 2", "손바닥 3"]


class FakeHand:
    """하드웨어 없는 흉내: 관절은 목표를 향해 한 step 에 최대 (전류 상한 / kp) 만큼 다가간다. 촉각은 닿지 않은 값."""

    def __init__(self, q0_deg, kp_ma_per_deg: float = 36.0, dt: float = 0.05, idle_hpa: float = 1009.0, n_tact: int = 13):
        self.n_tact = n_tact
        self.q = np.asarray(q0_deg, dtype=np.float64).copy()
        self.goal, self.ma = self.q.copy(), np.full(20, 300.0)
        self.kp, self.dt, self.idle = kp_ma_per_deg, dt, idle_hpa
        self.qd, self.cur = np.zeros(20), np.zeros(20)

    def read(self):
        return {"q_deg": self.q.copy(), "qd_deg_s": self.qd.copy(), "cur_ma": self.cur.copy(), "pressure_hpa": np.full(self.n_tact, self.idle)}

    def write(self, goal_deg, goal_ma):
        self.goal, self.ma = np.asarray(goal_deg, dtype=np.float64), np.asarray(goal_ma, dtype=np.float64)
        err = self.goal - self.q
        self.cur = np.clip(self.kp * err, -self.ma, self.ma)
        new = self.q + 0.6 * np.clip(err, -self.ma / self.kp * 4.0, self.ma / self.kp * 4.0)
        self.qd, self.q = (new - self.q) / self.dt, new

    def hold(self):
        self.goal = self.q.copy()

    def close(self):
        pass


# motion_sequence_full.py 의 값 (2026-11-24 받은 파일). ms 모듈을 넘기면 그쪽 값을 쓴다
ADDR_FAST, N_FAST = 0x0000, 62      # pos[20] cur[20] imu[4] hpa[18]: pos·cur 는 int16, 압력은 uint16 [hPa]
ADDR_CMD_POS, ADDR_CMD_CUR, ADDR_HAND_STATUS = 0x0100, 0x0114, 0x0066
PULSE_PER_DEG = 4096.0 / 360.0
MAX_GOAL_CURRENT_MA = 800
FAULT_BITS = 0x3FFF                 # hand_status bit 0-13: Overload / Electrical Shock / Overheat / Input Voltage / 손가락별 Comm Err / Fault
OVERLOAD_BIT = 0x0001


class HandFault(RuntimeError):
    """hand_status 에 새 이상 비트. bits = 새로 켜진 비트."""

    def __init__(self, bits):
        super().__init__("hand_status 에 새 이상 비트 0x%04X" % bits)
        self.bits = int(bits)
PRESSURE_NAMES = ["%s_P%d" % (f, k + 1) for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in range(3)] + ["Palm_P%d" % (k + 1) for k in range(3)]


def _i16(v):
    return v - 0x10000 if v & 0x8000 else v


class MsFullHand:
    """motion_sequence_full.py 의 V6Hand 로 20 Hz 스트리밍 (hand.pose() 는 끝날 때까지 기다려서 못 쓴다 -> 레지스터를 직접 읽고 쓴다).

    hand            : ms.V6Hand (connect() 된 것). hand._read / hand._write / hand._lock / hand.torque_on 을 쓴다
    tactile_channels: 길이 13, sim 센서 순서 (TACTILE_NAMES) 마다 실기 압력 채널 번호 (0-17, PRESSURE_NAMES 순서) 또는 번호 여러 개 (그중 최댓값).
                      None 이면 압력 대신 '닿지 않음' 값을 돌려준다 - allow_no_tactile=True (행동 0 으로 돌릴 때) 가 아니면 read() 가 거부한다
    current_sign    : 실기 전류의 + 가 관절각 + 방향인지. 실기 로그 (upstream reference/…/run_20261111_171332/setup.csv) 에서 빈 손이 움직일 때
                      전류 부호 = 속도 부호인 비율이 대부분 관절에서 0.8-0.98 -> +1 (벌림 관절 J0 몇 개는 0.5-0.65 로 불분명)
    안전: 전류 상한은 0-800 mA 로 자른다. 손가락 하나가 boost_ma (500) 넘는 상한으로 boost_max_s (8 초; 실기에서 고전류 10 초 유지 때 엄지 Overload) 넘게
          계속 있으면 그 손가락을 base_ma 로 내린다. hand_status 에 시작 때 없던 이상 비트가 켜지면 RuntimeError (정책 루프가 멈춘다).
    """

    def __init__(self, hand, tactile_channels=None, current_sign: float = 1.0, dt: float = 0.05, allow_no_tactile: bool = False, n_tact: int | None = None,
                 base_ma: float = 300.0, boost_ma: float = 500.0, boost_max_s: float = 8.0, idle_hpa: float = 1009.0):
        self.hand, self.sign, self.dt = hand, current_sign, dt
        self.tactile_channels, self.allow_no_tactile, self.idle = tactile_channels, allow_no_tactile, idle_hpa
        if tactile_channels is not None and len(tactile_channels) not in (13, 18):
            raise ValueError("tactile_channels 는 13 개 (예전 sim 센서 순서: %s) 또는 18 개 (실기 채널 그대로)" % ", ".join(TACTILE_NAMES))
        self.n_tact = len(tactile_channels) if tactile_channels is not None else (n_tact or 13)
        self.base_ma, self.boost_ma, self.boost_max_s = base_ma, boost_ma, boost_max_s
        self._boost_t = np.zeros(5)                       # 손가락별 고전류 지속 시간 [s]
        self._boost_cut = np.zeros(5, dtype=bool)
        self._last_q = self._last_goal = None
        self._n = 0
        self._tare = None                                 # 압력 영점 보정 (tare): 채널별 (실기에서 잰 닿지 않을 때 값 - sim 이 가정한 값)
        st = hand.read_status() if hasattr(hand, "read_status") else 0
        self._status0 = int(st or 0)

    # ---- 저수준 ----
    def _read_raw(self):
        r = self.hand._read(ADDR_FAST, N_FAST)
        if r is None or len(r) < N_FAST:
            raise RuntimeError("손 센서 읽기 실패 (레지스터 0x0000, 62 개)")
        q = [_i16(v) / PULSE_PER_DEG for v in r[0:20]]
        cur = [float(_i16(v)) for v in r[20:40]]
        return q, None, cur, [float(v) for v in r[44:62]]

    def _write_raw(self, goal_deg, goal_ma):
        pulses = [max(-32768, min(32767, int(d * PULSE_PER_DEG))) for d in goal_deg]          # ms.deg_list_to_pulse 와 같다 (부호 보정 없음)
        cur = [int(max(0.0, min(float(MAX_GOAL_CURRENT_MA), c))) for c in goal_ma]
        with self.hand._lock:
            if not getattr(self.hand, "_torque", True):
                self.hand.torque_on()                     # 지금 위치를 목표로 써 두고 켠다
            self.hand._write(ADDR_CMD_CUR, cur)           # 전류 먼저, 목표는 그 다음 (hand.pose 와 같은 순서)
            self.hand._write(ADDR_CMD_POS, pulses)

    def _check_status(self):
        st = self.hand.read_status()
        new = (int(st) & FAULT_BITS & ~self._status0) if st is not None else 0
        if new:
            raise HandFault(new)

    def tare(self, idle_sim_hpa, n: int = 15):
        """손이 아무것도 닿지 않은 지금 (ready 자세, 쥐기 전) 의 압력을 영점으로 잡는다. 그 뒤 read() 의 압력 = 실측 - 영점 + sim 이 가정한 영점
        -> 접촉 문턱 (1050 hPa) 이 sim 과 같은 '상승량' 이 된다. 2026-11-24 실기 로그: 닿지 않을 때 값이 채널마다 1011-1032 hPa 로 sim 가정 (손가락 1009, 손바닥 1025) 과 달랐다
        (온도에 따라 변한다). idle_sim_hpa: 채널 18 개의 sim 가정값. 돌려주는 값 = 채널별 실측 영점."""
        import time
        acc = []
        for _ in range(n):
            acc.append(self._read_raw()[3])
            time.sleep(0.02)
        idle = np.median(np.asarray(acc, dtype=np.float64), axis=0)
        self._tare = idle - np.asarray(idle_sim_hpa, dtype=np.float64)
        return idle

    # ---- HandIO ----
    def read(self):
        q, qd, cur, p = self._read_raw()
        q = np.asarray(q, dtype=np.float64)
        if qd is None:
            qd = np.zeros(20) if self._last_q is None else (q - self._last_q) / self.dt
        self._last_q = q
        self._n += 1
        if self._n % 6 == 0:                              # 0.3 초마다
            self._check_status()
        p = np.asarray(p, dtype=np.float64)
        raw = p
        if self._tare is not None:
            p = p - self._tare
        if self.tactile_channels is None:
            if not self.allow_no_tactile:
                raise RuntimeError("촉각 채널 대응 (tactile_channels 13 개) 이 없다 - deploy/probe_tactile.py 로 찾아 --tactile-map 으로 준다 "
                                   "(행동 0 으로만 돌릴 때는 --zero-action)")
            tact = np.full(self.n_tact, self.idle)
        else:
            tact = np.array([p[list(c)].max() if isinstance(c, (list, tuple)) else p[int(c)] for c in self.tactile_channels])
        return {"q_deg": q, "qd_deg_s": np.asarray(qd, dtype=np.float64), "cur_ma": self.sign * np.asarray(cur, dtype=np.float64),
                "pressure_hpa": tact, "pressure_raw_hpa": raw}

    def write(self, goal_deg, goal_ma):
        ma = np.asarray(goal_ma, dtype=np.float64).copy()
        hot = ma.reshape(5, 4).max(-1) > self.boost_ma    # 손가락별 고전류 여부
        self._boost_t = np.where(hot, self._boost_t + self.dt, 0.0)
        self._boost_cut = np.where(hot, self._boost_cut | (self._boost_t > self.boost_max_s), False)
        for f in np.nonzero(self._boost_cut)[0]:
            if self._boost_t[f] <= self.boost_max_s + self.dt * 1.5:
                print("[hand] 손가락 %d 고전류가 %.0f 초를 넘어 %.0f mA 로 내린다" % (f, self.boost_max_s, self.base_ma))
            ma[4 * f:4 * f + 4] = np.minimum(ma[4 * f:4 * f + 4], self.base_ma)
        self._last_goal = [float(v) for v in goal_deg]
        self._write_raw(self._last_goal, [float(v) for v in ma])

    def hold(self):
        """멈춤: 마지막으로 보낸 목표를 그대로 두고 전류 상한만 base_ma 로 내린다 (목표를 지금 자세로 바꾸면 쥐는 힘이 0 이 되어 피펫을 놓친다)."""
        goal = self._last_goal if self._last_goal is not None else self._read_raw()[0]
        self._write_raw([float(v) for v in goal], [self.base_ma] * 20)

    def close(self):
        pass
