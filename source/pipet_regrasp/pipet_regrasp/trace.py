"""시뮬레이션 시계열 기록 - 실기 demo_1 로그 (logs/run_*/cycle_NNN.csv) 와 같은 열 이름을 쓴다.

upstream pipet_rl/trace.py 이식 (열 이름·단위 그대로). 바뀐 점: PipetSim 을 받고, 기울기는 PipetSim.pipette_tilt_deg.
실기 열: t_cycle_s, step, pos_deg_<손가락>_J<k>, cur_mA_<손가락>_J<k>, ...
여기서 추가하는 열: goal_mA_* (관절별 goal_curr), goal_deg_* (목표 자세), force_N_<손가락> (접촉력), pip_*, tilt_deg,
tau_Nm_* (PD 식 토크, 이 레포에서 추가).
pos_deg / goal_deg 는 실기 손 좌표 (deg) 로 되돌린 값이라 실기 기록과 바로 겹쳐 볼 수 있다.
"""
import csv

import torch

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
JOINTS = ["%s_J%d" % (f, k) for f in FINGERS for k in range(4)]


def columns():
    return (["t_cycle_s", "step"] + ["pos_deg_" + j for j in JOINTS] + ["cur_mA_" + j for j in JOINTS]
            + ["goal_deg_" + j for j in JOINTS] + ["goal_mA_" + j for j in JOINTS]
            + ["force_N_" + f for f in FINGERS] + ["pip_x", "pip_y", "pip_z", "tilt_deg"]
            + ["tau_Nm_" + j for j in JOINTS])


class TraceWriter:
    def __init__(self, sim, demo, path, env=0):
        self.sc, self.env = sim, env
        self.to_deg = torch.tensor(demo.scale * 360.0 / 4096.0, dtype=torch.float32, device=sim.device)   # rad -> 실기 deg
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(columns())
        self.rows = 0

    def row(self, t, step):
        sc, e = self.sc, self.env
        r = lambda x, n: [round(float(v), n) for v in x]            # noqa: E731
        out = [round(t, 3), step]
        out += r(sc.hand_q[e] * self.to_deg, 2) + r(sc.hand_current[e], 1)
        out += r(sc.hand_goal[e] * self.to_deg, 2) + r(sc.hand_goal_ma[e], 0)
        out += r(sc.finger_force()[e], 3)
        p, _ = sc.pipette_pose()
        out += r(p[e], 4) + [round(float(sc.pipette_tilt_deg()[e]), 2)]
        out += r(sc.hand_tau[e], 4)
        self.w.writerow(out)
        self.rows += 1

    def close(self):
        self.f.close()
