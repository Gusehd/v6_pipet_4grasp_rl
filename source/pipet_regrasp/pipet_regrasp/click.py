"""딸깍 시험 (규칙 기반 성공 판정, PLAN 2 절) + 사전 판정 (기하).

호스트 (PipetSim 또는 RL env) 에 필요한 것 (모두 (N, ...) torch, env 원점 기준 위치, 쿼터니언 xyzw):
  hand_goal (N, 20), hand_goal_ma (N, 20)   손 목표 / 관절별 전류 상한 (쓰기 가능)
  finger_force() -> (N, 5)                  손가락별 접촉력 (엄지..소지)
  pipette_pose() -> (pos, quat)             피펫 root
  button_pos() -> (N, 2)                    버튼 변위 [m], 순서 = btn_names
  btn_names                                 ["button_joint", "ejector_joint"]
  body_pos(i), body_quat(i), palm_body       손바닥 자세
  robot.body_names
  physics_step()                            물리 1 step (run_click 에서만)

시험 순서 (configs/click.yaml)
  1. begin(): 그 순간 손 목표를 고정하고 피펫의 손 기준 자세를 기록
  2. click_time_s 동안 click_joints (기본 엄지 끝마디 rh_F01_J04 하나) 목표를 0 -> click_delta_deg 로 등속 증가,
     엄지 상한 thumb_current_ma. 매 step update(): 버튼 변위 >= pressed_m AND 손 기준 밀림 < 5 mm, 5° AND 3지 접촉 >= 2
     (그리고 시작 때 버튼이 pressed_m x max_button0_frac 미만) 가 hold_s 동안 연속으로 모두 맞으면 그 순간을 성공으로 잠그고 그때 각도 (명령 / 실측) 를 기록 (success_anytime)
  3. settle_s 더 돌린 뒤 evaluate(): 결과 dict
  4. end(): 손 목표·상한을 원래대로
"""
import math
import os

import torch
import yaml

from pipet_regrasp.demo import REPO, load_yaml, smooth

THUMB_ALL = [0, 1, 2, 3]      # HAND_DOFS 순서의 엄지 4 관절
THUMB_JOINT_LINK = {"rh_F01_J01": "rh_Finger01_Link01", "rh_F01_J02": "rh_Finger01_Link02",
                    "rh_F01_J03": "rh_Finger01_Link03", "rh_F01_J04": "rh_Finger01_Link04"}   # 관절 -> child link (축 = +z)
THREE = [2, 3, 4]             # finger_force 순서의 중지·약지·소지

# 버튼 누르는 면 (피펫 base_link 좌표) - pipette.urdf 의 충돌 형상에서 계산
#   이젝터: 관절 원점 (-0.0158, 0, 0.236), 패들 박스는 y 축 -20° 기울어짐 (바깥 = -x 로 갈수록 아래), 두께 6 mm -> 윗면.
#          upstream (패들 14 mm) 은 패들 가운데. pipette_model: long (configs/sim_lab.yaml) 이면 바깥 끝에서 press_from_tip_m 안쪽
#   트리거: 관절 원점 (0.017, 0, 0.215) + 원기둥 중심 (-0.00125, 0, 0), x 축 방향 길이 8.5 mm -> +x 끝면
#          치수·방향은 pipet_regrasp/pipette_variant.py (configs/sim_lab.yaml pipette_model)
from pipet_regrasp.pipette_variant import press_face as _ejector_face  # noqa: E402

_EJ_FACE = _ejector_face()
PRESS_FACE = {
    "ejector_joint": (_EJ_FACE, (0.0, 0.0, -1.0)),
    "button_joint": ((0.017 - 0.00125 + 0.00425, 0.0, 0.215), (-1.0, 0.0, 0.0)),
}


def load_click_cfg():
    with open(os.path.join(REPO, "configs", "click.yaml"), encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c["pressed_m"] = load_yaml("configs", "pipette.yaml")["buttons"][c["press_joint"]]["pressed_m"]
    if c.get("pressed_mm_override") is not None:                   # upstream 값 대신 (configs/click.yaml)
        c["pressed_m"] = float(c["pressed_mm_override"]) * 1e-3
    return c


# ---------- 쿼터니언 (xyzw) ----------
def quat_conj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def quat_mul(a, b):
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    return torch.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], dim=-1)


def quat_apply(q, v):
    qv = torch.cat([v, torch.zeros_like(v[..., :1])], dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., :3]


def quat_angle(q):
    return 2.0 * torch.atan2(q[..., :3].norm(dim=-1), q[..., 3].abs())


def pipette_in_palm(h):
    """피펫 root 의 손바닥 기준 (위치, quat)."""
    pp, pq = h.body_pos(h.palm_body), h.body_quat(h.palm_body)
    p, q = h.pipette_pose()
    qi = quat_conj(pq)
    return quat_apply(qi, p - pp), quat_mul(qi, q)


def prejudge(h, cfg):
    """사전 판정 (기하): 엄지 끝 ↔ 버튼 면 거리 [m], 엄지 굽힘 방향 ↔ 누름 방향 각도 [rad], 통과 여부. 모두 (N,)."""
    bn = h.robot.body_names
    tip = h.body_pos(bn.index("rh_Finger01_Link05"))
    face, push = PRESS_FACE[cfg["press_joint"]]
    p, q = h.pipette_pose()
    dev = tip.device
    face_t = getattr(h, "press_face_env", None)                          # 형상 랜덤화: env 마다 캡 길이가 달라 누르는 점도 다르다 (env.press_face_env)
    face_w = p + quat_apply(q, face_t if face_t is not None else torch.tensor(face, device=dev).expand_as(p))
    push_w = quat_apply(q, torch.tensor(push, device=dev).expand_as(p))
    dist = (tip - face_w).norm(dim=-1)
    # 엄지 끝이 click_joints 를 + 로 굽힐 때 움직이는 방향 (결합 URDF 는 손 관절 축이 child link 의 +z)
    vel = torch.zeros_like(tip)
    z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(tip)
    for link in (THUMB_JOINT_LINK[j] for j in cfg["click_joints"]):
        i = bn.index(link)
        vel = vel + torch.cross(quat_apply(h.body_quat(i), z), tip - h.body_pos(i), dim=-1)
    cosang = (vel * push_w).sum(-1) / (vel.norm(dim=-1) * push_w.norm(dim=-1)).clamp_min(1e-9)
    ang = torch.acos(cosang.clamp(-1.0, 1.0))
    ok = (dist < cfg["pre_max_dist_mm"] * 1e-3) & (ang < math.radians(cfg["pre_max_angle_deg"]))
    return dist, ang, ok


class ClickTest:
    def __init__(self, host, cfg=None):
        from pipet_regrasp.demo import HAND_DOFS

        self.h = host
        self.cfg = cfg or load_click_cfg()
        self.press_idx = host.btn_names.index(self.cfg["press_joint"])
        self.joints = [HAND_DOFS.index(j) for j in self.cfg["click_joints"]]

    def steps(self, dt):
        self.n_hold = max(1, int(round(self.cfg.get("hold_s", 0.0) / dt)))      # 성공 조건 연속 유지 step 수
        return int(round(self.cfg["click_time_s"] / dt)), int(round(self.cfg["settle_s"] / dt))

    def begin(self):
        h = self.h
        self.goal0, self.ma0 = h.hand_goal.clone(), h.hand_goal_ma.clone()
        self.rel_p0, self.rel_q0 = pipette_in_palm(h)
        self.btn0 = h.button_pos()[:, self.press_idx].clone()
        self.q0 = h.hand_q[:, self.joints].clone()
        self.pre = prejudge(h, self.cfg)
        ma = self.ma0.clone()
        ma[:, THUMB_ALL] = float(self.cfg["thumb_current_ma"])
        h.hand_goal_ma = ma
        N, dev = self.goal0.shape[0], self.goal0.device
        self.cmd_deg = 0.0
        self.done = torch.zeros(N, dtype=torch.bool, device=dev)
        self.done_cmd_deg = torch.full((N,), float("nan"), device=dev)
        self.done_q_deg = torch.full((N,), float("nan"), device=dev)
        self.first_press_cmd_deg = torch.full((N,), float("nan"), device=dev)
        self.btn_max = self.btn0.clone()
        self.snap = None                                  # 성공 순간의 판정 값 (env 별)
        self.hold = torch.zeros(N, dtype=torch.long, device=dev)          # 성공 조건이 연속으로 맞은 step 수
        self.hold_max = torch.zeros(N, dtype=torch.long, device=dev)
        if not hasattr(self, "n_hold"):
            self.n_hold = 1

    def target(self, s):
        """s: 0..1 램프 진행도 -> click_joints 목표 = 시작 목표 + s x click_delta_deg (등속), 관절 한계에서 자름."""
        g = self.goal0.clone()
        self.cmd_deg = self.cfg["click_delta_deg"] * s
        g[:, self.joints] += math.radians(self.cmd_deg)
        self.h.hand_goal = g

    def _now(self):
        h, c = self.h, self.cfg
        btn = h.button_pos()[:, self.press_idx]
        p, q = pipette_in_palm(h)
        slip_mm = (p - self.rel_p0).norm(dim=-1) * 1e3
        slip_deg = torch.rad2deg(quat_angle(quat_mul(q, quat_conj(self.rel_q0))))
        f = h.finger_force()
        n3 = (f[:, THREE] > c["contact_threshold_n"]).sum(dim=-1)
        pressed = btn >= c["pressed_m"]
        held = (slip_mm < c["max_slip_mm"]) & (slip_deg < c["max_slip_deg"])
        grip = n3 >= c["min_three_contacts"]
        fresh = self.btn0 < c.get("max_button0_frac", 0.5) * c["pressed_m"]        # 시작 때 이미 눌려 있지 않았나
        return {"success": pressed & held & grip & fresh, "pressed": pressed, "held": held, "grip": grip, "fresh": fresh,
                "button_mm": btn * 1e3, "slip_mm": slip_mm, "slip_deg": slip_deg, "three_contacts": n3, "finger_force": f}

    def update(self):
        """매 step: 성공 순간을 잠그고 각도·최대 눌림을 기록."""
        now = self._now()
        self.btn_max = torch.max(self.btn_max, now["button_mm"] / 1e3)
        newp = now["pressed"] & torch.isnan(self.first_press_cmd_deg)
        self.first_press_cmd_deg[newp] = self.cmd_deg
        # hold_s (2026-11-20): 조건이 n_hold step 연속으로 맞아야 성공. 깨지면 0 부터
        self.hold = torch.where(now["success"], self.hold + 1, torch.zeros_like(self.hold))
        self.hold_max = torch.max(self.hold_max, self.hold)
        new = (self.hold >= self.n_hold) & ~self.done
        if bool(new.any()):
            dq = torch.rad2deg(self.h.hand_q[:, self.joints] - self.q0).mean(-1)
            self.done_cmd_deg[new] = self.cmd_deg
            self.done_q_deg[new] = dq[new]
            if self.snap is None:
                self.snap = {k: v.clone() for k, v in now.items()}
            else:
                for k, v in now.items():
                    self.snap[k][new] = v[new]
            self.done |= new
        return now

    def evaluate(self):
        now = self._now()
        if self.cfg.get("success_anytime", True) and self.snap is not None:
            for k, v in self.snap.items():                  # 성공한 env 는 성공 순간의 값
                now[k] = torch.where(self.done.view(-1, *([1] * (v.dim() - 1))), v, now[k])
            now["success"] = self.done.clone()
        now.update({"button0_mm": self.btn0 * 1e3, "button_max_mm": self.btn_max * 1e3,
                    "success_cmd_deg": self.done_cmd_deg, "success_q_deg": self.done_q_deg,
                    "first_press_cmd_deg": self.first_press_cmd_deg, "hold_max_steps": self.hold_max,
                    "pre_dist_mm": self.pre[0] * 1e3, "pre_angle_deg": torch.rad2deg(self.pre[1]), "pre_ok": self.pre[2]})
        return now

    def end(self):
        self.h.hand_goal, self.h.hand_goal_ma = self.goal0, self.ma0


def run_click(host, dt, cfg=None, on_step=None):
    """PipetSim 같은 호스트에서 딸깍 시험 전체를 돌린다. 결과 dict (N,) 텐서."""
    t = ClickTest(host, cfg)
    n_ramp, n_settle = t.steps(dt)
    t.begin()
    for k in range(1, n_ramp + n_settle + 1):
        t.target(min(1.0, k / max(1, n_ramp)))
        host.physics_step()
        t.update()
        if on_step is not None:
            on_step()
    res = t.evaluate()
    t.end()
    return res
