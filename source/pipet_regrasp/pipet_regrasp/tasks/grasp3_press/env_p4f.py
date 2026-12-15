"""P4F (2026-12-09 사용자 설계): 4지 파지 π4 를 '버튼에 걸리는 외력' 으로 먼저 단단하게.

엄지 대신 이젝터 패들 윗면의 한 점에 힘을 건다 (엄지 누르기의 자기 동작 반력을 흉내). 에피소드마다 뽑는 것:
  - 작용점: 패들 윗면, 누르는 점 기준 길이 방향 ± p4f_len_mm, 폭 방향 ± p4f_wid_mm (평가 때 p4f_grid 9 x 9 격자)
  - 방향: 누르는 축 (피펫 좌표 -z) 둘레 원뿔 반각 p4f_cone_deg 안 (입체각 균일)
  - 크기: p4f_force_n 범위 균일 [N]
  - 시각: 딸깍 구간 (정책 step n_policy 이후) 시작 + p4f_onset_s 안에서 시작, p4f_ramp_s 동안 0 -> 크기, 끝까지 유지
엄지는 누르기 준비 자세 (rdy_push_tip) 에 그대로 (딸깍 참조를 끔). 성공 판정·보상은 P4 와 같다 (버튼 끝까지 + 밀림 < 5 mm/5° + 3지 접촉).
4지 전류 합 [A] (검지~소지 16 관절 |τ| / 1.125) 을 매 step env.cur4_a 로 둔다 -> 보상 항 cur4 (rewards/terms.py).
"""
from __future__ import annotations

import math

import torch

from pipet_regrasp.click import quat_apply
from pipet_regrasp.pipette_variant import load as _pv_load
from pipet_regrasp.pipette_variant import press_face as _press_face

from .env_h3 import Grasp3PressH3Env


class Grasp4PressP4FEnv(Grasp3PressH3Env):
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev, N = self.device, self.num_envs
        names = list(self.pip.body_names)
        ej = [i for i, n in enumerate(names) if "ejector" in n.lower()]
        assert ej, "피펫에 ejector 링크가 없다: %s" % names
        self._ej = torch.tensor(ej[:1], device=dev, dtype=torch.int32)
        self._ej_i = ej[0]
        v = _pv_load()
        fx, _, fz = _press_face(v)
        self._face0 = torch.tensor([fx - v["root_x_m"], 0.0, fz - v["root_z_m"]], device=dev)     # 링크 원점 -> 누르는 점 (링크 좌표 = 버튼 0 일 때 피펫 좌표)
        d = math.radians(v.get("droop_deg", 20.0))
        self._u_len = torch.tensor([-math.cos(d), 0.0, -math.sin(d)], device=dev)                 # 패들 바깥쪽 (끝 방향)
        self._u_wid = torch.tensor([0.0, 1.0, 0.0], device=dev)
        self.f_dir = torch.zeros(N, 3, device=dev)        # 피펫 좌표 방향 (단위)
        self.f_mag = torch.zeros(N, device=dev)
        self.f_off = self._face0.expand(N, 3).clone()     # 링크 좌표 작용점
        self.f_on = torch.zeros(N, device=dev)            # 시작 지연 [step]
        self.f_cell = torch.zeros(N, dtype=torch.long, device=dev)
        self.cur4_a = torch.zeros(N, device=dev)
        self.ep_cur4 = torch.zeros(N, device=dev)
        self.ep_fn = torch.zeros(N, device=dev)
        self.ep_n4 = torch.zeros(N, device=dev)
        # P4G (2026-12-09): 열 = 4지 관절별 ∑ I² dt [A²·s] (I = |τ| / 1.125). 라그랑주 제약 두 개: 4지 합 <= heat4_target, 가장 뜨거운 관절 <= hot4_target.
        # λ 는 끝난 에피소드 비용의 EMA 가 목표를 넘으면 오르고 밑돌면 내린다 (rsl_rl 은 그대로, 보상 항 heat4 가 -λ x 비용/목표)
        self.press_gate = torch.zeros(N, dtype=torch.bool, device=dev)
        self._heat20 = bool(getattr(cfg, "heat_all20", False))         # P4H_e (12-14): 열 제약에 엄지까지 손 20 관절
        self.i2_step = torch.zeros(N, 20 if self._heat20 else 16, device=dev)
        self.ep_i2j = torch.zeros(N, 20 if self._heat20 else 16, device=dev)
        self.lam = torch.zeros(2, device=dev)
        self.cost_ema = torch.zeros(2, device=dev)
        self.cost_seen = False
        self.succ_ema = torch.zeros((), device=dev)                      # λ 는 성공률 EMA 가 lam_gate_succ 를 넘은 뒤에만 움직인다 (쥐는 법을 배우기 전에 덜 쥐라고 누르지 않게)
        self._ramp = max(1.0, cfg.p4f_ramp_s / self.step_dt)
        print("[P4F] 버튼 외력 %s N, 원뿔 %.0f°, 작용점 길이 ±%.0f 폭 ±%.0f mm, 시작 +%s s, 램프 %.2f s, 격자 %s, 링크 %s"
              % (cfg.p4f_force_n, cfg.p4f_cone_deg, cfg.p4f_len_mm, cfg.p4f_wid_mm, cfg.p4f_onset_s, cfg.p4f_ramp_s, cfg.p4f_grid, names[ej[0]]))
        cu = getattr(cfg, "p4f_curr", None)                               # P4G_c: (시작 배율, 올림 성공률, 내림 성공률, 한 번에 바꾸는 양). None = 끔
        self.f_level = float(cu[0]) if cu else 1.0
        self.curr_ema = 0.0
        self._sample_press(torch.arange(N, device=dev))

    def _sample_press(self, ids):
        c, n, dev = self.cfg, len(ids), self.device
        if n == 0:
            return
        r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)        # noqa: E731
        if c.p4f_grid:                                                       # 평가: env 번호로 9 x 9 격자 칸을 정한다
            g = int(c.p4f_grid)
            cell = ids % (g * g)
            self.f_cell[ids] = cell
            li = (cell // g).float() / max(1, g - 1) * 2.0 - 1.0
            wi = (cell % g).float() / max(1, g - 1) * 2.0 - 1.0
            l, w = li * c.p4f_len_mm, wi * c.p4f_wid_mm
        else:
            l, w = r(-c.p4f_len_mm, c.p4f_len_mm), r(-c.p4f_wid_mm, c.p4f_wid_mm)
        self.f_off[ids] = self._face0 + 1e-3 * (l[:, None] * self._u_len + w[:, None] * self._u_wid)
        cmax = math.cos(math.radians(c.p4f_cone_deg))
        ct = 1.0 - torch.rand(n, device=dev) * (1.0 - cmax)
        st = (1.0 - ct * ct).clamp(min=0.0).sqrt()
        ph = 2.0 * math.pi * torch.rand(n, device=dev)
        self.f_dir[ids] = torch.stack([st * ph.cos(), st * ph.sin(), -ct], dim=-1)
        self.f_mag[ids] = r(*c.p4f_force_n) * self.f_level                 # P4G_c 외력 커리큘럼 (기본 1 = 그대로)
        self.f_on[ids] = r(*c.p4f_onset_s) / self.step_dt

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(actions)                                   # H3 외란 (몸통) 은 set 으로 이 안에서 -> 버튼 힘은 아래에서 add
        k = self.episode_length_buf.float()
        s = ((k - self.n_policy - self.f_on) / self._ramp).clamp(0.0, 1.0)
        pq = self.pip.data.root_quat_w.torch
        f = quat_apply(pq, self.f_dir) * (self.f_mag * s)[:, None]
        bp = self.pip.data.body_pos_w.torch[:, self._ej_i]
        bq = self.pip.data.body_quat_w.torch[:, self._ej_i]
        pos = bp + quat_apply(bq, self.f_off)
        self.pip.permanent_wrench_composer.add_forces_and_torques_index(
            forces=f[:, None, :].contiguous(), positions=pos[:, None, :].contiguous(),
            body_ids=self._ej, env_ids=self._all_i32, is_global=True)
        tau = self.robot.data.applied_torque.torch[:, self.hand_idx[4:20]] if isinstance(self.hand_idx, list) else self.robot.data.applied_torque.torch[:, self.hand_idx][:, 4:20]
        self.cur4_a = tau.abs().sum(-1) / 1.125
        self.press_gate = (s >= 0.95) & (self.f_mag > 0.0)
        tg = getattr(self.cfg, "thumb_gate_s", 0.0)                        # P4GT: 외력 없이 엄지가 누른다 -> 엄지가 push_tip 에 닿을 시각부터 판정
        if tg > 0:
            self.press_gate = k >= self.n_policy + tg / self.step_dt
        tau_h = self.robot.data.applied_torque.torch[:, self.hand_idx] if self._heat20 else tau
        self.i2_step = (tau_h.abs() / 1.125).square() * self.step_dt
        self.ep_i2j += self.i2_step
        self.ep_cur4 += self.cur4_a
        self.ep_fn += f.norm(dim=-1)
        self.ep_n4 += 1.0
        # P4H (2026-12-10): 버튼 누르는 점의 손바닥 좌표 위치. 에피소드 첫 정책 step 값 (= 실기 규칙 rdy_push_tip 쥐기) 을 기준으로 얼마나 옮겨졌나 -> 보상 face_hold
        if getattr(self.cfg.rewards, "w_face_hold", 0.0) > 0 or getattr(self.cfg, "track_face", False):
            from pipet_regrasp.click import PRESS_FACE, quat_conj
            pp, pq = self.pipette_pose()
            fo = self.press_face_env if self.press_face_env is not None else torch.tensor(PRESS_FACE[self.click_cfg["press_joint"]][0], device=self.device).expand_as(pp)
            palm_p, palm_q = self.body_pos(self.palm_body), self.body_quat(self.palm_body)
            fp = quat_apply(quat_conj(palm_q), pp + quat_apply(pq, fo) - palm_p)
            if not hasattr(self, "face0"):
                self.face0 = fp.clone()
            first = self.episode_length_buf <= self._k0() + 1
            self.face0 = torch.where(first[:, None], fp, self.face0)
            self.face_err_mm = (fp - self.face0).norm(dim=-1) * 1e3

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ready = hasattr(self, "ep_n4")
        if ready and len(ids):
            n = self.ep_n4[ids].clamp(min=1)
            cur, fn = float((self.ep_cur4[ids] / n).mean()), float((self.ep_fn[ids] / n).mean())
            succ_now = self.success[ids].float().mean()                  # super 가 success 를 지우기 전에
            alive_now = (self.fail_reason[ids] == 0).float().mean()      # P4H_c: 실패 없이 끝까지 간 비율 (super 가 지우기 전에)
            alive_pr = ((self.fail_reason[ids] == 0) & (self.btn_max[ids] >= self.click_cfg["pressed_m"])).float().mean()   # P4H_c2: 끝까지 + 버튼 10 mm
        super()._reset_idx(ids)
        if ready and len(ids):
            if "log" in self.extras:
                self.extras["log"]["task/cur4_a"] = cur
                self.extras["log"]["task/btn_force_n"] = fn
            ht, hj = getattr(self.cfg, "heat4_target", 0.0), getattr(self.cfg, "hot4_target", 0.0)
            if ht > 0 and hj > 0:
                c = torch.stack([self.ep_i2j[ids].sum(-1).mean(), self.ep_i2j[ids].max(-1).values.mean()])
                tgt = torch.tensor([ht, hj], device=self.device)
                self.cost_ema = c if not self.cost_seen else 0.98 * self.cost_ema + 0.02 * c
                self.cost_seen = True
                self.succ_ema = 0.98 * self.succ_ema + 0.02 * succ_now
                if float(self.succ_ema) >= getattr(self.cfg, "lam_gate_succ", 0.0):
                    self.lam = (self.lam + self.cfg.lam_lr * (self.cost_ema / tgt - 1.0)).clamp(0.0, self.cfg.lam_max)
                if "log" in self.extras:
                    self.extras["log"]["task/heat4_a2s"] = float(c[0])
                    self.extras["log"]["task/hot4_a2s"] = float(c[1])
                    self.extras["log"]["task/lam_heat4"] = float(self.lam[0])
                    self.extras["log"]["task/lam_hot4"] = float(self.lam[1])
                    self.extras["log"]["task/succ_ema"] = float(self.succ_ema)
            cu = getattr(self.cfg, "p4f_curr", None)
            if cu:
                self.curr_ema = 0.98 * self.curr_ema + 0.02 * float(succ_now)
                if self.curr_ema > cu[1]:
                    self.f_level, self.curr_ema = min(1.0, self.f_level + cu[3]), 0.5 * (cu[1] + cu[2])
                elif self.curr_ema < cu[2]:
                    self.f_level, self.curr_ema = max(cu[0], self.f_level - cu[3]), 0.5 * (cu[1] + cu[2])
                if "log" in self.extras:
                    self.extras["log"]["task/force_level"] = self.f_level
                    self.extras["log"]["task/curr_ema"] = self.curr_ema
            pc = getattr(self.cfg, "pose_curr", None)                  # P4H_b2 (12-11): 손 안 자세 실패 기준 커리큘럼 (최소 배율, 성공 EMA 문턱, 배율 곱)
            if pc:
                if not hasattr(self, "pose_scale"):
                    self.pose_scale, self.pose_ema = 1.0, 0.0
                on = getattr(self.cfg, "pose_curr_on", "success")
                met = alive_now if on == "alive" else (alive_pr if on == "alive_pressed" else succ_now)
                self.pose_ema = 0.98 * self.pose_ema + 0.02 * float(met)
                if self.pose_ema > pc[1] and self.pose_scale > pc[0]:
                    self.pose_scale, self.pose_ema = max(pc[0], self.pose_scale * pc[2]), 0.75 * pc[1]
                elif len(pc) > 3 and self.pose_ema < pc[3] and self.pose_scale < 1.0:   # P4H_c2: 누르기를 포기하면 기준을 다시 풂
                    self.pose_scale, self.pose_ema = min(1.0, self.pose_scale / pc[2]), 0.5 * (pc[1] + pc[3])
                if "log" in self.extras:
                    self.extras["log"]["task/pose_lim_mm"] = self.cfg.max_pose_mm * self.pose_scale
                    self.extras["log"]["task/pose_ema"] = self.pose_ema
            self.ep_i2j[ids] = 0.0
            self.ep_cur4[ids] = 0.0
            self.ep_fn[ids] = 0.0
            self.ep_n4[ids] = 0.0
            self._sample_press(ids)

    def _actor_hook(self, actor):
        """P4GT (2026-12-10): 실기 P4GPressRunner 와 같게, 딸깍 구간 (k >= n_policy) 에서 정책이 보는 엄지 값을 그 직전 값으로 고정.
        actor 115 = q 0:20, qd 20:40, 목표 40:60, τ 60:80, 촉각 80:98 (엄지 80:83), 진행도 98, 직전 행동 99:115."""
        if not getattr(self.cfg, "freeze_thumb_obs", False):
            return actor
        if not hasattr(self, "_thumb_frz"):
            self._thumb_frz = torch.zeros(self.num_envs, 4 * 4 + 3, device=self.device)
        cols = list(range(0, 4)) + list(range(20, 24)) + list(range(40, 44)) + list(range(60, 64)) + list(range(80, 83))
        k = self.episode_length_buf
        before = k <= self.n_policy
        cur = actor[:, cols]
        self._thumb_frz = torch.where(before[:, None], cur, self._thumb_frz)
        frz = self._thumb_frz.clone()
        frz[:, 4:8] = 0.0                                                   # 엄지 속도 0
        out = actor.clone()
        out[:, cols] = torch.where(before[:, None], cur, frz)
        return out
