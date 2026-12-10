"""skill 2 '3지 파지 유지' (2026-12-07, 2nd sprint 계획서 docs/plan_sprint2_1207.md 4 절).

시작 = skill 1 (재파지) 뒤 규칙으로 엄지·검지를 뗀 상태 (scripts/regrasp_snapshots_end.py). 엄지·검지는 그 자세로 고정 (규칙),
정책은 중지·약지·소지 12 관절을 시작 목표 근처 (g_range_rad) 에서 움직여 **시작 때 노즐 자세를 지킨다**.
외력은 노즐 끝 (피펫 root) 에 world 좌표로, 에피소드마다 한 종류: 꽂기 (피펫 축 위쪽, 축 ±15° 원뿔, 0.5 초 동안 늘었다 유지) /
돌리기 (축 둘레 토크, 1 초 주기 왕복 + 약간 위로) / 일반 (아무 방향 힘, 작게). 크기 상한은 난이도 (성공률 > g_up_rate 이면 올림).

g_e = 노즐 옆 (축에 수직) 변화 [mm], g_th = 축 기울기 변화 [deg], g_dz = 축 방향 밀림 [mm] (모두 시작 대비). 성공 = 끝 g_hold_s 내내
g_e < g_tol_mm, g_th < g_tol_deg, |g_dz| < h_axial_tol_mm.
"""
from __future__ import annotations

import math

import torch

from pipet_regrasp.click import quat_apply

from .env_regrasp import THR_MM, RegraspEnv


class Hold3Env(RegraspEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev, N = self.device, self.num_envs
        z = lambda *s: torch.zeros(N, *s, device=dev)                    # noqa: E731
        self.p0, self.a0 = z(3), z(3)
        self.need_p0 = torch.ones(N, dtype=torch.bool, device=dev)
        self.w_kind = torch.zeros(N, dtype=torch.long, device=dev)       # 0 꽂기, 1 돌리기, 2 일반
        self.w_mag, self.w_t0 = z(), z()
        self.w_dir = z(3)
        self.w_cone = z(3)
        self.ep_ti = z()
        print("[hold3] 외력 꽂기/돌리기/일반 %s, 난이도별 상한 꽂기 %s N, 돌리기 %s N·m, 일반 %s N, 성공 = 끝 %.1f s 동안 옆 %.1f mm, 기울기 %.1f deg, 축 %.1f mm 안"
              % (cfg.h_kind_p, cfg.h_axial_n, cfg.h_twist_nm, cfg.h_general_n, cfg.g_hold_s, cfg.g_tol_mm, cfg.g_tol_deg, cfg.h_axial_tol_mm))

    @property
    def h_level(self):
        return len(self.cfg.h_axial_n) - 1 if self.eval_mode else self.level

    # ---------- 외력 ----------
    def _sample_hold_wrench(self, ids):
        c, n, dev = self.cfg, len(ids), self.device
        if n == 0:
            return
        p = torch.tensor(c.h_kind_p, device=dev)
        self.w_kind[ids] = torch.multinomial(p.expand(n, 3), 1).squeeze(-1)
        L = self.h_level
        top = torch.tensor([c.h_axial_n[L], c.h_twist_nm[L], c.h_general_n[L]], device=dev)[self.w_kind[ids]]
        self.w_mag[ids] = top * (0.2 + 0.8 * torch.rand(n, device=dev))
        self.w_t0[ids] = torch.rand(n, device=dev) * c.h_onset_s
        self.w_dir[ids] = torch.nn.functional.normalize(torch.randn(n, 3, device=dev), dim=-1)
        self.w_cone[ids] = torch.randn(n, 3, device=dev) * math.tan(math.radians(c.h_cone_deg)) / math.sqrt(2.0)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)                               # (H3 의 무작위 외란은 h3_on_prob = 0 으로 끔)
        c = self.cfg
        t = (self.episode_length_buf - self.k_start).float() * self.step_dt - self.w_t0
        ramp = (t / c.h_ramp_s).clamp(0.0, 1.0)
        p, q = self.pipette_pose()                                       # world (env 원점 포함 여부는 아래 위치에만 쓰므로 world 로)
        ax = quat_apply(q, self._zax)
        k = self.w_kind
        cone = self.w_cone - (self.w_cone * ax).sum(-1, keepdim=True) * ax                    # 축에 수직인 성분만
        f_ax = torch.nn.functional.normalize(ax + cone, dim=-1) * (self.w_mag * ramp)[:, None]
        wave = torch.sin(2 * math.pi * t.clamp(min=0.0) / c.h_twist_period_s)
        t_tw = ax * (self.w_mag * wave * (t > 0).float())[:, None]
        f_tw = ax * (c.h_twist_up_n * (t > 0).float())[:, None]
        f_ge = self.w_dir * (self.w_mag * ramp)[:, None]
        F = torch.where((k == 0)[:, None], f_ax, torch.where((k == 1)[:, None], f_tw, f_ge))
        T = torch.where((k == 1)[:, None], t_tw, torch.zeros_like(t_tw))
        self.w_force[:], self.w_torque[:] = F, T
        pos = self.pip.data.root_pos_w.torch                             # 노즐 끝 = 피펫 root (world)
        self.pip.permanent_wrench_composer.set_forces_and_torques_index(
            forces=F[:, None, :].contiguous(), torques=T[:, None, :].contiguous(), positions=pos[:, None, :].contiguous(),
            body_ids=self._body0, env_ids=self._all_i32, is_global=True)

    def _apply_wrench(self):                                             # H3 의 적용은 쓰지 않는다 (위에서 위치를 주어 직접 건다)
        return

    # ---------- 재기 ----------
    def _measure(self):
        p, q = self.nozzle_in_base()
        ax = quat_apply(q, self._zax)
        # 기준 자세는 reset 뒤 첫 물리 step 이 지난 뒤에 잡는다 (reset 직후에는 data 가 아직 앞 에피소드 값이라 전부 '놓침' 이 됐다, 12-07 smoke)
        new = self.need_p0 & (self.episode_length_buf > self.k_start)
        if bool(new.any()):
            self.p0[new], self.a0[new] = p[new], ax[new]
            self.need_p0[new] = False
        d = (p - self.p0) * 1e3
        axial = (d * self.a0).sum(-1)
        lat = (d - axial[:, None] * self.a0).norm(dim=-1)
        th = torch.rad2deg(torch.acos((ax * self.a0).sum(-1).clamp(-1.0, 1.0)))
        wait = self.need_p0                                              # 아직 기준이 없으면 0
        self.g_d = torch.where(wait[:, None], torch.zeros_like(p[:, :2]), (self.p0 - p)[:, :2])
        self.g_e = torch.where(wait, 0.0, torch.nan_to_num(lat, nan=1e3).clamp(max=1e3))
        self.g_th = torch.where(wait, 0.0, torch.nan_to_num(th, nan=180.0))
        self.g_dz = torch.where(wait, 0.0, torch.nan_to_num(axial, nan=1e3))

    def _get_dones(self):
        k = self.episode_length_buf
        self._measure()
        c = self.cfg
        ok_ax = self.g_dz.abs() < c.h_axial_tol_mm
        up = (self.g_th < c.g_tol_deg) & ok_ax
        self.g_in = (self.g_e < c.g_tol_mm) & up
        thr = torch.tensor(THR_MM, device=self.device)
        ok = (self.g_e[:, None] < thr) & up[:, None]
        self.g_streak = torch.where(ok, self.g_streak + 1, torch.zeros_like(self.g_streak))
        self.g_cnt = torch.where(self.g_in, self.g_cnt + 1, torch.zeros_like(self.g_cnt))
        self.g_min = torch.minimum(self.g_min, self.g_e)
        t = (k - self.k_start).float() * self.step_dt
        self.g_tin = torch.where(torch.isnan(self.g_tin) & (self.g_cnt >= self.n_hold), t, self.g_tin)
        ff = self.finger_force()
        self.ep_ti += (ff[:, :2] > c.h_ti_contact_n).any(-1).float()
        self.force_over = torch.where((ff > c.max_finger_force_n).any(-1), self.force_over + self.step_dt, torch.zeros_like(self.force_over))
        bad = ~torch.isfinite(self.robot.data.joint_pos.torch).all(-1) | ~torch.isfinite(self.pip.data.root_pos_w.torch).all(-1)
        dropped, tilted, forced = self.g_dz.abs() > c.g_fail_z_mm, self.g_th > c.g_fail_tilt_deg, (self.force_over > c.max_force_s) | bad
        self.fail_reason = torch.where(dropped, 1, torch.where(tilted, 2, torch.where(forced, 3, 0)))
        self.failed = dropped | tilted | forced
        end = k >= self.k_end
        self.success = end & ~self.failed & (self.g_cnt >= self.n_hold)
        self.click_done = end
        self.fail_in_click = torch.zeros_like(self.failed)
        self.force_finger = torch.where(forced, ff.argmax(-1), self.force_finger)
        term = self.failed | end
        return term, torch.zeros_like(term)

    def eval_extra(self, ids):
        out = super().eval_extra(ids)
        n = (self.episode_length_buf[ids] - self.k_start).clamp(min=1).float()
        out["h_ti_contact"] = self.ep_ti[ids] / n                        # 엄지·검지가 피펫에 닿은 step 비율 (규칙으로 뗐는데 다시 닿음)
        for j, nm in enumerate(("axial", "twist", "general")):
            m = self.w_kind[ids] == j
            out["h_ok_" + nm] = torch.where(m, (self.success[ids] & ~self.failed[ids]).float(), torch.full_like(n, float("nan")))
        return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, "need_p0"):
            return
        ids = self.robot._ALL_INDICES if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.need_p0[ids] = True
        self.ep_ti[ids] = 0.0
        self.g_e0[ids] = 0.0
        self.g_d0[ids] = 0.0                                             # 버티기: 옮길 목표 없음
        self._sample_hold_wrench(ids)
