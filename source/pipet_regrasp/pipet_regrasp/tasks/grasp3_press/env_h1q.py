"""H1q = 짧은 π1, 잔차 없음 (2026-12-02 사용자: 긴 기준 모션 위의 잔차 대신 짧은 에피소드로 손 안 6DoF 정답에 가져다 두기).

기준 동작의 들기 끝 (정책 step k0 — 엄지·검지 고리로 피펫을 매단 자세) 의 상태를 저장해 두고 (scripts/h2_snapshots.py --zero --k <k0>),
이 env 는 거기서 에피소드를 시작한다. 그 뒤 h1q_s 초 동안 손 20 관절을 정책이 목표 변화량 (action_mode delta) 으로 움직인다.
기준 동작의 손 안 조작 (index_out, pick, up, grasp3·4, 고쳐 잡기, relax, 누르기 준비) 은 따르지 않는다. 팔은 들기 끝 자세 그대로 (env.py 의 팔 경로가 들기 끝에서 멈춤).
성공 = 에피소드 끝에 마지막 h1q_hold_s 초 동안 계속 정답 범위 안. 저장본 복원·첫 관측은 H3 env 와 같다 (외란은 끔).
"""
from __future__ import annotations

import torch

from pipet_regrasp.click import pipette_in_palm

from .env_h3 import Grasp3PressH3Env


class Grasp3PressH1qEnv(Grasp3PressH3Env):

    def __init__(self, cfg, render_mode=None, **kwargs):
        cfg.h3_k_start = int(torch.load(cfg.h2_snapshot, map_location="cpu")["k"])     # 저장본의 시각 = 시작 step
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        assert self.k_start == self._k0(), "저장본 시각 %d != 들기 끝 %d" % (self.k_start, self._k0())
        self.n_short = int(round(cfg.h1q_s / self.step_dt))
        self.k_end = self.k_start + self.n_short
        assert self.k_end < self.n_policy, "H1q 에피소드가 기준 동작의 딸깍 시작을 넘는다"
        self.n_hold_q = int(round(cfg.h1q_hold_s / self.step_dt))
        self.pose_k0 = self.k_start                                      # 6DoF 보상·지표는 처음부터
        if self.has_ref_ma:                                              # 전류 상한 고정: 관절마다 기준 동작 π1 구간의 최대
            self.ma_fix = self.ref_ma[self.k_start:self.n_policy + 1].max(0).values
        else:
            self.ma_fix = torch.full((20,), float(cfg.hand_current_ma), device=dev)
        self.q_streak = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.rot_prev = torch.full((self.num_envs,), float("nan"), device=dev)
        self.q_goal = torch.zeros(20, device=dev)
        if cfg.h1q_goal_snapshot:                                        # 끝 손 자세 목표 = π3 시작 손 자세 평균
            g = torch.load(cfg.h1q_goal_snapshot, map_location=dev)
            self.q_goal = g["joint_pos"][:, self.hand_idx].mean(0)
        print("[H1q] 시작 step %d, 에피소드 %d step (%.1f s), 성공 = 끝에 %d step 정답 범위 (%.1f mm, %.1f deg), 전류 상한 %s mA"
              % (self.k_start, self.n_short, cfg.h1q_s, self.n_hold_q, cfg.pose_tol_mm, cfg.pose_tol_deg,
                 [int(x) for x in self.ma_fix.tolist()]))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(actions)
        self.goal_ma = self.ma_fix[None, :] * self.dr["current"][:, None]
        if self.cfg.h1q_squeeze_s > 0.0:                                 # H1q3: 끝에 3지 목표를 π3 가 넘겨받을 수 있는 범위로 조임
            k = self.episode_length_buf.float() + 1.0                    # 이 행동이 쓰이는 step
            k_full = self.k_end - self.n_hold_q                          # 여기서부터 끝까지 rmax
            n_sq = self.cfg.h1q_squeeze_s / self.step_dt
            s = ((k - (k_full - n_sq)) / n_sq).clamp(0.0, 1.0)[:, None]    # 0 = 조이기 전, 1 = 다 조임
            ref3 = self.ref[self.n_policy + 1][None, 8:]
            w = (1.0 - s) * 3.2 + s * self.cfg.h1q_squeeze_rmax          # 3.2 rad = 관절 범위 전체 (제한 없음)
            self.hand_target[:, 8:] = torch.max(torch.min(self.hand_target[:, 8:], ref3 + w), ref3 - w)
            if self.cfg.h1q_squeeze_ti_rmax > 0.0:                       # H1q4: 엄지·검지도 π2 시작 손 자세 쪽으로
                g2 = self.q_goal[None, :8]
                w2 = (1.0 - s) * 3.2 + s * self.cfg.h1q_squeeze_ti_rmax
                self.hand_target[:, :8] = torch.max(torch.min(self.hand_target[:, :8], g2 + w2), g2 - w2)

    def _get_dones(self):
        terminated, time_out = super()._get_dones()
        k = self.episode_length_buf
        rp, rq = pipette_in_palm(self)
        mm = (rp - self.pose_tp).norm(dim=-1) * 1e3
        deg = torch.rad2deg(2.0 * torch.acos((rq * self.pose_tq).sum(-1).abs().clamp(max=1.0)))
        inr = (mm < self.cfg.pose_tol_mm) & (deg < self.cfg.pose_tol_deg)
        self.q_streak = torch.where(inr, self.q_streak + 1, torch.zeros_like(self.q_streak))
        end = (k >= self.k_end) & ~self.failed
        self.success = self.success | (end & (self.q_streak >= self.n_hold_q))
        self.click_done = end
        terminated = self.failed | end
        return terminated, time_out

    def _restore(self, ids):
        super()._restore(ids)
        self.q_streak[ids] = 0
        self.rot_prev[ids] = float("nan")
