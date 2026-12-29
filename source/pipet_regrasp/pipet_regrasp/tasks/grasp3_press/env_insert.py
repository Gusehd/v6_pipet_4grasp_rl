"""규칙 기반 전체 동작 (집기 -> 손 안 올리기 -> 팁 위 -> 내려가 원 그리기 -> 누르기 -> 다시 올라오기). 정책 없음 (행동 0), 2026-12-04.

손 동작은 R14 기준 동작 (실기 시각표), 들기 뒤 팔은 insert_path.py. 팁·랙은 물리에 없다 (목표는 점으로만 본다) -> 접촉으로 인한 밀림은 안 나온다.
지표: 로봇 받침 기준 노즐 끝 (피펫 root = 스캔 피펫의 노즐 끝) 위치와 피펫 축 기울기. 랙은 로봇에 고정이라 팔이 같은 자리에 가도 쥔 자세가 다르면 노즐이 달라진다.
"""
from __future__ import annotations

import torch

from pipet_regrasp.click import quat_apply, quat_conj, quat_mul
from pipet_regrasp.demo import tcp_to_flange_world
from pipet_regrasp.kinematics import ik_world

from .env import Grasp3PressEnv
from .insert_path import schedule, tcp_at
from .regrasp_cfg import MARKS, SEGS  # noqa: F401

class Grasp3PressInsertEnv(Grasp3PressEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.t_app = cfg.t_approach_s
        self.hist = torch.zeros(self.num_envs, cfg.hist_len, 40 + self.n_tact, device=self.device)   # 관절각·목표 40 + 촉각 (_hist_update)
        n0 = self.n_close + self.n_lift                                  # 들기가 끝나는 물리 step
        n1 = self.n_policy * cfg.decimation
        q, rows = self.arm_path[-1].cpu().numpy().astype(float), []
        worst = 0.0
        segs = SEGS if getattr(cfg, "t_grasp4_end", None) is None else schedule(cfg.t_grasp4_end)[0]
        for k in range(n0, n1 + 1):
            p, r = tcp_at(segs, k * self.physics_dt - self.t_app)
            q, ep, er = ik_world(*tcp_to_flange_world(p, r), q, iters=50)
            worst = max(worst, ep)
            rows.append(q.copy())
        assert worst < 1e-3, "팁 끼우기 경로 IK 실패 %.2e m" % worst
        import numpy as np
        self.arm_ext = torch.tensor(np.array(rows), dtype=torch.float32, device=self.device)
        self.ext0 = n0
        self.arm_stop = len(rows) - 1                                    # 팔을 이 번호에서 멈춘다 (기본 = 끝까지)
        dq = (self.arm_ext[1:] - self.arm_ext[:-1]).abs().max() / self.physics_dt
        print("[insert] 팔 경로 %.1f s, IK 오차 최대 %.1e m, 관절 속도 최대 %.0f deg/s" % ((n1 - n0) * self.physics_dt, worst, float(torch.rad2deg(dq))))

    def _hist_update(self, actor):
        """이력 한 칸 = [관절각 20, 목표 20, 촉각 0/1 n_tact] (2026-12-04 사용자: 촉각도 이력에). 문턱은 앞 과제와 같다 (sim_lab.yaml tactile)."""
        f = torch.cat([actor[:, 0:20], actor[:, 40:60], actor[:, 80:80 + self.n_tact]], dim=-1)
        if self.hist.shape[-1] != f.shape[-1]:
            self.hist = torch.zeros(self.num_envs, self.cfg.hist_len, f.shape[-1], device=self.device)
        self.hist = torch.cat([self.hist[:, 1:], f[:, None]], dim=1)
        new = self.episode_length_buf == 0
        if bool(new.any()):
            self.hist[new] = f[new, None, :]
        return self.hist.flatten(1)

    def k_of(self, t):
        """쥐기 시작부터의 시각 [s] -> 정책 step."""
        return int(round((t + self.t_app) / self.step_dt))

    def _apply_action(self) -> None:
        k_phys = self._phase_step() * self.cfg.decimation + self.substep
        super()._apply_action()
        m = k_phys >= self.ext0
        if bool(m.any()):
            ids = m.nonzero(as_tuple=False).squeeze(-1)
            self.robot.set_joint_position_target_index(target=self.arm_ext[(k_phys[ids] - self.ext0).clamp(max=self.arm_stop)],
                                                       joint_ids=self.arm_idx, env_ids=ids)

    def _get_dones(self):
        super()._get_dones()                                             # 실패 판정은 하되 (failed, fail_reason) 에피소드는 끊지 않는다
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.failed = z.clone()
        return z, z.clone()

    def nozzle_in_base(self):
        """로봇 받침이 기본 자리에 있다고 보고 옮긴 노즐 위치 (N, 3) 와 피펫 자세 quat (N, 4): 랜덤화로 받침을 옮긴 것을 되돌린다."""
        p, q = self.pipette_pose()
        bp = self.robot.data.root_pos_w.torch - self.scene.env_origins
        bq = self.robot.data.root_quat_w.torch
        d = self.robot.data.default_root_pose.torch
        rel_p, rel_q = quat_apply(quat_conj(bq), p - bp), quat_mul(quat_conj(bq), q)
        return d[:, :3] + quat_apply(d[:, 3:7], rel_p), quat_mul(d[:, 3:7], rel_q)
