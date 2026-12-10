"""πT = 엄지 누르기 정책 (2026-12-08, docs/plan_sprint3_1208.md 3 절 2 단계). P4 env (H3: 저장본 복원·외란) 위에서
행동 4 = 엄지 4 관절, 검지~소지 16 관절은 고정 π4 (P4 teacher 를 export 한 TorchScript) 가 env 안에서 움직인다.

π4 입력은 P4 학습 때와 같게: [actor 관측 앞 99 (관절각·속도·목표·토크 80 + 촉각 18 + 진행도 1), 직전 행동 16 (손 관절 4-19)] + priv 15.
진행도·참조·residual 범위 (검지 x 2)·행동 저역 통과는 env 가 P4 와 같은 규칙으로 처리한다 (엄지만 residual_thumb_scale 배).
"""
from __future__ import annotations

import torch

from .env_h3 import Grasp3PressH3Env


class Grasp4PressPTEnv(Grasp3PressH3Env):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        assert cfg.act_thumb_only and cfg.policy_fingers == "all", "πT 는 act_thumb_only + policy_fingers all"
        self.pi4 = torch.jit.load(cfg.pt_pi4, map_location=self.device).eval()
        self.pi4_act = torch.zeros(self.num_envs, 16, device=self.device)
        print("[PT] 고정 π4 %s, 엄지 residual 배율 %.2f" % (cfg.pt_pi4, cfg.residual_thumb_scale))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        a = torch.cat([actions.clamp(-1.0, 1.0)[:, :4], self.pi4_act.clamp(-1.0, 1.0)], dim=-1)
        super()._pre_physics_step(a)

    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        n = 80 + self.n_tact + 1                                         # 80 + 촉각 + 진행도
        o4 = torch.cat([obs["policy"][:, :n], self.prev_action[:, 4:20], obs["priv"]], dim=-1)
        with torch.no_grad():
            self.pi4_act = self.pi4(torch.nan_to_num(o4)).clone()
        return obs

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "pi4_act"):
            ids = self.robot._ALL_INDICES if env_ids is None else env_ids
            self.pi4_act[ids] = 0.0


class Grasp4PressP4REnv(Grasp3PressH3Env):
    """π4 재학습 (번갈아 2 단계, 2026-12-08): 행동 16 = 검지~소지, 엄지 4 관절 = env 안의 고정 πT (pt_pit, PT 학습 export).
    πT 입력 = [actor 관측 앞 99, 직전 행동 4 (엄지)] + priv 15. 엄지 residual 배율은 πT 학습과 같게 (residual_thumb_scale)."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        assert cfg.act_four_only and cfg.pt_pit, "P4R 은 act_four_only + pt_pit"
        self.pit = torch.jit.load(cfg.pt_pit, map_location=self.device).eval()
        self.pit_act = torch.zeros(self.num_envs, 4, device=self.device)
        print("[P4R] 고정 πT %s, 엄지 residual 배율 %.2f" % (cfg.pt_pit, cfg.residual_thumb_scale))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        a = torch.cat([self.pit_act.clamp(-1.0, 1.0), actions.clamp(-1.0, 1.0)[:, :16]], dim=-1)
        super()._pre_physics_step(a)

    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        n = 80 + self.n_tact + 1
        ot = torch.cat([obs["policy"][:, :n], self.prev_action[:, 0:4], obs["priv"]], dim=-1)
        with torch.no_grad():
            self.pit_act = self.pit(torch.nan_to_num(ot)).clone()
        return obs

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "pit_act"):
            ids = self.robot._ALL_INDICES if env_ids is None else env_ids
            self.pit_act[ids] = 0.0
