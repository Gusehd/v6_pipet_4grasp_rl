"""H1c = π3-1 을 π2 와 번갈아 학습하는 첫 바퀴 (2026-11-27 밤 사용자: "토크 분산 항을 넣은 π3-1 을 π2 를 써서 다시 학습, 번갈아 가며").

H1b-hold (6DoF + 3지 토크 분산 벌점) 와 같고, 누르기 구간 (정책 step n_policy = 604 부터) 의 엄지·검지 8 관절만 에피소드마다 셋 중 하나가 움직인다:
  규칙 (rule): H1-hold 그대로 (push_tip 참조). π3 가 원래 배운 것
  멈춤 (zero): 누르기 준비 자세 (rdy_push_tip) 그대로
  π2 (pi2):    고정한 π2 (H2 / H2w student exported policy.pt, TorchScript) 가 env 안에서 돈다. H2 env 와 같은 입력·행동 규칙:
               관측 107 = [π3 관측의 앞 98 (관절각·속도·목표·토크·촉각), 진행도 (k - 604) / 80, π2 직전 행동 8] + 관절 이력 1200,
               목표[:8] += a x h2_delta_rad (관절 범위로 자름). π2 는 4 초 (80 step) 로 배웠고 여기 누르기 구간은 1.75 초 (35 step) — π2 는 평균 1.2 초에 누른다
π3 (이 env 의 정책, 행동 12) 는 셋을 구별하는 입력이 없다 = 엄지·검지가 무엇을 하든 6DoF 를 붙잡게 배운다 (1 차 목표 문장).
에피소드 길이·진행도·참조는 H1-hold 와 같다 (H1 teacher model_998 에서 이어받는다).
"""
from __future__ import annotations

import glob
import os

import torch

from .env import Grasp3PressEnv

MODES = ("rule", "zero", "pi2")


class Grasp3PressH1cEnv(Grasp3PressEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        assert cfg.act_three_only and not cfg.ti_var, "H1c 는 3지만 학습 (act_three_only), 엄지·검지 다양화 (ti_var) 없음"
        paths = self._pi2_paths(cfg)
        self.pi2s = [torch.jit.load(p, map_location=dev).eval() for p in paths]
        w = torch.tensor(cfg.h1c_mix, dtype=torch.float32)
        if not self.pi2s:
            w[2] = 0.0
        self.mix_w = (w / w.sum()).to(dev)
        print("[H1c] π2 %d 개 %s, 섞는 비율 rule / zero / pi2 = %s" % (len(self.pi2s), paths, [round(float(x), 2) for x in self.mix_w]))
        N = self.num_envs
        self.mode = torch.zeros(N, dtype=torch.long, device=dev)          # 0 rule, 1 zero, 2 pi2
        self.pi2_id = torch.zeros(N, dtype=torch.long, device=dev)
        self.pi2_act = torch.zeros(N, 8, device=dev)
        self.pi2_prev = torch.zeros(N, 8, device=dev)
        self._sample(torch.arange(N, device=dev))

    @staticmethod
    def _pi2_paths(cfg):
        if cfg.h1c_pi2 != "auto":
            return [p for p in cfg.h1c_pi2.split(":") if p]
        g = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "logs", "rsl_rl", "grasp3_press")
        out = []
        for r in cfg.h1c_pi2_runs.split(":"):
            c = sorted(glob.glob(os.path.join(g, "*_" + r, "exported", "policy.pt")))
            if c:
                out.append(os.path.normpath(c[-1]))
        return out

    def _sample(self, ids):
        n = len(ids)
        self.mode[ids] = torch.multinomial(self.mix_w, n, replacement=True)
        self.pi2_id[ids] = torch.randint(0, max(1, len(self.pi2s)), (n,), device=self.device)
        self.pi2_act = self.pi2_act.clone()                             # inference_mode 에서 만든 텐서일 수 있다 -> 사본에 쓴다
        self.pi2_prev = self.pi2_prev.clone()
        self.pi2_act[ids] = 0.0
        self.pi2_prev[ids] = 0.0

    # ---------- 행동 ----------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        k = self.episode_length_buf.clone()
        ti_prev = self.hand_target[:, :8].clone()
        super()._pre_physics_step(actions)                               # 3지 = π3 (참조 + 보정), 엄지·검지 = 참조 (규칙)
        c = self.cfg
        on = k >= self.n_policy
        zero = on & (self.mode == 1)
        pi2 = on & (self.mode == 2)
        if bool(zero.any()):
            hold = self.ref[self.n_policy][:8].expand_as(ti_prev)
            self.hand_target[:, :8] = torch.where(zero[:, None], hold, self.hand_target[:, :8])
        if bool(pi2.any()):
            a2 = self.pi2_act.clamp(-1.0, 1.0)
            if c.h1c_pi2_freeze == "pressed":                               # H1g: 10 mm 눌린 뒤는 목표 고정 (누른 채 유지)
                a2 = torch.where((self.btn_max >= self.click_cfg["pressed_m"])[:, None], torch.zeros_like(a2), a2)
            tgt = torch.max(torch.min(ti_prev + a2 * c.h2_delta_rad, self.upper[:8]), self.lower[:8])
            self.hand_target[:, :8] = torch.where(pi2[:, None], tgt, self.hand_target[:, :8])
            self.pi2_prev = torch.where(pi2[:, None], a2, self.pi2_prev)

    # ---------- 관측 ----------
    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        if not self.pi2s:
            return obs
        k = self.episode_length_buf
        m = (k >= self.n_policy) & (self.mode == 2)
        if bool(m.any()):
            nt = 80 + self.n_tact
            prog2 = ((k - self.n_policy).float() / self.cfg.h1c_pi2_steps).clamp(0.0, 1.0)[:, None]
            o2 = torch.nan_to_num(torch.cat([obs["policy"][:, :nt], prog2, self.pi2_prev], dim=-1)).clamp(-20.0, 20.0)
            x = torch.cat([o2, obs["hist"]], dim=-1)
            with torch.no_grad():
                a = torch.zeros_like(self.pi2_act)
                for i, net in enumerate(self.pi2s):
                    sel = m & (self.pi2_id == i)
                    if bool(sel.any()):
                        a[sel] = net(x[sel])
            self.pi2_act = torch.where(m[:, None], a, self.pi2_act).clone()
        return obs

    # ---------- 지표·다시 시작 ----------
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        per = {}
        if len(ids) and hasattr(self, "mode") and hasattr(self, "click_done"):
            md = self.mode[ids]
            hc = self.ck_pose_n[ids] > 0
            for i, name in enumerate(MODES):
                s = (md == i) & hc
                if bool(s.any()):
                    per["task/click_mm_" + name] = float(self.ck_pose_mm[ids][s].mean())      # 누르기 구간 6DoF 오차 최대, 엄지·검지 방식별
                    per["task/click_deg_" + name] = float(self.ck_pose_deg[ids][s].mean())
                    per["task/pressed_" + name] = float((self.btn_max[ids][s] >= self.click_cfg["pressed_m"]).float().mean())
        super()._reset_idx(ids)
        if per and "log" in self.extras:
            self.extras["log"].update(per)
        if len(ids) and hasattr(self, "mode"):
            self._sample(ids)
