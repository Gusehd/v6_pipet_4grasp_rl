"""H2 (3rd sprint, 2026-11-27 사용자): 고정한 3지 파지 정책 π3 위에서 엄지·검지 누르기 정책 π2 를 배우는 환경.

역할 분담 (docs/3rd_sprint_plan.md):
  π3 (H1_student_hold1000, 중지·약지·소지 12 관절): 엄지·검지가 무엇을 하든 손 안 6DoF 를 정답값에 붙잡는다. 이 env 안에서 TorchScript 로 돌고 학습하지 않는다.
  π2 (이 env 의 행동 8 개 = 엄지·검지 8 관절): 엄지로 이젝터를 누른다. 잔차 없음 — 매 step 목표 += a x h2_delta_rad (관절 범위로 자름).

에피소드: H1-hold 를 π3 로 '누르기 준비 자세 (rdy_push_tip) 2 초 대기' 끝 (정책 step n_policy = 604) 까지 돌려 저장한 상태
(scripts/h2_snapshots.py) 에서 시작한다. 그 뒤 규칙 기반 엄지·검지 동작은 없고 π2 가 바로 움직인다. 길이 = t_click_s (4 초 = 80 step).
π3 의 입력은 H1-hold 학습 때와 같게 만든다: 관측 111 (진행도는 H1-hold 의 n_act 639 기준) + 관절 이력 1200, 행동 저역 통과 0.3, 보정 ± 0.3 rad (딸깍 구간 값).
"""
from __future__ import annotations

import torch

from .env import Grasp3PressEnv

SNAP_ROBOT = ("joint_pos", "joint_vel", "joint_tgt", "root_pose")
SNAP_PIP = ("pip_root_pose", "pip_root_vel", "pip_joint_pos", "pip_joint_vel")
SNAP_BUF = ("hand_target", "goal_ma", "prev_action", "act_used", "hist", "tact_ema", "z0", "ref_delta", "push_off", "inhand_p", "inhand_q")
SNAP_OBS = ("tau_obs", "tact_obs")                                     # 복원 직후 첫 관측에 쓸 값 (접촉 센서·적용 토크는 sim step 전에는 옛 값)


class Grasp3PressH2Env(Grasp3PressEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        assert cfg.act_ti_only and cfg.click_mode == "policy", "H2 는 act_ti_only + click_mode policy"
        self.pi3 = torch.jit.load(cfg.h2_pi3, map_location=dev).eval()
        snap = torch.load(cfg.h2_snapshot, map_location=dev)
        self.snap = {k: v.to(dev) for k, v in snap.items() if torch.is_tensor(v)}
        self.n_snap = int(self.snap["joint_pos"].shape[0])
        assert int(snap["k"]) == self.n_policy, "저장한 상태의 시각 %s != n_policy %d" % (snap["k"], self.n_policy)
        print("[H2] π3 %s, 시작 상태 %d 개 (%s)" % (cfg.h2_pi3, self.n_snap, cfg.h2_snapshot))
        self.stagger_steps = 0                                           # train_eval._stagger_restart: 시각을 흩지 않는다
        self.pi3_act = torch.zeros(self.num_envs, 12, device=dev)
        self.blend_from = torch.zeros(self.num_envs, 20, device=dev)     # h2_blend_s: 앞 스킬의 마지막 손 목표
        self.fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self.snap_id = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.ep_f_index = torch.zeros(self.num_envs, device=dev)          # 지표: 검지 피펫 접촉력 평균 [N], 엄지
        self.ep_f_thumb = torch.zeros(self.num_envs, device=dev)
        self.ep_index_touch = torch.zeros(self.num_envs, device=dev)
        self.ep_n2 = torch.zeros(self.num_envs, device=dev)

    def _k0(self) -> int:                                                # 진행도 (π2 관측) 는 π2 시작 = 0, 끝 = 1
        return self.n_policy

    # ---------- 행동 ----------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        c = self.cfg
        a2 = actions.clamp(-1.0, 1.0)[:, :8]
        a3 = self.pi3_act.clamp(-1.0, 1.0)
        k = self.episode_length_buf
        first = k <= self.n_policy
        self.act_rate = torch.where(first, torch.zeros_like(a2[:, 0]), (a2 - self.prev_action[:, :8]).square().mean(-1))
        delta = torch.where(first[:, None], torch.zeros_like(a2), a2 - self.prev_action[:, :8])
        self.act_acc = torch.where(k <= self.n_policy + 1, torch.zeros_like(a2[:, 0]), (delta - self.prev_delta[:, :8]).square().mean(-1))
        self.prev_delta[:, :8] = delta
        # π3: H1-hold 와 같은 규칙 (저역 통과 0.3, 참조 + 보정 x 0.3 rad)
        used3 = c.h2_pi3_ema * a3 + (1.0 - c.h2_pi3_ema) * self.act_used[:, 8:]
        self.act_used[:, 8:] = used3
        ref = self.ref[(k + 1).clamp(max=self.n_act)]
        tgt = self.hand_target.clone()
        tgt[:, 8:] = ref[:, 8:] + used3 * c.h2_pi3_rmax
        if getattr(c, "h2_blend_s", 0.0) > 0.0:                          # 전환 직후: 앞 스킬의 손 모양 -> π3 손 모양으로 천천히
            al = ((k - self.n_policy + 1).float() / (c.h2_blend_s / self.step_dt)).clamp(0.0, 1.0)[:, None]
            tgt[:, 8:] = (1.0 - al) * self.blend_from[:, 8:] + al * tgt[:, 8:]
        if c.h2_pi2_rmax > 0.0:                                          # 잔차 π2 (2026-12-01): 규칙 기반 엄지·검지 누르기 참조 + 보정 (행동 0 = 규칙 기반)
            used2 = c.h2_pi3_ema * a2 + (1.0 - c.h2_pi3_ema) * self.act_used[:, :8]
            tgt[:, :8] = ref[:, :8] + used2 * c.h2_pi2_rmax
        else:
            tgt[:, :8] = self.hand_target[:, :8] + a2 * c.h2_delta_rad
        self.act_used[:, :8] = used2 if c.h2_pi2_rmax > 0.0 else a2
        self.hand_target = torch.max(torch.min(tgt, self.upper), self.lower)
        self.prev_action[:, :8] = a2
        self.prev_action[:, 8:] = a3
        start = k == self.n_policy
        if bool(start.any()):
            self._click_begin(start)
        self.substep = 0
        self.heat_acc.zero_()
        self.heat3_acc.zero_()
        self.spread_acc.zero_()
        self.spread3_acc.zero_()
        self.tau_abs_acc.zero_()

    # ---------- 관측 ----------
    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        if bool(self.fresh.any()):                                       # 복원 직후: 접촉 센서·토크는 저장한 값으로
            f = self.fresh
            i = self.snap_id[f]
            for key in ("policy", "critic", "teacher"):
                o = obs[key]
                o[f, 60:80] = self.snap["tau_obs"][i]
                if key != "teacher":
                    o[f, 80:80 + self.n_tact] = self.snap["tact_obs"][i]
            self.fresh[:] = False
        # π3 관측 111 = [관절각·속도·목표·토크 80, 촉각 18, 진행도 (H1-hold 기준), 직전 행동 12] + 관절 이력
        a2 = obs["policy"]
        prog3 = ((self.episode_length_buf - self.cfg.h2_pi3_k0).float() / (self.cfg.h2_pi3_n_act - self.cfg.h2_pi3_k0)).clamp(0.0, 1.0)[:, None]
        o3 = torch.cat([a2[:, :80 + self.n_tact], prog3, self.prev_action[:, 8:20]], dim=-1)
        o3 = torch.nan_to_num(o3).clamp(-20.0, 20.0)
        with torch.no_grad():                                            # inference_mode 텐서는 밖에서 제자리 수정이 안 된다
            self.pi3_act = self.pi3(torch.cat([o3, obs["hist"]], dim=-1)).clone()
        return obs

    # ---------- 지표 ----------
    def _get_rewards(self) -> torch.Tensor:
        r = super()._get_rewards()
        ff = self.finger_force()
        self.ep_f_thumb += ff[:, 0]
        self.ep_f_index += ff[:, 1]
        self.ep_index_touch += (ff[:, 1] > self.click_cfg["contact_threshold_n"]).float()
        self.ep_n2 += 1.0
        return r

    # ---------- 시작 상태 ----------
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) and hasattr(self, "ep_n2"):
            n = self.ep_n2[ids].clamp(min=1)
        super()._reset_idx(ids)
        if len(ids) and hasattr(self, "ep_n2") and "log" in self.extras:
            self.extras["log"].update({
                "task/index_force_n": float((self.ep_f_index[ids] / n).mean()),      # π2 동안 검지 피펫 접촉력 평균 (받치나)
                "task/thumb_force_n": float((self.ep_f_thumb[ids] / n).mean()),
                "task/index_touch": float((self.ep_index_touch[ids] / n).mean()),    # 검지가 피펫에 닿은 step 비율
            })
            for b in (self.ep_f_index, self.ep_f_thumb, self.ep_index_touch, self.ep_n2):
                b[ids] = 0.0
        if not hasattr(self, "snap"):                                    # super().__init__ 안의 첫 reset (아직 저장 상태를 안 읽음)
            return
        self._restore(ids)

    def _restore(self, ids):
        n, S = len(ids), self.snap
        j = torch.randint(0, self.n_snap, (n,), device=self.device)
        self.snap_id[ids] = j
        org = self.scene.env_origins[ids]
        rp = S["root_pose"][j].clone()
        rp[:, :3] += org
        self.robot.write_root_pose_to_sim_index(root_pose=rp, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=S["joint_pos"][j], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=S["joint_vel"][j], env_ids=ids)
        self.robot.set_joint_position_target_index(target=S["joint_tgt"][j], env_ids=ids)
        pp = S["pip_root_pose"][j].clone()
        pp[:, :3] += org
        self.pip.write_root_pose_to_sim_index(root_pose=pp, env_ids=ids)
        self.pip.write_root_velocity_to_sim_index(root_velocity=S["pip_root_vel"][j], env_ids=ids)
        self.pip.write_joint_position_to_sim_index(position=S["pip_joint_pos"][j], env_ids=ids)
        self.pip.write_joint_velocity_to_sim_index(velocity=S["pip_joint_vel"][j], env_ids=ids)
        for k in SNAP_BUF:
            getattr(self, k)[ids] = S[k][j]
        self.relax_done[ids] = True
        for k in self.dr:
            if k == "delay":                                             # 2026-12-03: 관측 지연은 저장본 값 (저장 때 0) 이 아니라 지금 설정으로 뽑은 값을 둔다 (전에는 지연 1 평가가 지연 0 과 같았다)
                continue
            self.dr[k][ids] = S["dr_" + k][j].to(self.dr[k].dtype)
        # 랜덤화 값 중 sim 에 쓰는 것 (버튼 스프링, 손 강성) 을 저장한 env 의 값으로
        c = self.cfg
        if c.dr_btn_k != (1.0, 1.0):
            k0 = self.pip.data.default_joint_stiffness.torch[ids][:, self.pip_btn_idx]
            kk = k0.clone()
            kk[:, self.press_idx] = k0[:, self.press_idx] * self.dr["btn_k"][ids]
            self.pip.write_joint_stiffness_to_sim_index(stiffness=kk, joint_ids=self.pip_btn_idx, env_ids=ids)
        if c.dr_hand_kp != (1.0, 1.0):
            k0 = self.robot.data.default_joint_stiffness.torch[ids][:, self.hand_idx]
            self.robot.write_joint_stiffness_to_sim_index(stiffness=k0 * self.dr["hand_kp"][ids, None], joint_ids=self.hand_idx, env_ids=ids)
        self.pi3_act[ids] = S["pi3_act"][j]
        self.blend_from[ids] = S["hand_target"][j]
        self.prev_delta[ids] = 0.0
        self.episode_length_buf[ids] = self.n_policy
        self.fresh[ids] = True
