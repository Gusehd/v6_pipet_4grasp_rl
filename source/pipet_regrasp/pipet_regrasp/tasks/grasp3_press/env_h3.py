"""H3 = 새 π3 '버티기' (2026-11-30 밤 사용자: 스킬 3 조각 π1 재파지 -> π3 버티기 -> π2 누르기).

π1 (H1s-hold 정책) 이 손 안 재파지를 끝낸 순간 (누르기 준비 자세 2 초 대기 끝, 정책 step n_policy) 의 상태를 저장해 두고
(scripts/h2_snapshots.py), 이 env 는 거기서 에피소드를 시작한다. 그 뒤 규칙 기반 엄지가 버튼을 누르고 (딸깍 참조 램프),
π3 (행동 12 = 중지·약지·소지, H1-hold 와 같은 관측 111·잔차) 는 손 안 6DoF 를 정답에 붙잡는다.
외란: 피펫 몸통에 임의의 힘·토크 (world 좌표, h3_resample_s 마다 다시 뽑음, h3_on_prob 확률로 켬) — 엄지 누르기 말고도 버티게.
관측·행동이 H1-hold 와 같아서 H1s teacher 에서 이어받을 수 있다 (진행도만 n_act 가 t_click_s 만큼 길어짐).
"""
from __future__ import annotations

import os

import torch

from .env import Grasp3PressEnv
from .env_h2 import SNAP_BUF


class Grasp3PressH3Env(Grasp3PressEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        snap = torch.load(cfg.h2_snapshot, map_location=dev)
        self.snap = {k: v.to(dev) for k, v in snap.items() if torch.is_tensor(v)}
        self.n_snap = int(self.snap["joint_pos"].shape[0])
        # 12-20: 시작 상태 뽑기 가중치 (기본 None = 고르게). 어려운 시작 (teacher 가 자주 실패) 을 학습 때 더 자주
        swf = getattr(cfg, "snap_weight_file", None)
        self.snap_w = None
        if swf:
            self.snap_w = torch.load(swf, map_location=dev).float()
            assert self.snap_w.shape[0] == self.n_snap
            print("[H3] 시작 상태 가중치 %s (최대/최소 %.1f)" % (swf, float(self.snap_w.max() / self.snap_w.min())))
        # 시작 step: 기본 n_policy (604, 대기 끝). 2026-12-01 사용자: 전환을 누르기 준비 자세 도착 (564 = 26.2 s) 으로 당겨 π3 가 대기 2 초 동안 자세를 바로잡게 (env.h3_k_start=564 + 그 시각 저장본)
        self.k_start = self.n_policy if cfg.h3_k_start is None else int(cfg.h3_k_start)
        assert int(snap["k"]) == self.k_start, "저장한 상태의 시각 %s != 시작 step %d" % (snap["k"], self.k_start)
        print("[H3] 시작 상태 %d 개 (%s), 외란 힘 %.2f N 토크 %.3f N·m, %.1f s 마다, 켬 %.0f %%"
              % (self.n_snap, cfg.h2_snapshot, cfg.h3_force_n, cfg.h3_torque_nm, cfg.h3_resample_s, 100 * cfg.h3_on_prob))
        self.stagger_steps = 0
        self.fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self.snap_id = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.w_force = torch.zeros(self.num_envs, 3, device=dev)
        self.w_torque = torch.zeros(self.num_envs, 3, device=dev)
        self.n_resample = max(1, int(round(cfg.h3_resample_s / self.step_dt)))
        self._all_i32 = torch.arange(self.num_envs, device=dev, dtype=torch.int32)
        self._body0 = torch.zeros(1, device=dev, dtype=torch.int32)
        self.ep_wrench = torch.zeros(self.num_envs, device=dev)
        self.ep_n3 = torch.zeros(self.num_envs, device=dev)

    # ---------- 외란 ----------
    def _sample_wrench(self, ids):
        c, n = self.cfg, len(ids)
        if n == 0:
            return
        on = (torch.rand(n, device=self.device) < c.h3_on_prob).float()[:, None]
        d = torch.nn.functional.normalize(torch.randn(n, 3, device=self.device), dim=-1)
        dt = torch.nn.functional.normalize(torch.randn(n, 3, device=self.device), dim=-1)
        lv = getattr(self, "f_level", 1.0)                              # P4G_d (12-10): 외력 커리큘럼 배율을 몸통 외란에도 (P4F 계열만 f_level 이 있다)
        self.w_force[ids] = on * d * torch.rand(n, 1, device=self.device) * c.h3_force_n * lv
        self.w_torque[ids] = on * dt * torch.rand(n, 1, device=self.device) * c.h3_torque_nm * lv

    def _apply_wrench(self):
        self.pip.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.w_force[:, None, :].contiguous(), torques=self.w_torque[:, None, :].contiguous(),
            body_ids=self._body0, env_ids=self._all_i32, is_global=True)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(actions)
        k = self.episode_length_buf
        due = ((k - self.k_start) % self.n_resample == 0).nonzero(as_tuple=False).squeeze(-1)
        self._sample_wrench(due)
        self._apply_wrench()
        self.ep_wrench += self.w_force.norm(dim=-1)
        self.ep_n3 += 1.0

    # ---------- 관측 ----------
    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        if bool(self.fresh.any()):                                       # 복원 직후: 접촉 센서·토크는 저장한 값으로
            f = self.fresh
            i = self.snap_id[f]
            for key in ("policy", "critic", "teacher"):
                o = obs[key]
                o[f, 60:80] = self.snap["tau_obs"][i]
                if key != "teacher":                                     # 보수적 촉각 (2026-12-07): 저장본 값은 net 모델이라 쓰지 않고 0 (재기 전)
                    o[f, 80:80 + self.n_tact] = 0.0 if getattr(self, "tact_cons", False) else self.snap["tact_obs"][i]
            self.fresh[:] = False
        return obs

    # ---------- 시작 상태 ----------
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) and hasattr(self, "ep_n3"):
            n = self.ep_n3[ids].clamp(min=1)
        super()._reset_idx(ids)
        if len(ids) and hasattr(self, "ep_n3"):
            if "log" in self.extras:
                self.extras["log"]["task/wrench_force_n"] = float((self.ep_wrench[ids] / n).mean())
            self.ep_wrench[ids] = 0.0
            self.ep_n3[ids] = 0.0
        if not hasattr(self, "snap"):                                    # super().__init__ 안의 첫 reset
            return
        self._restore(ids)

    def _restore(self, ids):
        n, S = len(ids), self.snap
        j = torch.randint(0, self.n_snap, (n,), device=self.device)
        if getattr(self, "snap_w", None) is not None:
            j = torch.multinomial(self.snap_w, n, replacement=True)
        so = getattr(self, "snap_override", None)                        # 12-18 엄지 전수 탐색 (scripts/rsl_rl/thumb_sweep_1218.py): 시작 상태 표의 줄을 env 마다 고정. 기본 None = 무작위
        if so is not None:
            j = so[ids]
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
        # 12-18 버그 수정: 엄지 규칙 기준 (env.py _thumb_base, P4H_rr 계열) 은 '에피소드 첫 step (k <= k0)' 에 시작 쥐기 목표로 잡는데,
        # 저장본 시작은 k = k_start (604) 라 그 조건이 참이 된 적이 없다 -> 자동 리셋 뒤에는 지난 에피소드 끝의 (다 누른) 엄지 기준으로 시작해
        # 딸깍 시작 때 버튼이 이미 ~9 mm (성공 불가). 평가는 env 마다 첫 에피소드뿐이라 안 보였다 (학습 중 성공 ~3 % vs 별도 평가 ~90 %).
        # OLD_THUMB_BASE=1 이면 예전대로
        if hasattr(self, "_thumb_base") and os.environ.get("OLD_THUMB_BASE", "0") != "1":
            self._thumb_base[ids] = self.hand_target[ids, :4]
        if getattr(self, "ret_on", False):                               # 12-21 P4HtR: 복귀 목표 = 시작 (저장본) 손 목표
            if not hasattr(self, "ret_q0"):
                self.ret_q0 = self.hand_target.clone()
            self.ret_q0[ids] = self.hand_target[ids]
        if getattr(self, "tact_cons", False):                            # 저장본의 촉각 EMA·이력은 net 모델 값 -> 0 에서 시작
            self.tact_ema[ids] = 0.0
            self.hist[ids, :, 40:40 + self.n_tact] = 0.0
        self.relax_done[ids] = True
        for k in self.dr:
            if k == "delay":                                             # 2026-12-03: 관측 지연은 저장본 값 (저장 때 0) 이 아니라 지금 설정으로 뽑은 값을 둔다 (전에는 지연 1 평가가 지연 0 과 같았다)
                continue
            self.dr[k][ids] = S["dr_" + k][j].to(self.dr[k].dtype)
        c = self.cfg
        if c.dr_btn_k != (1.0, 1.0):
            k0 = self.pip.data.default_joint_stiffness.torch[ids][:, self.pip_btn_idx]
            kk = k0.clone()
            kk[:, self.press_idx] = k0[:, self.press_idx] * self.dr["btn_k"][ids]
            self.pip.write_joint_stiffness_to_sim_index(stiffness=kk, joint_ids=self.pip_btn_idx, env_ids=ids)
        if c.dr_hand_kp != (1.0, 1.0):
            k0 = self.robot.data.default_joint_stiffness.torch[ids][:, self.hand_idx]
            self.robot.write_joint_stiffness_to_sim_index(stiffness=k0 * self.dr["hand_kp"][ids, None], joint_ids=self.hand_idx, env_ids=ids)
        self.prev_delta[ids] = 0.0
        self.episode_length_buf[ids] = self.k_start
        self.fresh[ids] = True
        self.w_force[ids] = 0.0
        self.w_torque[ids] = 0.0
