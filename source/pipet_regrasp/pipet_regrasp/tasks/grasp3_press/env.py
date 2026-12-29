"""grasp3_press: 거치대의 피펫을 손 20 관절로 집어 들고, 엄지 딸깍이 되는 자세로 가져간다 (PLAN v3).

에피소드 (env_cfg 시간, 기본 0–1.5 s 손 닫기 / –3.5 s 들기 / –5.0 s 유지 / –6.75 s 딸깍 (굽히기 0.5 + 유지 1.0 + 여유))
  - 팔: 스크립트. approach 정지 -> demo_1 movel approach->lifting (IK 를 미리 풀어 둔 관절 경로) -> lifting 정지
  - 손: 정책 (delta 또는 residual 모드). 물리 step 마다 전류 상한 clamp (upstream 식, PipetSim.hand_targets 와 같음)
  - 딸깍: 정책 구간이 끝나면 행동 무시, 손 목표 고정, configs/click.yaml 의 엄지 관절을 등속으로 굽히며 매 물리 step 판정.
    버튼 눌림 (10 mm) & 손 기준 밀림 < 5 mm, 5° & 3지 접촉 >= 2 & 시작 때 안 눌림 이 hold_s (1 s) 연속 -> 성공. 딸깍 구간 끝에 종료
보상: 설계별 (cfg.rewards = rewards/press5.py·hold3.py 의 표, 계산은 rewards/terms.py). 성공, 발열, shaping, 실패 벌점 …
종료 (실패): 들기 뒤 피펫이 안 올라감 / 기울기 초과 / 손가락 접촉력 8 N 이 0.5 s 넘게
"""
from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from isaaclab.envs import DirectRLEnv

from pipet_regrasp.click import PRESS_FACE, THREE, THUMB_ALL, load_click_cfg, pipette_in_palm, prejudge, quat_apply
from pipet_regrasp.demo import ARM_DOFS, HAND_DOFS, Demo, smooth, tcp_to_flange_world
from pipet_regrasp.kinematics import ik_world
from pipet_regrasp.layout import approach_offset, grasp_tilt, tilt_pose
from pipet_regrasp.scene_cfg import (BUTTON_TARGETS, FINGER_SENSORS, LAB, PALM_SENSORS, PIP_CONTACT_BODIES, SIM, TACTILE18, approach_state, enable_contact_reports,
                                 filter_hand_self_pairs)

from .env_cfg import Grasp3PressEnvCfg
from .rewards.terms import active as reward_terms
from .rewards.terms import compute_terms

THREE_J = [i for f in (2, 3, 4) for i in range(f * 4 + 1, f * 4 + 4)]
FINGER_OF_JOINT = torch.arange(20) // 4


class Grasp3PressEnv(DirectRLEnv):
    cfg: Grasp3PressEnvCfg

    def __init__(self, cfg: Grasp3PressEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.__post_init__()
        from isaaclab_physx.physics import PhysxCfg                      # Kit 시작 뒤라 여기서 import (env_cfg 주석)
        phys = cfg.sim.physics if isinstance(cfg.sim.physics, PhysxCfg) else PhysxCfg()
        phys.gpu_max_rigid_patch_count = cfg.gpu_max_rigid_patch_count
        cfg.sim.physics = phys
        if cfg.viser:                                                    # 무거운 import 라 여기서 (CLAUDE.md)
            from isaaclab_visualizers.viser import ViserVisualizerCfg
            cfg.sim.visualizer_cfgs = [ViserVisualizerCfg(bind_address="127.0.0.1", port=cfg.viser_port,
                                                          max_visible_envs=cfg.viser_max_envs)]
        super().__init__(cfg, render_mode, **kwargs)
        dev, N = self.device, self.num_envs
        self.demo = Demo()
        self.click_cfg = load_click_cfg()
        for k in ("max_slip_mm", "max_slip_deg", "hold_s", "min_three_contacts", "pressed_m"):   # 12-18 P4Hc: pressed_m (누름 깊이 판정) 도   # 12-16: min_three_contacts 도 (P4Hrr0T0HC = 0)          # P4G_b (12-09): 성공 밀림 기준을 cfg 에서 덮어씀 (기본 None = 파일 값). P4H_d2 (12-12): hold_s 도
            v = getattr(cfg, "succ_" + k, None)
            if v is not None:
                self.click_cfg[k] = v
        self.robot, self.pip, self.contact = self.scene["robot"], self.scene["pipette"], self.scene["hand_contact"]
        names = self.robot.joint_names
        self.arm_idx = [names.index(n) for n in ARM_DOFS]
        self.hand_idx = [names.index(n) for n in HAND_DOFS]
        self.btn_names = list(BUTTON_TARGETS)
        self.pip_btn_idx = [self.pip.joint_names.index(n) for n in self.btn_names]
        self.press_idx = self.btn_names.index(self.click_cfg["press_joint"])
        self.palm_body = self.robot.body_names.index("rh_Palm")
        cb = self.contact.body_names
        self.finger_bodies = [[i for i, n in enumerate(cb) if n.startswith("rh_Finger%02d" % f)] for f in range(1, 6)]
        # 촉각 센서 배치 (env_cfg tactile_layout): "s13" = 손가락 마디 패드 2 개씩 + 손바닥 3 (T17 까지), "p18" = 실기 채널 순서 18 개 (손끝 패드 포함)
        tact_names = TACTILE18 if cfg.tactile_layout == "p18" else FINGER_SENSORS + PALM_SENSORS
        self.n_tact = len(tact_names)
        self.sensor_bodies = [cb.index(n) for n in tact_names]
        self.pc_finger = [[i for i, n in enumerate(PIP_CONTACT_BODIES) if n.startswith("rh_Finger%02d" % f)] for f in range(1, 6)]
        self.pc_sensor = [PIP_CONTACT_BODIES.index(n) for n in tact_names]
        self.cs_sensor = [self.contact.body_names.index(n) for n in tact_names]   # 전체 접촉력 (actor)
        self.thumb_tip = self.robot.body_names.index("rh_Finger01_Link05")
        # 누르는 점 (피펫 좌표). 형상 랜덤화면 env 마다 다르다: env i 의 피펫 = 변형 i % n (MultiUsdFileCfg random_choice False)
        self.press_face_env = None
        self.shape_id = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        if cfg.pipette_shapes > 0:
            from pipet_regrasp.pipette_variant import load as _pv_load, press_face as _pv_face
            faces = torch.tensor([_pv_face(_pv_load("real_s%d" % i)) for i in range(cfg.pipette_shapes)], dtype=torch.float32, device=dev)
            self.shape_id = torch.arange(self.num_envs, device=dev) % cfg.pipette_shapes
            self.press_face_env = faces[self.shape_id]
        # 촉각 관측 (configs/sim_lab.yaml tactile): 접촉 문턱 [N] = (제조사 표시 문턱 1050 hPa - 닿지 않을 때 값) x 100 Pa x 패드 넓이. 센서 13 개 순서
        tc = LAB["tactile"]
        nf = self.n_tact - len(PALM_SENSORS)                            # 손끝 패드 (p18) 넓이는 마디 패드와 같다고 둔다 (assumed)
        area = [tc["pad_area_mm2"]["finger"]] * nf + list(tc["pad_area_mm2"]["palm"])
        rise = [tc["contact_abs_hpa"] - tc["idle_hpa"]["finger"]] * nf + [tc["contact_abs_hpa"] - tc["idle_hpa"]["palm"]] * len(PALM_SENSORS)
        self.tactile_thr = torch.tensor([float(r) * 100.0 * a * 1e-6 for r, a in zip(rise, area)], device=dev)
        self.tactile_binary = (cfg.tactile_obs or tc["obs"]) == "binary"
        # 촉각 지수 이동 평균 (2026-11-23 사용자): sim 센서는 강체라 닿는 순간 값이 튄다 -> 물리 step 마다 y += a (x - y), a = 1 - exp(-dt / tau).
        # 실물 센서의 탄성 변형으로 생기는 감지 지연을 흉내 낸다. actor 촉각 관측 (과 영상 패널) 에만 쓴다. 종료 판정·특권 관측은 원래 힘
        tau_s = float(tc.get("ema_tau_s", 0.0) if cfg.tactile_ema_s is None else cfg.tactile_ema_s)
        self.tact_alpha = 1.0 if tau_s <= 0.0 else 1.0 - math.exp(-self.physics_dt / tau_s)
        self.tact_ema = torch.zeros(self.num_envs, len(self.cs_sensor), device=dev)
        # 촉각 랜덤화 (2026-11-29 밤, env_cfg dr_tact_scale / dr_tact_drop): env·채널마다 문턱 배율 (log 균등), 채널 끊김 (늘 0). reset 때 뽑음
        self.tact_mult = torch.ones(self.num_envs, len(self.cs_sensor), device=dev)
        self.tact_keep = torch.ones(self.num_envs, len(self.cs_sensor), device=dev)
        # 보수적 촉각 (2026-12-07, env_cfg tactile_model): 피펫 접촉점·법선 힘을 센서 body 좌표로 보고 패드 중앙·수직만 센다 (pipet_regrasp.tactile_pads)
        self.tact_cons = getattr(cfg, "tactile_model", "net") == "conservative"
        if self.tact_cons:
            from pipet_regrasp.tactile_pads import cos_cone, tensors
            self._pad_c, self._pad_u, self._pad_v, self._pad_h, self._pad_n = tensors(dev)
            self._pad_cos = cos_cone(cfg.tact_cone_deg)
            self._pc_tact = [self.scene["pc_" + n] for n in tact_names]
        self.click_j = [HAND_DOFS.index(j) for j in self.click_cfg["click_joints"]]
        self.act_sl = slice(0, 4) if cfg.act_thumb_only else slice(0, 8) if cfg.act_ti_only else (slice(8, 20) if cfg.act_three_only else (slice(4, 20) if cfg.act_four_only else slice(0, 20)))     # 정책 행동이 닿는 손 관절 (관측의 직전 행동, 변화율 평균)
        assert not cfg.act_three_only or cfg.policy_fingers == "three", "act_three_only 는 policy_fingers='three' 와 같이 쓴다"
        assert not cfg.act_four_only or cfg.policy_fingers == "four", "act_four_only 는 policy_fingers='four' 와 같이 쓴다"
        self.t3_j0 = 4 if cfg.policy_fingers == "four" else 8                # torque3 벌점·heat3 지표의 관절 = 정책 손가락 (4지면 검지부터)
        self.t3_sl = slice(0, 4) if cfg.act_thumb_only else slice(self.t3_j0, 20)   # πT: 엄지 4 관절
        self.heat_j = {"three": list(range(8, 20)), "four": list(range(4, 20))}.get(cfg.rewards.heat_fingers, list(range(20)))   # 12-18 P4Hc: "four" = 검지~소지 (엄지 뺌)
        hw = torch.ones(len(self.heat_j), device=dev)
        hw[[i for i, j in enumerate(self.heat_j) if j < 4]] = float(getattr(cfg.rewards, "heat_thumb_w", 1.0))
        self.heat_w = hw / hw.mean()                                         # 가중 평균 (가중치 평균 1 로 맞춤: heat_thumb_w = 1 이면 예전 mean 과 같다)
        print("[reward] 보상 설계 %s: %s" % (cfg.rewards.name or "(이름 없음)", ", ".join(reward_terms(cfg.rewards))))

        self._rscale = torch.ones(20, device=dev)
        self._rscale[4:8] = cfg.residual_index_scale
        self._rscale[0:4] = cfg.residual_thumb_scale
        self.lower = torch.tensor(self.demo.lower, dtype=torch.float32, device=dev)
        self.upper = torch.tensor(self.demo.upper, dtype=torch.float32, device=dev)
        hc = SIM["hand"]
        deg_per_rad = torch.tensor(self.demo.scale * 360.0 / 4096.0, dtype=torch.float32, device=dev)
        self.kp_ma_per_rad = hc["kp_ma_per_deg"] * deg_per_rad

        # 시간 (물리 step / 정책 step)
        pdt = self.physics_dt
        # 내려오기 (2026-11-23 사용자: 손은 거치대에서 떨어진 위에서 내려와 접근한 뒤 쥔다, demo_1 home -> approach). t_approach_s 0 이면 예전처럼 approach 에서 시작
        self.n_app = int(round(cfg.t_approach_s / pdt))
        self.n_close = self.n_app + int(round(cfg.t_close_s / pdt))      # 닫기가 끝나는 물리 step (내려오기 포함)
        self.n_lift = int(round(cfg.t_lift_s / pdt))
        self.n_policy = int(round((cfg.t_approach_s + cfg.t_close_s + cfg.t_lift_s + cfg.t_hold_s) / self.step_dt))   # 정책 step 수
        self.n_click_ramp = max(1, int(round(self.click_cfg["click_time_s"] / pdt)))
        self.n_click_hold = max(1, int(round(self.click_cfg.get("hold_s", 0.0) / pdt)))   # 성공 조건 연속 유지 물리 step 수
        n_click = int(round(cfg.t_click_s / pdt))
        assert n_click >= self.n_click_ramp + self.n_click_hold, "t_click_s 가 click_time_s + hold_s 보다 짧다 (성공할 수 없음)"
        self.arm_path = self._arm_path()                       # (n_app + n_lift + 1, 6): 내려오기, 들기
        # 딸깍 방식 (env_cfg click_mode, 2026-11-21 사용자 결정): "policy" 면 딸깍 구간에도 정책이 손을 움직인다 (n_act = 에피소드 전체)
        self.policy_click = cfg.click_mode == "policy"
        self.n_act = int(self.max_episode_length) if self.policy_click else self.n_policy
        # 12-21 P4HtR: 복귀 구간 시작 step (누르기 끝). 끔이면 아주 큰 값
        self.ret_on = float(getattr(cfg, "ret_s", 0.0)) > 0
        self.k_ret = self.n_policy + int(round(cfg.ret_press_s / self.step_dt)) if self.ret_on else 10 ** 9
        self.n_ret_hold = max(1, int(round(getattr(cfg, "ret_hold_s", 1.0) / self.step_dt)))
        self.tail_on = float(getattr(cfg, "tail_s", 0.0)) > 0 and self.ret_on   # 12-22 깔때기 측정: 복귀 끝 (k_tail) 뒤 규칙 뒷부분
        if self.tail_on:
            self.k_tail = self.k_ret + int(round(cfg.ret_s / self.step_dt))
            A, W, prev = [], [], None
            for name, dur in cfg.tail_seq:
                n = max(1, int(round(dur / self.step_dt)))
                P = None if name == "hold" else self.demo.hand_rad(name)
                for i in range(n):
                    s_ = smooth((i + 1) / n)
                    if P is None:
                        A.append(prev if prev is not None else np.zeros(20)); W.append(0.0 if prev is None else 1.0)
                    elif prev is None:
                        A.append(P); W.append(s_)
                    else:
                        A.append(prev + (P - prev) * s_); W.append(1.0)
                if P is not None:
                    prev = P
            self.tail_ref = torch.tensor(np.array(A), dtype=torch.float32, device=self.device)
            self.tail_w = torch.tensor(W, dtype=torch.float32, device=self.device)
        self.ref = self._reference()                           # (n_act + 1, 20) 정책 step 별 참조 손 자세
        self.q_ready = self.ref[0].clone()
        if cfg.friction_pad is not None or cfg.friction_link is not None or cfg.friction_pipette is not None:
            self.set_friction(cfg.friction_pad, cfg.friction_link, cfg.friction_pipette)

        # 버퍼
        self.hand_target = self.q_ready.expand(N, 20).clone()
        self.goal_ma = torch.full((N, 20), cfg.hand_current_ma, device=dev)
        self.ref_delta = torch.zeros(N, 20, device=dev)         # "relax" 키프레임: env 마다 잰 (실제 자세 - relax_deg) - 참조
        self.relax_rad = torch.tensor(cfg.relax_deg * (4096.0 / 360.0) / self.demo.scale, dtype=torch.float32, device=dev)
        self.relax_rad[:4] = 0.0
        self.prev_action = torch.zeros(N, 20, device=dev)
        self.act_used = torch.zeros(N, 20, device=dev)          # 저역 통과 뒤 실제로 쓴 행동
        self.act_rate = torch.zeros(N, device=dev)              # 이번 step 의 행동 변화율
        self.act_acc = torch.zeros(N, device=dev)               # 이번 step 의 행동 2 차 차분 (왔다 갔다 하는 떨림, R7)
        self.prev_delta = torch.zeros(N, 20, device=dev)        # 직전 step 의 행동 변화 a_{t−1} − a_{t−2}
        self.ep_act_acc = torch.zeros(N, device=dev)
        self.ep_act_rate = torch.zeros(N, device=dev)           # 에피소드 합 (지표)
        self.ep_qd = torch.zeros(N, device=dev)                 # 에피소드 손 관절 속도 |qd| 평균의 합 [rad/s]
        self.substep = 0
        self.heat_acc = torch.zeros(N, device=dev)              # 정책 step 동안 mean (τ/τ_ref)² 의 평균
        self.t4abs_acc = torch.zeros(N, 16, device=dev)         # 12-18 P4Ht2: 정책 step 동안 4지 (검지~소지) 관절별 |τ|/τ_ref 평균
        self.peak4_M = torch.zeros(N, device=dev)               # 12-18 P4Ht2: 에피소드 지금까지 max_j t4abs_acc (피크 벌점 기준)
        self.heat3_acc = torch.zeros(N, device=dev)             # 같은 것, 중지·약지·소지 12 관절만 (지표)
        self.ep_heat3 = torch.zeros(N, device=dev)
        self.ep_inhand = torch.zeros(N, device=dev)             # 에피소드 손 안 피펫 각속도 합 [rad/s] (들기 뒤)
        self.ep_hold_steps = torch.zeros(N, device=dev)
        self.inhand_p = torch.zeros(N, 3, device=dev)           # 직전 정책 step 의 피펫 자세 (손바닥 좌표)
        self.inhand_q = torch.zeros(N, 4, device=dev)
        self.inhand_q[:, 3] = 1.0
        self.inhand_w, self.inhand_v, self.inhand_on = (torch.zeros(N, device=dev) for _ in range(3))   # 이번 step 의 손 안 각속도·속도, 들기 뒤인가
        self.spread_acc = torch.zeros(N, device=dev)
        self.spread3_acc = torch.zeros(N, device=dev)
        self.ep_spread3 = torch.zeros(N, device=dev)              # 에피소드 합 (지표 task/spread3)
        self.tau_abs_acc = torch.zeros(N, device=dev)
        self.force_over = torch.zeros(N, device=dev)            # 8 N 초과 지속 시간 [s]
        self.z0 = torch.zeros(N, device=dev)
        # 딸깍 상태
        self.click_goal0 = torch.zeros(N, 20, device=dev)
        self.click_rel_p0 = torch.zeros(N, 3, device=dev)
        self.click_rel_q0 = torch.zeros(N, 4, device=dev)
        self.click_btn0 = torch.zeros(N, device=dev)
        self.click_k = torch.zeros(N, dtype=torch.long, device=dev)      # 딸깍 시작 뒤 물리 step 수
        self.click_hold = torch.zeros(N, dtype=torch.long, device=dev)   # 성공 조건이 연속으로 맞은 물리 step 수 (hold_s)
        self.hold_max = torch.zeros(N, dtype=torch.long, device=dev)
        # 도메인 랜덤화 (env_cfg dr_*): env 마다 reset 때 뽑은 값 (평가 구간 나누기에 씀)
        self.dr = {k: torch.zeros(N, device=dev) for k in ("dx", "dy", "dz", "yaw_deg")}
        self.dr.update({k: torch.ones(N, device=dev) for k in ("btn_k", "hand_kp", "current")})
        self.dr["delay"] = torch.zeros(N, dtype=torch.long, device=dev)
        self.obs_hist = None                                             # actor 관측 지연용 (dr_obs_delay + 1, N, D)
        self.hist = torch.zeros(N, cfg.hist_len, 40, device=dev)         # RMA 관절 이력 (_hist_update)
        self.success = torch.zeros(N, dtype=torch.bool, device=dev)
        self.success_deg = torch.full((N,), float("nan"), device=dev)
        self.btn_max = torch.zeros(N, device=dev)
        self.fail_reason = torch.zeros(N, dtype=torch.long, device=dev)  # 0 없음 1 낙하 2 기울기 3 힘
        # 에피소드 기록 (extras["log"])
        self.ep_heat = torch.zeros(N, device=dev)
        self.ep_t2_j = torch.zeros(N, 20, device=dev)                   # 12-17 P4Hs: 관절별 (τ/τ_ref)² 의 정책 step 평균 합 (효율 보너스 H)
        self.ep_cur = torch.zeros(N, device=dev)
        self.ep_steps = torch.zeros(N, device=dev)
        self.prev_warp = torch.zeros(N, device=dev)                     # 직전 빨리 감기 행동 (관측)
        self.ep_warp = torch.zeros(N, device=dev)
        self.relax_done = torch.zeros(N, dtype=torch.bool, device=dev)
        self.push_off = torch.zeros(N, 20, device=dev)                  # 넘겨 밀기: 관절별로 목표에 더한 양 [rad]
        self.push_last = torch.zeros(N, 20, device=dev)                 # 마지막으로 '움직였다' 고 본 때의 관절각
        self.push_cnt = torch.zeros(N, dtype=torch.long, device=dev)    # 그 뒤로 안 움직인 정책 step 수
        self.deg_per_rad = deg_per_rad
        self.k_before = torch.zeros(N, dtype=torch.long, device=dev)
        self.ep_tau_sum = torch.zeros(N, device=dev)                    # 에피소드 Σ|τ| dt [N·m·s] (손 20 관절, 전 구간)
        self.ep_tau_peak = torch.zeros(N, 20, device=dev)               # 에피소드 관절별 |τ| 최대 [N·m]
        self.ep_tau_j = torch.zeros(N, 20, device=dev)                  # 에피소드 관절별 Σ|τ| dt [N·m·s]
        # 12-18 P4Hc 지표: 4지 (검지~소지) Σ|τ| 를 '누르는 중 (버튼 >= 1 mm)' 과 나머지로 나눠 쌓음 + 4지 토크 변화량 Σ|Δτ|
        self.ep_t4_press = torch.zeros(N, device=dev); self.ep_t4_rest = torch.zeros(N, device=dev)
        self.ep_n_press = torch.zeros(N, device=dev); self.ep_n_rest = torch.zeros(N, device=dev)
        self.ep_dt4 = torch.zeros(N, device=dev); self.prev_t4 = torch.zeros(N, 16, device=dev)
        self.ep_force_max = torch.zeros(N, device=dev)                  # 에피소드 손가락 피펫 접촉력 최대 [N]
        self.ep_app_force = torch.zeros(N, device=dev)                  # 내려오는 동안 손가락 피펫 접촉력 최대 [N]
        # 딸깍 진단 (2026-11-21): 버튼이 기준 깊이 이상인 동안의 밀림 최대 [mm, deg], 3지 접촉 수 최소, 눌린 시간 [물리 step]
        self.ck_slip_mm = torch.zeros(N, device=dev)
        self.ck_slip_deg = torch.zeros(N, device=dev)
        self.ck_n3_min = torch.full((N,), 3.0, device=dev)
        self.ck_press_steps = torch.zeros(N, device=dev)
        self.ck_now_slip = torch.zeros(N, device=dev)                   # 지금 밀림 (mm / 기준 + deg / 기준) / 2, 보상 R5 용
        self.ck_now_ok = torch.zeros(N, device=dev)                     # 지금 성공 조건이 다 맞나 (0/1)
        # 손 안 6DoF 정답값 (H 계열, 2026-11-26): env_cfg pose_target_p [m] / pose_target_q (xyzw, 손바닥 좌표). 없으면 오차는 nan, pose_on 0
        self.has_pose_target = cfg.pose_target_p is not None
        self.pose_tp = torch.tensor(cfg.pose_target_p or (0.0, 0.0, 0.0), dtype=torch.float32, device=dev)
        self.pose_tq = torch.tensor(cfg.pose_target_q or (0.0, 0.0, 0.0, 1.0), dtype=torch.float32, device=dev)
        if getattr(cfg, "pose_from_start", False):                     # P4 (2026-12-08): 정답 = env 마다 에피소드 시작 뒤 첫 step 의 손 안 피펫 자세 (파지 유지, 재파지 아님)
            self.pose_tp = self.pose_tp.expand(N, 3).clone()
            self.pose_tq = self.pose_tq.expand(N, 4).clone()
            self.pose_need = torch.ones(N, dtype=torch.bool, device=dev)
        self.pose_k0 = int(round((cfg.t_approach_s + cfg.pose_from_s) / self.step_dt))   # 이 정책 step 부터 오차를 보상·지표에 넣는다
        self.pose_err_mm = torch.full((N,), float("nan"), device=dev)
        self.pose_err_deg = torch.full((N,), float("nan"), device=dev)
        self.pose_on = torch.zeros(N, device=dev)
        self.ep_pose_mm, self.ep_pose_deg, self.ep_pose_in, self.ep_pose_n = (torch.zeros(N, device=dev) for _ in range(4))
        self.ck_pose_mm, self.ck_pose_deg, self.ck_pose_in, self.ck_pose_n = (torch.zeros(N, device=dev) for _ in range(4))   # 딸깍 구간: 최대 오차, 범위 안 step 수
        # 엄지·검지 동작 다양화 (env_cfg ti_var, H1HoldVar): reset 때 env 마다 뽑는다
        self.ti_off = torch.zeros(N, 8, device=dev)                     # 고정 오프셋 [rad]
        self.ti_spd = torch.ones(N, device=dev)                         # 누르기 속도 배율
        self.ti_amp = torch.zeros(N, 8, device=dev)                     # 꼼지락 진폭 [rad]
        self.ti_hz = torch.ones(N, 1, device=dev)
        self.ti_ph = torch.zeros(N, 8, device=dev)
        self.ep_rew = {}                                                # 보상 항목별 에피소드 합 (wandb reward/*)
        self.force_finger = torch.zeros(N, dtype=torch.long, device=dev) # 힘 초과로 끝났을 때 그 손가락 (0 엄지 .. 4 소지)

    # ---------- 준비 ----------
    def _setup_scene(self):
        # 장면 (로봇·피펫·거치대·접촉 센서) 은 cfg.scene 으로 만들어졌다. 중첩 link 에 접촉 리포트를 붙인다 (scene_cfg 주석)
        enable_contact_reports()
        if LAB.get("self_collision"):
            filter_hand_self_pairs()                                     # 자기 충돌을 켤 때 닿지 않는 쌍 끄기

    def _arm_path(self):
        """팔 경로 (물리 step 마다 IK). 수직 피펫 기준 demo_1 approach 를 기운 피펫에 맞춰 돌린 자세 (layout.grasp_tilt) 에서:
        내려오기 = 피펫 축 방향으로 approach_dz_m 위에서 approach 까지 (자세 고정. 옆으로 approach_side_m 떨어져 내려온 뒤 옆으로 붙는 두 단계),
        들기 = 먼저 피펫 축 방향으로 lift_axis_m 을 뽑고 (거치대 홈에서 빠질 때까지 자세 고정), 그다음 demo_1 lifting (수직) 으로 직선 + slerp.
        fork 거치대 (기울기 없음, lift_axis_m 무시) 면 예전과 같다: approach -> lifting 직선."""
        q_app = approach_state()
        q = np.array([q_app[n] for n in ARM_DOFS])
        rt, _ = grasp_tilt(self.demo)
        tilted = rt.magnitude() > 1e-6
        axis = rt.apply([0.0, 0.0, 1.0])
        pa, ra = tilt_pose(*tcp_to_flange_world(*self.demo.tcp_base("approach")), self.demo)   # flange world
        pl, rl = tcp_to_flange_world(*self.demo.tcp_base("lifting"))
        pa = pa + axis * self.cfg.grasp_axis_m                           # 쥐는 높이 보정 (피펫 축 방향). 음수 = 손이 더 아래 = 거치대를 그만큼 높인 것과 같다
        if tilted or self.cfg.grasp_axis_m:
            q, ep, _ = ik_world(pa, ra, q, iters=200)
            assert ep < 1e-3, "기운 approach IK 실패"
        out = []
        if self.n_app:
            qd, path = q.copy(), {}
            for k in range(1, self.n_app + 1):
                off = approach_offset(1.0 - k / self.n_app, self.cfg.approach_dz_m, self.cfg.approach_side_m, self.cfg.approach_side_frac, self.demo)
                qd, ep, _ = ik_world(pa + off, ra, qd, iters=50)
                assert ep < 1e-3, "내려오기 IK 실패"
                path[k] = qd.copy()
            out = [path[k] for k in range(self.n_app, 0, -1)]            # 물리 step 0 = 맨 위, n_app - 1 = approach 바로 위
        out.append(q.copy())
        n_ax = int(round(self.n_lift * self.cfg.lift_axis_frac)) if tilted else 0
        pb = pa + axis * (self.cfg.lift_axis_m if tilted else 0.0)
        sl = Slerp([0.0, 1.0], R.concatenate([ra, rl]))
        for k in range(1, self.n_lift + 1):
            if k <= n_ax:
                pw, rw = pa + (pb - pa) * smooth(k / n_ax), ra
            else:
                s = smooth((k - n_ax) / (self.n_lift - n_ax))
                pw, rw = pb + (pl - pb) * s, sl(s)
            q, ep, _ = ik_world(pw, rw, q, iters=50)
            assert ep < 1e-3, "lifting IK 실패"
            out.append(q.copy())
        return torch.tensor(np.array(out), dtype=torch.float32, device=self.device)

    def _pose(self, name, opt):
        q = self.demo.hand_rad(name).copy()
        if "thumb" in opt:
            q[:4] = self.demo.hand_rad(opt["thumb"])[:4]
        if "three" in opt:                                               # 중지·약지·소지 12 관절만 이 자세로 (H 계열)
            q[8:20] = self.demo.hand_rad(opt["three"])[8:20]
        if "ti" in opt:                                                  # 엄지·검지 8 관절만 이 자세로 (H 계열: 3지는 쥔 채 엄지·검지만 뗀다)
            q[:8] = self.demo.hand_rad(opt["ti"])[:8]
        if "bend3" in opt:
            q[THREE_J] += math.radians(opt["bend3"])
        return np.clip(q, self.demo.lower, self.demo.upper)

    def _reference(self):
        ta = self.cfg.t_approach_s                                       # 내려오는 동안은 첫 자세 (ready) 그대로
        # "relax" (규칙 기반 동작의 '고쳐 잡기', motion_sequence_core.py): 자세 표에 없는 동작 - 엄지는 그대로, 네 손가락 16 관절을
        # 그 순간의 실제 자세에서 relax_deg 만큼 줄인다. 참조 표에는 앞 자세를 그대로 두고, env 마다 잰 차이 (ref_delta) 를 relax_w 로 섞는다
        names, poses = [n for _, n, _ in self.cfg.reference], []
        for _, n, o in self.cfg.reference:
            poses.append(poses[-1] if n == "relax" else self._pose(n, o))
        times = [t + (ta if i else 0.0) for i, (t, _, _) in enumerate(self.cfg.reference)]
        keys = list(zip(times, poses))
        opts = [o for _, _, o in self.cfg.reference]
        if ta:
            keys.insert(1, (ta, keys[0][1]))
            names.insert(1, names[0])
            opts.insert(1, {})
        # 전류 상한 표 (mA): 키프레임 옵션 cur (전 관절), index_cur / thumb_cur (그 손가락만). 그 키프레임으로 가는 구간과 도착한 뒤에 적용. 없으면 hand_current_ma
        ma = torch.full((self.n_act + 1, 20), float(self.cfg.hand_current_ma), device=self.device)
        self.relax_w = torch.zeros(self.n_act + 1, device=self.device)
        self.relax_k0 = -1
        # "push_deg" (기준 모션의 hand.wait_arrive(push_deg=15), 2026-11-24): 그 키프레임에 도착한 뒤 다음 키프레임까지 (유지 구간) 멈춘 관절의 목표를 넘겨 민다.
        # push_w = 넘긴 양 (push_off, env 마다) 을 참조에 섞는 가중치: 유지 구간 1, 다음 자세로 가는 동안 0 으로
        self.push_w = torch.zeros(self.n_act + 1, device=self.device)
        self.push_k0 = self.push_k1 = -1
        self.push_goal = torch.zeros(20, device=self.device)
        self.has_ref_ma = any(("cur" in o or "index_cur" in o or "thumb_cur" in o) for o in opts)
        for j in range(1, len(keys)):
            ka, kb = int(round(keys[j - 1][0] / self.step_dt)), int(round(keys[j][0] / self.step_dt))
            kc = int(round(keys[j + 1][0] / self.step_dt)) if j + 1 < len(keys) else self.n_policy
            o = opts[j]
            row = torch.full((20,), float(o.get("cur", self.cfg.hand_current_ma)), device=self.device)
            if "thumb_cur" in o:
                row[0:4] = float(o["thumb_cur"])
            if "index_cur" in o:
                row[4:8] = float(o["index_cur"])
            ma[ka + 1:min(kb, self.n_act) + 1] = row
            if "push_deg" in o and j + 1 < len(keys):
                kd = int(round(keys[j + 2][0] / self.step_dt)) if j + 2 < len(keys) else self.n_policy
                self.push_k0, self.push_k1, self.push_cap_deg = kb, min(kc, self.n_act), float(o["push_deg"])
                self.push_goal = torch.tensor(np.asarray(keys[j][1]), dtype=torch.float32, device=self.device)
                self.push_w[kb:min(kc, self.n_act) + 1] = 1.0
                for k in range(kc + 1, min(kd, self.n_act) + 1):
                    self.push_w[k] = 1.0 - smooth((k - kc) / max(1, kd - kc))
            if names[j] == "relax":
                self.relax_k0 = ka
                for k in range(ka + 1, min(kb, self.n_act) + 1):
                    self.relax_w[k] = smooth((k - ka) / max(1, kb - ka))
                for k in range(kb + 1, min(kc, self.n_act) + 1):
                    self.relax_w[k] = 1.0 - smooth((k - kb) / max(1, kc - kb))
        self.ref_ma = ma
        out = []
        for k in range(self.n_act + 1):
            t = min(k, self.n_policy) * self.step_dt
            j = max(i for i, (tk, _) in enumerate(keys) if tk <= t + 1e-9) if t >= keys[0][0] else 0
            if j + 1 < len(keys):
                (ta, qa), (tb, qb) = keys[j], keys[j + 1]
                q = qa + (qb - qa) * smooth((t - ta) / max(1e-6, tb - ta))
            else:
                q = keys[-1][1]
            if k > self.n_policy:                                        # click_mode "policy": 참조 = 예전 스크립트 딸깍 (엄지 램프)
                q = q.copy()
                sc = min(1.0, (k - self.n_policy) * self.step_dt / self.click_cfg["click_time_s"])
                if self.cfg.click_ref_thumb:                             # 엄지 4 관절을 '눌린' 자세로 (R9: J3 하나로는 한계에 걸림)
                    nj = 20 if self.cfg.click_ref_all else 4             # click_ref_all: 실기 스크립트처럼 20 관절 모두 그 자세로 (push_tip 은 약지·소지 J3 도 10° 더 쥔다)
                    q[:nj] += (self.demo.hand_rad(self.cfg.click_ref_thumb)[:nj] - q[:nj]) * smooth(sc)
                else:
                    q[self.click_j] += math.radians(self.click_cfg["click_delta_deg"]) * sc * self.cfg.click_ref_scale
                q = np.clip(q, self.demo.lower, self.demo.upper)
            out.append(q)
        if self.ret_on and self.k_ret < len(out):                       # 12-21 P4HtR: 복귀 구간 참조 = 누르기 끝 참조 -> 누르기 시작 참조 (rdy_push_tip), ret_ramp_s 동안
            qa, qb = out[self.k_ret], out[self.n_policy]
            for k in range(self.k_ret + 1, len(out)):
                w = smooth(min(1.0, (k - self.k_ret) * self.step_dt / max(1e-6, self.cfg.ret_ramp_s)))
                out[k] = np.clip(qa + (qb - qa) * w, self.demo.lower, self.demo.upper)
        return torch.tensor(np.array(out), dtype=torch.float32, device=self.device)

    # ---------- 호스트 인터페이스 (click.py 함수용) ----------
    def body_pos(self, i):
        return self.robot.data.body_pos_w.torch[:, i] - self.scene.env_origins

    def body_quat(self, i):
        return self.robot.data.body_quat_w.torch[:, i]

    def index_hook_dist(self):
        """12-21 P4Ht4h: 검지 (Finger02 Link03~05 원점 중 가장 가까운 것) 와 피펫 catch 점 (쥘 때 검지를 거는 헤드 아랫면, sim_lab.yaml catch_m) 사이 거리 [m], (N,).
        catch_m 은 layout.pipette_home 의 틀: 피펫 world 회전 = Rz(yaw + off), catch 오프셋 = Rz(yaw) c -> 피펫 root 좌표 = Rz(-off) c (off = scene.yaml pipette_yaw_offset_deg)."""
        if not hasattr(self, "_hook_local"):
            from pipet_regrasp.demo import load_yaml
            from pipet_regrasp.pipette_variant import load as _variant
            c = _variant().get("catch_m", load_yaml("configs", "pipette.yaml")["hook_under_m"])
            off = math.radians(load_yaml("configs", "scene.yaml").get("pipette_yaw_offset_deg", 0.0))
            co, si = math.cos(-off), math.sin(-off)
            self._hook_local = torch.tensor([co * c[0] - si * c[1], si * c[0] + co * c[1], c[2]], device=self.device)
            bn = self.robot.body_names
            self._hook_links = [bn.index("rh_Finger02_Link0%d" % k) for k in (3, 4, 5)]
        p, q = self.pipette_pose()
        cw = p + quat_apply(q, self._hook_local.expand_as(p))
        return torch.stack([(self.body_pos(i) - cw).norm(dim=-1) for i in self._hook_links], -1).min(-1).values

    def pipette_pose(self):
        return self.pip.data.root_pos_w.torch - self.scene.env_origins, self.pip.data.root_quat_w.torch

    def button_pos(self):
        return self.pip.data.joint_pos.torch[:, self.pip_btn_idx]

    @property
    def hand_q(self):
        return self.robot.data.joint_pos.torch[:, self.hand_idx]

    def pip_contact(self):
        """손 body 별 피펫 접촉력 크기 (N, len(PIP_CONTACT_BODIES)) - 손가락끼리·거치대 접촉 제외 (scene_cfg pc_*)."""
        if not LAB.get("pip_contact", True):                             # 센서 끔 (속도 비교용): net 힘 (자기 접촉 포함)
            f = self.contact.data.net_forces_w.torch.norm(dim=-1)
            cb = self.contact.body_names
            return f[:, [cb.index(b) for b in PIP_CONTACT_BODIES]]
        return torch.stack([self.scene["pc_" + b].data.force_matrix_w.torch.sum(dim=2).norm(dim=-1)[:, 0]
                            for b in PIP_CONTACT_BODIES], dim=-1)

    def ejector_force(self):
        """손가락별 이젝터 (누르는 버튼, ejector_link = 필터 3 번째) 접촉력 합 (N, 5), 엄지..소지 (2026-12-01 H2t: 엄지로 누르기)."""
        f = torch.stack([self.scene["pc_" + b].data.force_matrix_w.torch[:, 0, 2].norm(dim=-1) for b in PIP_CONTACT_BODIES], dim=-1)
        return torch.stack([f[:, b].sum(dim=-1) for b in self.pc_finger], dim=-1)

    def thumb_press_gate(self):
        """(N,) 0/1: 엄지가 버튼을 h2_thumb_min_n 넘게 밀고 검지는 버튼에 안 닿음 (h2_thumb_only 일 때만 쓴다)."""
        ef = self.ejector_force()
        return (ef[:, 0] >= self.cfg.h2_thumb_min_n) & (ef[:, 1] < 0.5)

    def finger_force(self):
        """손가락별 피펫 접촉력 합 (N, 5), 엄지..소지."""
        f = self.pip_contact()
        return torch.stack([f[:, b].sum(dim=-1) for b in self.pc_finger], dim=-1)

    def tilt(self):
        _, q = self.pipette_pose()
        up = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(q.shape[0], 3))
        return torch.acos(up[:, 2].clamp(-1.0, 1.0))

    # ---------- 단계 ----------
    def _phase_step(self):
        return self.episode_length_buf                          # 이번 정책 step 의 번호 (0 부터)

    def set_friction(self, pad=None, link=None, pipette=None):
        """부위별 마찰 계수 (static = dynamic). 값은 숫자 또는 env 마다 다른 (N,) 텐서, None 은 그대로. 손: 촉각 패드 / 나머지 link, 피펫: 전체."""
        import warp as wp

        def n_shapes(asset):
            return [asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in asset.root_view.link_paths[0]]

        def val(v):
            return v.detach().cpu().float()[:, None] if torch.is_tensor(v) else float(v)

        ids = wp.from_torch(torch.arange(self.num_envs, dtype=torch.int32), dtype=wp.int32)
        if pad is not None or link is not None:
            m = wp.to_torch(self.robot.root_view.get_material_properties()).clone()
            pads, a = set(TACTILE18), 0
            for name, k in zip(self.robot.body_names, n_shapes(self.robot)):
                mu = pad if name in pads else (link if name.startswith("rh_") else None)
                if mu is not None and k:
                    m[:, a:a + k, 0] = val(mu)
                    m[:, a:a + k, 1] = val(mu)
                a += k
            assert a == m.shape[1], "손 shape 수가 안 맞는다 (%d != %d)" % (a, m.shape[1])
            self.robot.root_view.set_material_properties(wp.from_torch(m, dtype=wp.float32), ids)
        if pipette is not None:
            m = wp.to_torch(self.pip.root_view.get_material_properties()).clone()
            m[:, :, 0] = val(pipette)
            m[:, :, 1] = val(pipette)
            self.pip.root_view.set_material_properties(wp.from_torch(m, dtype=wp.float32), ids)

    def _k0(self) -> int:
        """정책이 움직이기 시작하는 정책 step. 그 전에는 행동을 0 으로 보고 (= 기준 동작 그대로) 진행도·직전 행동도 여기서부터 센다.
        기본: 쥐기 시작 (내려오기 끝). policy_from_lift: 들기가 끝난 뒤 (2026-11-24 사용자: 접근·들기는 규칙 기반, 그 뒤 누르기까지만 학습)."""
        if self.cfg.policy_from_lift:
            return (self.n_close + self.n_lift) // self.cfg.decimation
        return self.n_app // self.cfg.decimation if (self.n_app and not self.cfg.approach_free) else 0

    def tact_force_conservative(self):
        """보수적 촉각 힘 (N, 18): 피펫 접촉이 패드 중앙 (정규화 반지름 < tact_r_frac) 이고 법선이 패드 법선 tact_cone_deg 안이면 그 수직 성분, 아니면 0.
        중앙 근처 (tact_r_frac ~ tact_near_frac) 는 확률 tact_near_p 로 넣는다 (실기에서만 켜지는 경우 대비). 접촉점 = 필터 몸체별 평균을 힘으로 가중."""
        from isaaclab.utils.math import quat_apply_inverse
        c = self.cfg
        fm = torch.stack([s.data.force_matrix_w.torch[:, 0] for s in self._pc_tact], 1)      # (N, 18, M, 3)
        cp = torch.stack([s.data.contact_pos_w.torch[:, 0] for s in self._pc_tact], 1)       # (N, 18, M, 3), 없으면 nan
        bp = torch.stack([s.data.pos_w.torch[:, 0] for s in self._pc_tact], 1)               # (N, 18, 3)
        bq = torch.stack([s.data.quat_w.torch[:, 0] for s in self._pc_tact], 1)              # (N, 18, 4)
        w = fm.norm(dim=-1)
        ws = w.sum(-1)
        pw = (torch.nan_to_num(cp) * w[..., None]).sum(2) / ws[..., None].clamp(min=1e-9)
        n, k = bp.shape[:2]
        pl = quat_apply_inverse(bq.reshape(-1, 4), (pw - bp).reshape(-1, 3)).reshape(n, k, 3) - self._pad_c
        fl = quat_apply_inverse(bq.reshape(-1, 4), fm.sum(2).reshape(-1, 3)).reshape(n, k, 3)
        ar = torch.arange(k, device=self.device)
        rho = torch.sqrt((pl[:, ar, self._pad_u] / self._pad_h[:, 0]).square() + (pl[:, ar, self._pad_v] / self._pad_h[:, 1]).square())
        fn = (fl * self._pad_n).sum(-1)
        cos = fn / fl.norm(dim=-1).clamp(min=1e-9)
        near = (rho >= c.tact_r_frac) & (rho < c.tact_near_frac) & (torch.rand_like(rho) < c.tact_near_p)
        ok = (ws > 1e-6) & torch.isfinite(rho) & ((rho < c.tact_r_frac) | near) & (cos > self._pad_cos)
        return torch.where(ok, fn.clamp(min=0.0), torch.zeros_like(fn))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        a = actions.clamp(-1.0, 1.0)
        if self.cfg.warp_max > 0:
            # 빨리 감기 (2026-11-24 사용자: 들어 올린 뒤 최대한 빨리 누르는 것이 목표 - 기준 동작의 중간 절차를 다 따라가지 않아도 되게).
            # 행동 21 번째 w (0 이하 = 기준 속도) 만큼 이번 step 에 참조 동작의 시각을 round(w x warp_max) step 더 넘긴다 (들기가 끝난 뒤 ~ 딸깍 전).
            # 에피소드 시각 (episode_length_buf) 자체를 넘기므로 참조 자세·전류·진행도·딸깍 시작이 모두 같이 당겨진다. 행동 0 이면 기준 동작 그대로
            n_a = 12 if (self.cfg.act_three_only and a.shape[1] < 20) else (16 if (self.cfg.act_four_only and a.shape[1] < 20) else 20)      # 3지만이면 행동 12 (+ 빨리 감기 1)
            w = a[:, n_a] if a.shape[1] > n_a else torch.zeros_like(a[:, 0])
            a = a[:, :n_a]
            kk = self.episode_length_buf
            in_hold = (kk * self.cfg.decimation >= self.n_close + self.n_lift) & (kk < self.n_policy)
            extra = torch.round(w.clamp(min=0.0) * self.cfg.warp_max).long()
            self.k_before = kk.clone()
            self.episode_length_buf[:] = torch.where(in_hold, (kk + extra).clamp(max=self.n_policy), kk)
            self.prev_warp = torch.where(in_hold, w, torch.zeros_like(w))
            self.ep_warp += (self.episode_length_buf - self.k_before).float()
        if self.cfg.act_three_only and a.shape[1] == 12:                 # O2: 행동 12 개 = 중지·약지·소지 관절 (손 관절 8-19). 20 개가 들어오면 (행동 0 시험 스크립트) 그대로
            a = torch.cat([torch.zeros_like(a[:, :8]), a], dim=-1)
        if self.cfg.act_four_only and a.shape[1] == 16:                  # P4: 행동 16 개 = 검지~소지 (손 관절 4-19)
            a = torch.cat([torch.zeros_like(a[:, :4]), a], dim=-1)
        if self.cfg.policy_fingers == "four" and not self.cfg.pt_pit:    # P4 (2026-12-08): 엄지만 기준 동작 (규칙 누르기) 그대로. P4R 은 고정 πT 가 엄지
            a = a.clone()
            a[:, :4] = 0.0
        if self.cfg.policy_fingers == "three":                           # O 계열: 엄지·검지는 티칭 동작 (참조) 그대로
            a = a.clone()
            a[:, :8] = 0.0
        if os.environ.get("INDEX_RULE") == "1" or getattr(self.cfg, "index_rule", False):   # cfg.index_rule (12-22 P4Ht3cI) = 학습 때부터                          # 12-22 평가 전용 (실기 검지 밀기): 검지 4 관절 행동 0 = 검지 목표가 시작 (규칙 rdy_push_tip) 그대로. 실행기 --index-rule 과 같음
            a = a.clone()
            a[:, 4:8] = 0.0
        k = self._phase_step()
        in_policy = k < self.n_act
        # 내려오는 동안 (approach_free False) 은 정책 행동을 0 으로 본다 = 정책 에피소드는 쥐기 시작부터 (실기: 내려온 뒤 정책을 켠다).
        # 직전 행동·저역 통과·변화율도 쥐기 시작을 첫 step 으로 센다 -> 내려오기가 없던 때 (T12 까지) 의 관측과 같다
        k0 = self._k0()
        if k0:
            a = torch.where((k < k0)[:, None], torch.zeros_like(a), a)
        # 부드러움 (2026-11-21 사용자: 영상의 손 떨림이 심함). 행동 변화율 = mean (a_t − a_{t−1})² -> 벌점·지표. 그리고 저역 통과:
        # 실제로 쓰는 행동 = ema x a + (1 − ema) x 직전에 쓴 행동 (에피소드 첫 step 은 그대로)
        first = (k <= k0)[:, None]
        na = self.act_sl                                                 # 정책이 움직이는 관절 (3지만이면 8-19) 로만 평균
        self.act_rate = torch.where(first[:, 0] | ~in_policy, torch.zeros_like(a[:, 0]), (a - self.prev_action)[:, na].square().mean(-1))
        # 2 차 차분 = mean (a_t − 2 a_{t−1} + a_{t−2})²: 한 방향으로 꾸준히 움직이는 것은 0, 왔다 갔다 하면 커진다 (R7). 첫 두 step 은 0
        delta = torch.where(first | ~in_policy[:, None], torch.zeros_like(a), a - self.prev_action)
        self.act_acc = torch.where((k <= k0 + 1) | ~in_policy, torch.zeros_like(a[:, 0]), (delta - self.prev_delta)[:, na].square().mean(-1))
        self.prev_delta = delta
        raw = a
        if self.cfg.action_ema < 1.0:
            a = torch.where(first, a, self.cfg.action_ema * a + (1.0 - self.cfg.action_ema) * self.act_used)
        self.act_used = torch.where(in_policy[:, None], a, self.act_used)
        if self.cfg.action_mode == "residual":
            ref = self.ref[(k + 1).clamp(max=self.n_act)]
            if self.relax_k0 >= 0:                                       # 고쳐 잡기: relax 가 시작하는 step 에 실제 자세를 재서 네 손가락을 relax_deg 만큼 푼다
                cap = (k >= self.relax_k0) & ~self.relax_done              # 빨리 감기로 그 step 을 건너뛰어도 지나는 순간 잰다
                self.relax_done |= cap
                if bool(cap.any()):
                    dlt = self.hand_q - self.relax_rad - self.ref[self.relax_k0]
                    if not self.cfg.relax_thumb_actual:                  # 예전 (R10·R11): 엄지는 참조 자세 그대로. 실기 스크립트는 엄지 목표 = 그 순간의 실제 자세 (미는 힘이 풀린다)
                        dlt[:, :4] = 0.0
                    self.ref_delta = torch.where(cap[:, None], dlt, self.ref_delta)
                ref = ref + self.relax_w[(k + 1).clamp(max=self.n_act)][:, None] * self.ref_delta
            if self.push_k0 >= 0:                                        # 넘겨 밀기 (motion_sequence_full.V6Hand.wait_arrive 의 push_deg 와 같은 규칙)
                self._push_update(k)
                ref = ref + self.push_w[(k + 1).clamp(max=self.n_act)][:, None] * self.push_off
            if self.cfg.ti_var:
                ref = self._ti_vary(k + 1, ref)
            sp3 = getattr(self.cfg, "start_push3_deg", 0.0)              # P4H_c (12-11): 실기 wait_arrive push_deg 흉내. 첫 step 에 3지 중 목표에서 3° 넘게 막힌 관절의 목표를 sp3 만큼 더 넘김
            if sp3 > 0:
                if not hasattr(self, "p3_off"):
                    self.p3_off = torch.zeros(self.num_envs, 20, device=self.device)
                    self.p3_need = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                f0 = self.p3_need.clone()                                # reset 뒤 첫 step (저장본 시작이라 k0 와 시각이 안 맞아 플래그로)
                self.p3_need[:] = False
                if bool(f0.any()):
                    err = ref - self.hand_q
                    off = torch.where(err.abs() >= math.radians(3.0), torch.sign(err) * math.radians(sp3), torch.zeros_like(err))
                    off[:, :8] = 0.0
                    self.p3_off = torch.where(f0[:, None], off, self.p3_off)
                ref = ref + self.p3_off
            rmax = torch.where(k + 1 > self.n_policy, self.cfg.residual_max_click_rad, self.cfg.residual_max_rad)[:, None]
            if self.cfg.policy_from_lift:                                # 들기가 끝날 때까지는 참조 (규칙 기반 동작) 그대로
                rmax = torch.where(k + 1 <= k0, 0.0, 1.0)[:, None] * rmax
            elif self.n_app and not self.cfg.approach_free:             # 내려오는 동안은 참조 (ready) 그대로
                rmax = torch.where((k + 1) * self.cfg.decimation <= self.n_app, 0.0, 1.0)[:, None] * rmax
            if self.cfg.residual_index_scale != 1.0 or self.cfg.residual_thumb_scale != 1.0:
                rmax = rmax * self._rscale
            tgt = ref + a * rmax
        else:
            tgt = self.hand_target + a * self.cfg.delta_max_rad
        fj = getattr(self.cfg, "free_joints", ())                         # P4H (2026-12-10): 이 손 관절들은 참조 없이 자유 (목표 += a x free_delta_rad), 나머지는 위 residual
        if fj:
            if not hasattr(self, "_free_mask"):
                self._free_mask = torch.zeros(1, 20, dtype=torch.bool, device=self.device)
                self._free_mask[0, list(fj)] = True
            tgt = torch.where(self._free_mask, self.hand_target + a * self.cfg.free_delta_rad, tgt)
        p4 = getattr(self.cfg, "thumb_rule_push4", None)                 # P4H_rr (12-16): 엄지 4 관절 = 규칙 push_tip (딸깍 구간부터 step 당 최대 free_delta 로 다가감) + 정책 보정 ± thumb_res_rad
        if p4 is not None:
            if not hasattr(self, "_thumb_base"):
                self._thumb_base = self.hand_target[:, :4].clone()
                self._push4 = torch.tensor(p4, device=self.device)
            self._thumb_base = torch.where(first, self.hand_target[:, :4], self._thumb_base)   # 에피소드 첫 step: 시작 쥐기의 엄지 목표
            fd = self.cfg.free_delta_rad
            g4 = self._push4
            if self.ret_on:                                              # 12-21 P4HtR: 복귀 구간에는 엄지 기준이 시작 목표 (rdy_push_tip) 로 돌아간다
                if not hasattr(self, "ret_q0"):
                    self.ret_q0 = self.hand_target.clone()
                g4 = torch.where((k + 1 > self.k_ret)[:, None], self.ret_q0[:, :4], self._push4.expand_as(self._thumb_base))
            step = (g4 - self._thumb_base).clamp(-fd, fd)
            self._thumb_base = torch.where((k + 1 > self.n_policy)[:, None], self._thumb_base + step, self._thumb_base)
            tgt = tgt.clone()
            tgt[:, :4] = self._thumb_base + a[:, :4] * self.cfg.thumb_res_rad
            to = getattr(self, "thumb_offset_override", None)            # 12-18 전수 탐색: (보정 (N,4) rad, 쓸 env mask (N,)) -> 그 env 는 엄지 = 규칙 + 고정 보정 (정책 엄지 무시). 기본 None
            if to is not None:
                tgt[:, :4] = torch.where(to[1][:, None], self._thumb_base + to[0], tgt[:, :4])
        tgt = torch.max(torch.min(tgt, self.upper), self.lower)
        if self.ret_on and getattr(self.cfg, "ret_rule", False):        # 12-21 P4Ht3cR3: 복귀 구간 손 목표 = 규칙 (정책 행동 무시). 누르기 끝 목표 -> 시작 목표 (rdy_push_tip), ret_ramp_s 동안
            if not hasattr(self, "ret_q0"):
                self.ret_q0 = self.hand_target.clone()
            if not hasattr(self, "ret_qa"):
                self.ret_qa = self.hand_target.clone()
            self.ret_qa = torch.where((k == self.k_ret)[:, None], self.hand_target, self.ret_qa)
            w = ((k + 1 - self.k_ret).float() * self.step_dt / max(1e-6, self.cfg.ret_ramp_s)).clamp(0.0, 1.0)
            w = w ** 3 * (10.0 - 15.0 * w + 6.0 * w * w)
            tgt = torch.where((k + 1 > self.k_ret)[:, None], self.ret_qa + (self.ret_q0 - self.ret_qa) * w[:, None], tgt)
        if getattr(self, "tail_on", False):                              # 12-22 깔때기 측정: 복귀 끝 뒤 = 규칙 뒷부분 (시작 목표 ret_q0 -> tail_seq)
            kt = k + 1 - self.k_tail
            j = (kt - 1).clamp(min=0, max=self.tail_ref.shape[0] - 1)
            tq = self.ret_q0 + (self.tail_ref[j] - self.ret_q0) * self.tail_w[j][:, None]
            tgt = torch.where((kt > 0)[:, None], torch.max(torch.min(tq, self.upper), self.lower), tgt)
        self.hand_target = torch.where(in_policy[:, None], tgt, self.hand_target)
        self.prev_action = torch.where(in_policy[:, None], raw, self.prev_action)   # 관측에 들어가는 직전 행동 = 정책이 낸 값
        if self.has_ref_ma:                                              # 단계별 전류 상한 (규칙 기반 동작: 검지 800 mA 로 밀어 올리기, 400 mA 로 쥐기)
            row = self.ref_ma[(k + 1).clamp(max=self.n_act)] * self.dr["current"][:, None]
            self.goal_ma = torch.where((k < self.n_policy)[:, None], row, self.goal_ma)
        # 딸깍 시작 (정책 구간이 막 끝난 env)
        start = k == self.n_policy
        if bool(start.any()):
            self._click_begin(start)
        if self.ret_on:                                                  # 12-21 P4HtR: 복귀 구간 엄지 전류 = 손 기본 (300 mA)
            back = k + 1 > self.k_ret
            if bool(back.any()):
                ma = self.goal_ma.clone()
                ma[:, :4] = float(self.cfg.hand_current_ma) * self.dr["current"][:, None]
                self.goal_ma = torch.where(back[:, None], ma, self.goal_ma)
        if getattr(self, "tail_on", False):                              # 12-22 깔때기 측정: 뒷부분 전류 = 손 기본 (demo_1 의 regrasp 자세는 cur 지정 없음)
            tl = k + 1 > self.k_tail
            if bool(tl.any()):
                self.goal_ma = torch.where(tl[:, None], float(self.cfg.hand_current_ma) * self.dr["current"][:, None].expand_as(self.goal_ma), self.goal_ma)
        self.substep = 0
        self.heat_acc.zero_()
        self.t4abs_acc.zero_()
        self.heat3_acc.zero_()
        self.spread_acc.zero_()
        self.spread3_acc.zero_()
        self.tau_abs_acc.zero_()

    def _ti_vary(self, kk, ref):
        """엄지·검지 8 관절의 참조를 env 마다 바꾼다 (pose 구간). 누르기는 참조 표의 시각을 속도 배율로 늘이고 줄여 읽고,
        고정 오프셋 (0.5 초 램프) 을 더하고, 기다리는 동안 (딸깍 전) 사인 꼼지락을 더한다."""
        ref = ref.clone()
        n_pol, dt = self.n_policy, self.step_dt
        ck = kk > n_pol
        idx = (n_pol + ((kk - n_pol).float() * self.ti_spd).round().long()).clamp(min=0, max=self.n_act)
        ref[:, :8] = torch.where(ck[:, None], self.ref[idx][:, :8], ref[:, :8])
        t = (kk - self.pose_k0).float() * dt
        on = (kk >= self.pose_k0).float()
        w = (t / 0.5).clamp(0.0, 1.0) * on
        wait = on * (~ck).float()
        wig = self.ti_amp * torch.sin(2.0 * math.pi * self.ti_hz * t[:, None] + self.ti_ph)
        ref[:, :8] = ref[:, :8] + w[:, None] * self.ti_off + (w * wait)[:, None] * wig
        return ref

    def _push_update(self, k):
        """유지 구간 (push_k0 .. push_k1) 에서: 손이 0.3° 넘게 움직이지 않은 채 0.3 초 (6 step) 가 지나면, 목표에서 tol (3°) 넘게 떨어진 관절의
        '보내는 목표' 를 모자란 쪽으로 1.5° 씩 더 넘긴다 (관절별 최대 ±push_deg). 도착 판정은 원래 목표 기준. 모두 손 deg 단위로 센다."""
        c = self.cfg
        win = (k >= self.push_k0) & (k <= self.push_k1)
        if not bool(win.any()):
            return
        qd = self.hand_q * self.deg_per_rad
        first = win & (k == self.push_k0)
        moved = ((qd - self.push_last * self.deg_per_rad).abs() > c.push_move_deg).any(-1) | first
        self.push_last = torch.where((win & moved)[:, None], self.hand_q, self.push_last)
        self.push_cnt = torch.where(win & moved, torch.zeros_like(self.push_cnt), self.push_cnt + win.long())
        fire = win & (self.push_cnt >= c.push_stall_steps)
        if bool(fire.any()):
            err = self.push_goal * self.deg_per_rad - qd                 # 목표 - 실제 [deg]
            stuck = fire[:, None] & (err.abs() >= c.push_tol_deg)
            off = (self.push_off * self.deg_per_rad + torch.sign(err) * c.push_step_deg).clamp(-self.push_cap_deg, self.push_cap_deg)
            self.push_off = torch.where(stuck, off / self.deg_per_rad, self.push_off)
            self.push_cnt = torch.where(fire, torch.zeros_like(self.push_cnt), self.push_cnt)

    def _click_begin(self, m):
        self.click_goal0[m] = self.hand_target[m]
        p, q = pipette_in_palm(self)
        self.click_rel_p0[m], self.click_rel_q0[m] = p[m], q[m]
        if getattr(self, "onset_set", None) is not None:                 # P4H_d3 (12-12): 대기 구간에 누르기 시작했으면 밀림 기준 = 누르기 시작 순간 자세
            mo = m & self.onset_set
            self.click_rel_p0[mo], self.click_rel_q0[mo] = self.onset_p0[mo], self.onset_q0[mo]
        btn = self.button_pos()[:, self.press_idx]
        self.click_btn0[m] = btn[m]
        self.btn_max[m] = btn[m]
        self.click_k[m] = 0
        self.click_hold[m] = 0
        ma = self.goal_ma[m]
        ma[:, THUMB_ALL] = float(self.click_cfg["thumb_current_ma"])
        self.goal_ma[m] = ma

    def _apply_action(self) -> None:
        k_phys = self._phase_step() * self.cfg.decimation + self.substep
        # 팔
        # 팔 경로 번호: 내려오기 (0 .. n_app) -> 닫는 동안 approach 정지 -> 들기
        i = torch.where(k_phys < self.n_app, k_phys, self.n_app + (k_phys - self.n_close).clamp(0, self.n_lift))
        self.robot.set_joint_position_target_index(target=self.arm_path[i], joint_ids=self.arm_idx)
        # 손 목표 (딸깍 중이면 엄지 관절만 등속 증가)
        goal = self.hand_target
        clicking = self._phase_step() >= self.n_policy
        onset_mm = getattr(self.cfg, "press_onset_mm", None)
        if onset_mm is not None:                                         # P4H_d3: 버튼이 onset_mm 넘게 움직인 첫 순간의 손 안 피펫 자세를 기억
            if getattr(self, "onset_set", None) is None:
                N = self.num_envs
                self.onset_set = torch.zeros(N, dtype=torch.bool, device=self.device)
                self.onset_p0 = torch.zeros(N, 3, device=self.device)
                self.onset_q0 = torch.zeros(N, 4, device=self.device)
                self.onset_q0[:, 0] = 1.0
            new_on = ~clicking & ~self.onset_set & (self.button_pos()[:, self.press_idx] >= onset_mm * 1e-3)
            if bool(new_on.any()):
                p_, q_ = pipette_in_palm(self)
                self.onset_p0[new_on], self.onset_q0[new_on] = p_[new_on], q_[new_on]
                self.onset_set |= new_on
        if bool(clicking.any()):
            if not self.policy_click:                                    # 스크립트 딸깍. "policy" 면 손 목표 = 정책이 낸 값 그대로
                s = (self.click_k.float() / self.n_click_ramp).clamp(max=1.0)
                g = self.click_goal0.clone()
                g[:, self.click_j] += math.radians(self.click_cfg["click_delta_deg"]) * s[:, None]
                goal = torch.where(clicking[:, None], torch.max(torch.min(g, self.upper), self.lower), goal)
            self.click_k += clicking.long()
        q = self.hand_q
        lead = self.goal_ma / self.kp_ma_per_rad
        tgt = q + torch.max(torch.min(goal - q, lead), -lead) if self.cfg.use_current_limit else goal
        self.robot.set_joint_position_target_index(target=tgt, joint_ids=self.hand_idx)
        # 토크 누적 (직전 물리 step 에 실제로 넣은 토크)
        tau = self.robot.data.applied_torque.torch[:, self.hand_idx] / self.cfg.tau_ref_nm
        t2 = tau.square()
        hg = (~clicking).float() if getattr(self.cfg.rewards, "heat_rest_only", False) else 1.0   # 12-18 P4Htr: 누르기 구간 (딸깍) 에서는 발열 벌점 없음
        hr = 1.0
        if getattr(self.cfg.rewards, "heat_ret_off", False):              # 12-21 P4HtR2h: 복귀 구간 (k > k_ret) 의 토크는 heat · peak4 에 안 넣음
            hr = (self.episode_length_buf <= self.k_ret).float()
            hg = hg * hr
        self.heat_acc += (t2[:, self.heat_j] * self.heat_w).mean(-1) * hg / self.cfg.decimation
        self.t4abs_acc += tau[:, 4:].abs() * (hr[:, None] if torch.is_tensor(hr) else hr) / self.cfg.decimation
        self.ep_t2_j += t2 / self.cfg.decimation
        self.heat3_acc += t2[:, self.t3_sl].mean(-1) / self.cfg.decimation
        per_f = torch.stack([t2[:, f * 4:(f + 1) * 4].sum(-1) for f in range(5)], dim=-1)
        self.spread_acc += per_f.var(dim=-1) / self.cfg.decimation
        self.spread3_acc += per_f[:, 2:].var(dim=-1) / self.cfg.decimation   # 중지·약지·소지 3 손가락끼리만 (H1b)
        self.ep_spread3 += per_f[:, 2:].var(dim=-1) / self.cfg.decimation
        self.tau_abs_acc += tau.abs().sum(-1) * self.cfg.tau_ref_nm / self.cfg.decimation
        f_t = self.tact_force_conservative() if self.tact_cons else self.contact.data.net_forces_w.torch.norm(dim=-1)[:, self.cs_sensor]
        self.tact_ema += self.tact_alpha * (f_t - self.tact_ema)
        # 최종 비교 지표 (2026-11-20 사용자): 에피소드 토크 합 Σ_t Σ_j |τ_j| dt [N·m·s], 관절별 |τ| 최대 (피크) [N·m]
        tau_nm = tau.abs() * self.cfg.tau_ref_nm
        self.ep_tau_sum += tau_nm.sum(-1) * self.physics_dt
        self.ep_tau_peak = torch.max(self.ep_tau_peak, tau_nm)
        self.ep_tau_j += tau_nm * self.physics_dt
        t4 = tau_nm[:, 4:]
        inp = (self.button_pos()[:, self.press_idx] >= 1e-3).float()
        s4 = t4.sum(-1)
        self.ep_t4_press += s4 * inp; self.ep_n_press += inp
        self.ep_t4_rest += s4 * (1 - inp); self.ep_n_rest += 1 - inp
        self.ep_dt4 += (t4 - self.prev_t4).abs().sum(-1); self.prev_t4 = t4.clone()
        # 딸깍 판정 (매 물리 step, 앞 step 결과 기준)
        if bool(clicking.any()):
            self._click_update(clicking)
        self.substep += 1

    def _click_update(self, m):
        c = self.click_cfg
        btn = self.button_pos()[:, self.press_idx]
        self.btn_max = torch.where(m, torch.max(self.btn_max, btn), self.btn_max)
        p, q = pipette_in_palm(self)
        slip_mm = (p - self.click_rel_p0).norm(dim=-1) * 1e3
        dq = q * self.click_rel_q0 * torch.tensor([-1.0, -1.0, -1.0, 1.0], device=self.device)
        dot = (q * self.click_rel_q0).sum(-1).abs().clamp(max=1.0)
        slip_deg = torch.rad2deg(2.0 * torch.acos(dot))
        del dq
        n3 = (self.finger_force()[:, THREE] > c["contact_threshold_n"]).sum(-1)
        pr = m & (btn >= c["pressed_m"])
        no_btn = getattr(self.cfg, "succ_no_button", False)              # P4G (2026-12-09): 버튼 깊이 대신 '외력이 다 걸린 동안' 을 판정 구간으로
        if no_btn:
            pr = m & getattr(self, "press_gate", torch.ones_like(m))
        self.ck_slip_mm = torch.where(pr, torch.max(self.ck_slip_mm, slip_mm), self.ck_slip_mm)
        self.ck_slip_deg = torch.where(pr, torch.max(self.ck_slip_deg, slip_deg), self.ck_slip_deg)
        self.ck_n3_min = torch.where(pr, torch.min(self.ck_n3_min, n3.float()), self.ck_n3_min)
        self.ck_press_steps += pr.float()
        ok = (btn >= c["pressed_m"]) & (slip_mm < c["max_slip_mm"]) & (slip_deg < c["max_slip_deg"]) \
            & (n3 >= c["min_three_contacts"]) & ((self.click_btn0 < c.get("max_button0_frac", 0.5) * c["pressed_m"])
                                                  | (getattr(self.cfg, "press_onset_mm", None) is not None))
        if self.cfg.succ_depth_only:                                     # H2: 깊이만 (6DoF 는 π3 몫)
            ok = (btn >= c["pressed_m"]) & (self.click_btn0 < c.get("max_button0_frac", 0.5) * c["pressed_m"])
        if no_btn:                                                       # 성공 = 외력이 다 걸린 동안 밀림 < 5 mm·5° + 3지 접촉 (버튼 깊이 안 봄: 시뮬 버튼 모델이 실기와 달라서, P0-a)
            ok = pr & (slip_mm < c["max_slip_mm"]) & (slip_deg < c["max_slip_deg"]) & (n3 >= c["min_three_contacts"])
        if getattr(self.cfg, "h2_thumb_only", False):                    # H2t (2026-12-01 사용자): 엄지로 눌러야 성공, 검지는 받치기만
            ok = ok & self.thumb_press_gate()
        # 12-17 P4Hr: 밀림 벌점 기준을 성공 판정과 분리 (판정 9 mm·8° 로 완화해도 벌점은 5 mm·5° 기준). None = 판정 기준 (예전과 같음)
        rmm = getattr(self.cfg.rewards, "slip_ref_mm", None) or c["max_slip_mm"]
        rdeg = getattr(self.cfg.rewards, "slip_ref_deg", None) or c["max_slip_deg"]
        self.ck_now_slip = torch.where(m, 0.5 * (slip_mm / rmm + slip_deg / rdeg), torch.zeros_like(slip_mm))
        self.ck_now_ok = (m & ok).float()
        # hold_s (2026-11-20 사용자): 조건이 n_click_hold 물리 step 연속으로 맞아야 성공. 깨지면 0 부터
        self.click_hold = torch.where(m & ok, self.click_hold + 1, torch.where(m, torch.zeros_like(self.click_hold), self.click_hold))
        self.hold_max = torch.max(self.hold_max, self.click_hold)
        new = m & (self.click_hold >= self.n_click_hold) & ~self.success
        if bool(new.any()):
            s = (self.click_k.float() / self.n_click_ramp).clamp(max=1.0) * c["click_delta_deg"]
            self.success_deg = torch.where(new, s, self.success_deg)
            self.success |= new

    # ---------- 관측 ----------
    def _get_observations(self) -> dict:
        d = self.robot.data
        hq = d.joint_pos.torch[:, self.hand_idx]
        hqd = d.joint_vel.torch[:, self.hand_idx]
        tau = d.applied_torque.torch[:, self.hand_idx] / self.cfg.tau_ref_nm
        fs = self.pip_contact()[:, self.pc_sensor]                       # 힘 센서 13 개, 피펫 접촉만
        rp, rq = pipette_in_palm(self)
        palm_q = self.body_quat(self.palm_body)
        from pipet_regrasp.click import quat_conj
        lin = quat_apply(quat_conj(palm_q), self.pip.data.root_lin_vel_w.torch - d.body_lin_vel_w.torch[:, self.palm_body])
        ang = quat_apply(quat_conj(palm_q), self.pip.data.root_ang_vel_w.torch)
        btn = self.button_pos() * 100.0                                  # cm
        tip = self.body_pos(self.thumb_tip)
        pp, pq = self.pipette_pose()
        face, _ = PRESS_FACE[self.click_cfg["press_joint"]]
        face_w = pp + quat_apply(pq, self.press_face_env if self.press_face_env is not None else torch.tensor(face, device=self.device).expand_as(pp))
        tip_vec = quat_apply(quat_conj(palm_q), face_w - tip)
        # 진행도: 쥐기 시작 = 0, 끝 = 1 (내려오는 동안은 0). 내려오기가 없으면 예전과 같다 (step / n_act)
        k0 = self._k0()
        pna = getattr(self.cfg, "prog_n_act", None) or self.n_act       # 12-21 P4HtR: 이어 학습은 예전 눈금 (복귀 구간에서 1 을 넘음)
        prog = ((self._phase_step() - k0).float() / (pna - k0)).clamp(0.0, (self.n_act - k0) / (pna - k0))[:, None]
        clean = lambda x: torch.nan_to_num(x).clamp(-20.0, 20.0)         # noqa: E731
        # 예전 관측 132 (2026-11-18 direct_v6fr: actor = critic). teacher (특권 정보 정책) 입력으로도 쓴다
        full = clean(torch.cat([hq, hqd * 0.1, self.hand_target, tau, fs.clamp(max=20.0) * 0.1,
                                rp * 10.0, rq, lin, ang * 0.1, btn, tip_vec * 10.0, prog, self.prev_action], dim=-1))
        if not self.cfg.asym_obs:
            return {"policy": full}
        # asymmetric (2026-11-19): actor = 실기에서 아는 값만 (114), critic = actor + 특권 정보 (145)
        # 힘 센서: 실기 센서는 무엇과 닿든 읽는다 -> actor 는 전체 접촉력 (손가락끼리·거치대 포함), critic 은 피펫 접촉만도 본다
        fs_all = self.contact.data.net_forces_w.torch.norm(dim=-1)[:, self.cs_sensor]
        if self.tact_alpha < 1.0:                                        # 지수 이동 평균을 거친 센서 값 (tau 0 이면 원래 값 그대로)
            fs_all = self.tact_ema
        # 2026-11-21 사용자: 접촉력 크기 대신 접촉 여부 0/1 (압력 상승 문턱, sim_lab.yaml tactile). critic·teacher 묶음은 예전 그대로
        tact = (fs_all > self.tactile_thr * self.tact_mult).float() * self.tact_keep if self.tactile_binary else fs_all.clamp(max=20.0) * 0.1
        actor = torch.cat([hq, hqd * 0.1, self.hand_target, tau, tact, prog, self.prev_action[:, self.act_sl]]
                          + ([self.prev_warp[:, None]] if self.cfg.warp_max > 0 else []), dim=-1)
        priv = torch.cat([fs.clamp(max=20.0) * 0.1, rp * 10.0, rq, lin, ang * 0.1, btn, tip_vec * 10.0], dim=-1)
        # teacher = 예전 132 (teacher-student 증류, 2026-11-19). student = policy
        actor = self._actor_hook(clean(actor))
        actor_nd = self._actor_noise_delay(actor)
        # RMA / HORA (pipet_regrasp/rl/rma.py). priv 15 = 인코더 입력: 느리게 변하는 것만 (피펫 위치·자세, 버튼, 엄지->버튼, 랜덤화 값).
        # 속도·접촉력은 뺀다 (2026-11-20 사용자 결정: 이력으로 추정하기 어려움). 쿼터니언은 w >= 0 으로 (q, -q 가 같은 자세)
        rq_c = rq * torch.where(rq[:, 3:4] < 0, -1.0, 1.0)
        dr = torch.stack([self.dr["btn_k"].log(), self.dr["hand_kp"].log(), self.dr["current"] - 1.0], dim=-1)
        rma_priv = clean(torch.cat([rp * 10.0, rq_c, btn, tip_vec * 10.0, dr], dim=-1))
        return {"policy": actor_nd, "critic": clean(torch.cat([actor, priv], dim=-1)), "teacher": full,
                "priv": rma_priv, "hist": self._hist_update(actor_nd)}

    def heat_H(self):
        """12-17 P4Hs: 에피소드 열 H = 관절별 h_j = (τ_j/τ_ref)² 시간 평균에 가중 (엄지 heat_thumb_w) 을 곱한 뒤 p-노름 (p = rewards.heat_p).
        p = 1 이면 가중 평균 (예전 heat 와 같은 꼴), p 가 크면 가장 뜨거운 관절이 결정 (열 고려 보행 논문들: 평균 대신 최고 관절)."""
        p = float(getattr(self.cfg.rewards, "heat_p", 1.0))
        h = self.ep_t2_j / self.ep_steps.clamp(min=1)[:, None].float()
        w = torch.ones(20, device=self.device)
        w[:4] = float(getattr(self.cfg.rewards, "heat_thumb_w", 1.0))
        # 가중은 h 에 먼저 곱한다 (h^p 에 곱하면 엄지 0.3 이 실제로는 0.3^(1/p) = 0.74 배라 엄지가 H 를 결정해 버림, 12-17 규칙 H 잴 때 발견)
        return ((h.clamp(min=0) * w) ** p).mean(-1) ** (1.0 / p)

    def _hist_update(self, actor):
        """관절 이력 (N, hist_len x 40): step 마다 [관절각 20, 목표 20] (actor 가 보는 값 그대로 = 잡음·지연 포함). 최신이 맨 뒤.
        에피소드 처음에는 지금 값으로 채운다."""
        f = torch.cat([actor[:, 0:20], actor[:, 40:60]], dim=-1)
        self.hist = torch.cat([self.hist[:, 1:], f[:, None]], dim=1)
        fresh = self.episode_length_buf == 0
        if bool(fresh.any()):
            self.hist[fresh] = f[fresh, None, :]
        return self.hist.flatten(1)

    # ---------- 보상·종료 ----------
    def _get_rewards(self) -> torch.Tensor:
        """보상 = 항목 합. 어느 항을 어떤 가중치로 쓰는지는 cfg.rewards (rewards/press5.py, hold3.py 의 설계), 계산은 rewards/terms.py.
        항목마다 에피소드 동안 더해 wandb reward/<항목> 으로 남긴다 (pipet_rl tools/train_handling.py 와 같은 방식, 2026-11-20)."""
        c = self.cfg
        z = torch.zeros(self.num_envs, device=self.device)
        # 손 안 피펫 움직임, 들기가 끝난 뒤: 손바닥 기준 피펫 자세가 정책 step 사이에 바뀐 양 / dt (각속도 [rad/s], 속도 [m/s]).
        # 순간 속도 (root_ang_vel) 는 강체 접촉 떨림이 커서 (기준 동작 평균 0.6 rad/s) 쓰지 않는다. 지표 task/inhand_spin 은 보상과 무관하게 남긴다
        self.inhand_on = (self.episode_length_buf * c.decimation > self.n_close + self.n_lift + c.decimation).float()
        rp_, rq_ = pipette_in_palm(self)
        self.inhand_w = 2.0 * torch.acos((rq_ * self.inhand_q).sum(-1).abs().clamp(max=1.0)) / self.step_dt
        self.inhand_v = (rp_ - self.inhand_p).norm(dim=-1) / self.step_dt
        self.inhand_p, self.inhand_q = rp_.clone(), rq_.clone()
        self.ep_inhand += torch.nan_to_num(self.inhand_w) * self.inhand_on
        self.ep_hold_steps += self.inhand_on
        if self.has_pose_target:
            self._pose_update(rp_, rq_)
        if self.ret_on:                                                  # 12-21 P4HtR: 복귀 판정 (끝 ret_hold_s 동안 계속)
            self._ret_update()
        if getattr(self, "tail_on", False):                              # 12-22 깔때기 측정: 복귀 끝 (k_tail) 과 지금 (뒷부분 끝에서 읽음) 의 손바닥 기준 피펫 자세
            if not hasattr(self, "tail_p0"):
                self.tail_p0, self.tail_q0 = rp_.clone() * float("nan"), rq_.clone() * float("nan")
                self.tail_ok0 = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            at = self.episode_length_buf == self.k_tail
            self.tail_p0 = torch.where(at[:, None], rp_, self.tail_p0)
            self.tail_q0 = torch.where(at[:, None], rq_, self.tail_q0)
            self.tail_ok0 = torch.where(at, self.ret_hold >= self.n_ret_hold, self.tail_ok0)
            self.tail_p1, self.tail_q1 = rp_, rq_
        t = compute_terms(self)
        r = z.clone()
        for k, v in t.items():
            r += v
            self.ep_rew.setdefault(k, torch.zeros_like(z))
            self.ep_rew[k] += v
        # 기록
        self.ep_heat += self.heat_acc
        self.ep_heat3 += self.heat3_acc
        self.ep_cur += self.tau_abs_acc / 1.125                          # A (토크 상수 1.125 N·m/A, upstream)
        self.ep_steps += 1
        self.ep_act_rate += self.act_rate
        self.ep_act_acc += self.act_acc
        self.ep_qd += self.robot.data.joint_vel.torch[:, self.hand_idx].abs().mean(-1)
        fmax = self.finger_force().max(-1).values
        self.ep_force_max = torch.max(self.ep_force_max, fmax)
        in_app = self.episode_length_buf * self.cfg.decimation <= self.n_app      # 내려오는 동안의 접촉 (없어야 한다)
        self.ep_app_force = torch.where(in_app, torch.max(self.ep_app_force, fmax), self.ep_app_force)
        return r

    def _ret_update(self):
        c = self.cfg
        if not hasattr(self, "ret_hold"):
            N = self.num_envs
            self.ret_hold = torch.zeros(N, dtype=torch.long, device=self.device)
            self.ret_ok_end = torch.zeros(N, dtype=torch.bool, device=self.device)
            self.click_succ_end = torch.zeros(N, dtype=torch.bool, device=self.device)
            if not hasattr(self, "ret_q0"):
                self.ret_q0 = self.hand_target.clone()
        k = self.episode_length_buf
        self.in_ret = k > self.k_ret
        self.ret_jerr_deg = torch.rad2deg((self.hand_target - self.ret_q0).abs().max(-1).values)
        self.ret_qerr_deg = torch.rad2deg((self.hand_q - self.ret_q0).abs().max(-1).values)   # 실제 관절각 기준 (목표가 아니라)
        pm, pd = torch.nan_to_num(self.pose_err_mm, nan=1e3), torch.nan_to_num(self.pose_err_deg, nan=1e3)
        ok = self.in_ret & (pm < c.ret_tol_mm) & (pd < c.ret_tol_deg) & (self.ret_jerr_deg < c.ret_tol_j_deg)
        self.ret_hold = torch.where(ok, self.ret_hold + 1, torch.zeros_like(self.ret_hold))

    def _pose_update(self, rp, rq):
        """정답 6DoF 대비 오차 (위치 mm, 자세 deg = 두 쿼터니언 사이 회전각) 와 에피소드 지표. pose 구간 = pose_k0 뒤, 에피소드가 이어지는 동안."""
        c = self.cfg
        if getattr(c, "pose_from_start", False):
            nw = self.pose_need
            if bool(nw.any()):
                self.pose_tp[nw], self.pose_tq[nw] = rp[nw], rq[nw]
                self.pose_need[nw] = False
        self.pose_err_mm = (rp - self.pose_tp).norm(dim=-1) * 1e3
        dot = (rq * self.pose_tq).sum(-1).abs().clamp(max=1.0)
        self.pose_err_deg = torch.rad2deg(2.0 * torch.acos(dot))
        k = self.episode_length_buf
        self.pose_on = (k >= self.pose_k0).float()
        inr = ((self.pose_err_mm < c.pose_tol_mm) & (self.pose_err_deg < c.pose_tol_deg)).float()
        on = self.pose_on
        self.ep_pose_mm += torch.nan_to_num(self.pose_err_mm) * on
        self.ep_pose_deg += torch.nan_to_num(self.pose_err_deg) * on
        self.ep_pose_in += inr * on
        self.ep_pose_n += on
        ck = (k > self.n_policy).float()
        self.ck_pose_mm = torch.where(ck > 0, torch.max(self.ck_pose_mm, torch.nan_to_num(self.pose_err_mm)), self.ck_pose_mm)
        self.ck_pose_deg = torch.where(ck > 0, torch.max(self.ck_pose_deg, torch.nan_to_num(self.pose_err_deg)), self.ck_pose_deg)
        self.ck_pose_in += inr * ck
        self.ck_pose_n += ck

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.episode_length_buf                                      # 이미 +1 된 값 = 끝낸 정책 step 수
        after_lift = k * self.cfg.decimation > self.n_close + self.n_lift
        z = self.pipette_pose()[0][:, 2]
        dropped = after_lift & (z - self.z0 < self.cfg.min_lift_m)
        tilted = after_lift & (torch.rad2deg(self.tilt()) > self.cfg.max_tilt_deg)
        mpm = getattr(self.cfg, "max_pose_mm", None)
        if mpm is not None and self.has_pose_target:                    # P4H_b (12-11): 손 안 자세가 시작에서 크게 벗어나면 실패 (원인 2 '기울기' 로 셈). P4H_a 는 대기 2 s 동안 피펫을 42 mm·17° 돌려 놓고 누름
            ps = getattr(self, "pose_scale", 1.0)                       # P4H_b2: 커리큘럼 배율 (env_p4f _reset_idx 가 성공률 따라 줄임)
            tilted = tilted | (self.pose_err_mm > mpm * ps) | (self.pose_err_deg > self.cfg.max_pose_deg * ps)
        ff = self.finger_force()
        # 딸깍 구간에서는 엄지를 빼고 본다 (2026-11-20 사용자 결정): 이젝터를 10 mm 누르려면 스프링만 약 5 N 이라
        # 엄지 접촉력 합이 8 N 을 넘기 쉽고, 누르는 힘은 스크립트 (800 mA) 가 정한다. 엄지 부하는 피크 토크 지표로 따로 본다
        in_click = k > self.n_policy
        ff_chk = torch.where(in_click[:, None] & (torch.arange(5, device=self.device) == 0), torch.zeros_like(ff), ff)
        over = (ff_chk > self.cfg.max_finger_force_n).any(-1)
        self.force_over = torch.where(over, self.force_over + self.step_dt, torch.zeros_like(self.force_over))
        forced = self.force_over > self.cfg.max_force_s
        bad = ~torch.isfinite(self.robot.data.joint_pos.torch).all(-1)
        self.fail_reason = torch.where(dropped, 1, torch.where(tilted, 2, torch.where(forced | bad, 3, 0)))
        self.click_done = k >= self.max_episode_length                   # 딸깍 구간까지 다 돎
        if self.cfg.success_ends:                                        # 성공 판정이 나면 바로 끝낸다 (남은 시간을 기다리지 않는다)
            self.click_done = self.click_done | self.success
        if self.ret_on and hasattr(self, "ret_hold"):                    # 12-21 P4HtR: 끝에서 성공 = 누르기 성공 그리고 복귀 유지
            end = self.click_done
            rok = self.ret_hold >= self.n_ret_hold
            self.click_succ_end = torch.where(end, self.success, self.click_succ_end)
            self.ret_ok_end = torch.where(end, rok, self.ret_ok_end)
            self.success = torch.where(end, self.success & rok, self.success)
        failed = (dropped | tilted | forced | bad) & ~self.click_done
        if getattr(self, "tail_on", False):                              # 12-22 깔때기 측정: 뒷부분에서는 실패로 끝내지 않음 (끝 상태를 재려고)
            failed = failed & (k <= self.k_tail)
        if self.ret_on:                                                  # 12-21 P4HtR: 복귀 전에 실패로 끝나면 성공 아님 (누르기 성공 뒤 놓쳐도)
            self.success = self.success & ~failed
        self.force_finger = torch.where(forced & failed, ff_chk.argmax(-1), self.force_finger)
        self.fail_in_click = failed & (k > self.n_policy)
        self.failed = failed                                             # 보상 (실패 벌점) 에서 쓴다
        terminated = failed | self.click_done
        time_out = torch.zeros_like(terminated)
        return terminated, time_out

    def _randomize(self, ids):
        """도메인 랜덤화 (env_cfg dr_*). 값은 self.dr 에 남긴다."""
        c, n, dev = self.cfg, len(ids), self.device
        u = lambda a: (torch.rand(n, device=dev) * 2.0 - 1.0) * a                        # noqa: E731
        logu = lambda lo, hi: torch.exp(torch.empty(n, device=dev).uniform_(math.log(lo), math.log(hi)))   # noqa: E731
        self.dr["dx"][ids], self.dr["dy"][ids], self.dr["dz"][ids] = u(c.dr_pos_xy_m), u(c.dr_pos_xy_m), u(c.dr_pos_z_m)
        self.dr["yaw_deg"][ids] = u(c.dr_yaw_deg)
        self.dr["btn_k"][ids], self.dr["hand_kp"][ids] = logu(*c.dr_btn_k), logu(*c.dr_hand_kp)
        self.dr["current"][ids] = torch.empty(n, device=dev).uniform_(*c.dr_current)
        self.dr["delay"][ids] = (torch.full((n,), c.dr_obs_delay, device=dev, dtype=torch.long) if c.dr_obs_delay_fixed
                                 else torch.randint(0, c.dr_obs_delay + 1, (n,), device=dev))
        if c.dr_pos_xy_m or c.dr_pos_z_m or c.dr_yaw_deg:
            # 로봇 받침을 피펫 축 (세로) 둘레로 yaw 돌리고 (dx, dy, dz) 옮김 = 손 기준으로 피펫이 반대로 어긋남
            from pipet_regrasp.click import quat_apply, quat_mul
            org = self.scene.env_origins[ids]
            piv = self.pip.data.default_root_pose.torch[ids, :3]                       # env 기준 피펫 위치
            rp = self.robot.data.default_root_pose.torch[ids].clone()
            half = torch.deg2rad(self.dr["yaw_deg"][ids]) / 2.0
            qz = torch.stack([torch.zeros_like(half), torch.zeros_like(half), torch.sin(half), torch.cos(half)], -1)   # xyzw
            off = torch.stack([self.dr["dx"][ids], self.dr["dy"][ids], self.dr["dz"][ids]], -1)
            rp[:, :3] = piv + quat_apply(qz, rp[:, :3] - piv) + off + org
            rp[:, 3:7] = quat_mul(qz, rp[:, 3:7])
            self.robot.write_root_pose_to_sim_index(root_pose=rp, env_ids=ids)
        if c.ti_var:                                                     # 엄지·검지 동작 다양화 (H1HoldVar)
            use = (torch.rand(n, device=dev) < c.ti_var_frac).float()
            self.ti_off[ids] = (torch.rand(n, 8, device=dev) * 2 - 1) * math.radians(c.ti_jitter_deg) * use[:, None]
            self.ti_spd[ids] = 1.0 + (torch.empty(n, device=dev).uniform_(*c.ti_speed) - 1.0) * use
            self.ti_amp[ids] = torch.rand(n, 8, device=dev) * math.radians(c.ti_wiggle_deg) * use[:, None]
            self.ti_hz[ids] = torch.empty(n, 1, device=dev).uniform_(*c.ti_wiggle_hz)
            self.ti_ph[ids] = torch.rand(n, 8, device=dev) * 2 * math.pi
        if c.dr_btn_k != (1.0, 1.0):
            k0 = self.pip.data.default_joint_stiffness.torch[ids][:, self.pip_btn_idx]
            k = k0.clone()
            k[:, self.press_idx] = k0[:, self.press_idx] * self.dr["btn_k"][ids]
            self.pip.write_joint_stiffness_to_sim_index(stiffness=k, joint_ids=self.pip_btn_idx, env_ids=ids)
        if c.dr_hand_kp != (1.0, 1.0):
            k0 = self.robot.data.default_joint_stiffness.torch[ids][:, self.hand_idx]
            self.robot.write_joint_stiffness_to_sim_index(stiffness=k0 * self.dr["hand_kp"][ids, None],
                                                          joint_ids=self.hand_idx, env_ids=ids)

    def _actor_hook(self, actor):
        """actor 관측을 잡음·지연 전에 바꿀 자리 (기본 = 그대로). P4GT 가 엄지 값 고정에 쓴다."""
        return actor

    def _actor_noise_delay(self, actor):
        """actor (student) 관측에 잡음·지연 (env_cfg dr_obs_noise, dr_obs_delay). teacher·critic 은 깨끗한 값.
        2026-11-23: 센서 값만 건드린다. 관측 114 = [관절각 20, 속도 20, 목표 20, 토크 20, 촉각 13, 진행도 1, 직전 행동 20] 가운데
        목표·진행도·직전 행동은 제어기가 스스로 아는 값이라 실기에서 늦지 않는다 (S12 는 전체를 늦춰 1 step 지연에서 성공 0.4 %).
        잡음은 관절각·속도·토크에만 (촉각은 0/1 이라 잡음 대신 지연만)."""
        c = self.cfg
        if not (c.dr_obs_noise or c.dr_obs_delay):
            return actor
        clean_obs = actor
        if c.dr_obs_noise:
            nz = torch.randn_like(actor) * c.dr_obs_noise
            nz[:, 40:60] = 0.0
            nz[:, 80:] = 0.0
            actor = actor + nz
        if c.dr_obs_delay:
            if self.obs_hist is None or self.obs_hist.shape[2] != actor.shape[1]:
                self.obs_hist = actor.unsqueeze(0).repeat(c.dr_obs_delay + 1, 1, 1)
            self.obs_hist = torch.cat([actor.unsqueeze(0), self.obs_hist[:-1]], 0)
            fresh = self.episode_length_buf == 0                                       # 에피소드 처음엔 지금 값으로 채움
            if getattr(self, "fresh", None) is not None:                               # 2026-12-03: 저장본에서 시작하는 env (H2·H3·H1q) 는 시작 step 이 0 이 아니다
                fresh = fresh | self.fresh
            if bool(fresh.any()):
                self.obs_hist[:, fresh] = actor[fresh]
            actor = self.obs_hist[self.dr["delay"], torch.arange(actor.shape[0], device=actor.device)]
            actor = actor.clone()
            actor[:, 40:60] = clean_obs[:, 40:60]                                      # 목표
            actor[:, 80 + self.n_tact:] = clean_obs[:, 80 + self.n_tact:]              # 진행도, 직전 행동
        return actor

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) and hasattr(self, "click_done"):
            done = self.click_done[ids]
            # wandb (pipet_regrasp/rl/wandb_core.py): '/' 가 든 키 (task/, reward/) 만 wandb 로, 나머지 (진단) 는 tensorboard 에만.
            # 이름은 팀원 pipet_rl (tools/train_handling.py) 의 task/* 에 맞춤 (2026-11-20 사용자). 모두 끝난 에피소드 평균
            ok = self.success[ids].float()
            held = ~((self.fail_reason[ids] == 1) | (self.fail_reason[ids] == 2))
            ep_t = self.physics_dt * self.ep_steps[ids].clamp(min=1) * self.cfg.decimation          # 에피소드 길이 [s]
            kt = 1.125                                                   # 토크 상수 N·m/A (upstream)
            cur_j = self.ep_tau_j[ids] / ep_t[:, None] / kt * 1e3                                   # 관절별 평균 |전류| [mA]
            log = {
                # 최종 비교 지표 (2026-11-20 사용자): 성공률 (↑) · 토크 합 (↓) · 관절 피크 토크 최대 (↓)
                "task/is_success": float(ok.mean()),
                **({"task/click_success": float(self.click_succ_end[ids].float().mean()), "task/ret_ok": float(self.ret_ok_end[ids].float().mean()),
                    "task/ret_jerr_deg": float(self.ret_jerr_deg[ids].mean()), "task/ret_qerr_deg": float(self.ret_qerr_deg[ids].mean()), "task/ret_pose_mm": float(torch.nan_to_num(self.pose_err_mm[ids]).mean())}
                   if self.ret_on and hasattr(self, "ret_hold") else {}),
                "task/torque_sum_nms": float(self.ep_tau_sum[ids].mean()),
                "task/torque_peak_nm": float(self.ep_tau_peak[ids].max(-1).values.mean()),
                "task/torque_sum_three_nms": float(self.ep_tau_j[ids][:, 8:].sum(-1).mean()),       # 중지·약지·소지 12 관절만
                "task/torque_sum_ti_nms": float(self.ep_tau_j[ids][:, :8].sum(-1).mean()),          # 엄지·검지 8 관절
                "task/spread3": float((self.ep_spread3[ids] / self.ep_steps[ids].clamp(min=1)).mean()),   # 3지 손가락 간 토크 제곱 분산, step 평균
                "task/inhand_spin": float((self.ep_inhand[ids] / self.ep_hold_steps[ids].clamp(min=1)).mean()),   # 들기 뒤 손 안 피펫 각속도 평균 [rad/s]
                # 과제 진행 (pipet_rl 과 같은 이름)
                "task/held": float(held.float().mean()),
                "task/pressed": float((self.btn_max[ids] >= self.click_cfg["pressed_m"]).float().mean()),
                "task/press_peak_mm": float(self.btn_max[ids].mean() * 1e3),
                "task/hold_s": float(self.hold_max[ids].float().mean() * self.physics_dt),
                # 부드러움 지표: 행동 변화율 (step 평균), 손 관절 속도 크기 (step·관절 평균) [rad/s]
                "task/action_rate": float((self.ep_act_rate[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "task/action_acc": float((self.ep_act_acc[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "task/joint_speed": float((self.ep_qd[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "task/click_slip_mm": float(self.ck_slip_mm[ids].mean()),          # 눌린 동안 손 안 밀림 최대 (기준 5 mm)
                "task/click_slip_deg": float(self.ck_slip_deg[ids].mean()),        # 눌린 동안 손 안 회전 최대 (기준 5 deg)
                "task/click_contacts": float(self.ck_n3_min[ids].mean()),          # 눌린 동안 3지 접촉 수 최소 (기준 2)
                "task/press_s": float(self.ck_press_steps[ids].mean() * self.physics_dt),   # 기준 깊이 이상이던 시간   # 성공 조건 최장 연속 유지
                "task/pre_press_mm": float(self.click_btn0[ids].mean() * 1e3),               # 딸깍 시작 때 이미 눌린 깊이
                "task/tilt_deg": float(torch.rad2deg(self.tilt()[ids]).mean()),
                "task/episode_s": float(ep_t.mean()),                              # 실제로 걸린 시간 (빨리 감기·성공 즉시 종료면 짧아진다)
                "task/success_time_s": float(ep_t[ok > 0.5].mean()) if bool((ok > 0.5).any()) else 0.0,
                "task/warp_steps": float(self.ep_warp[ids].mean()),                # 빨리 감기로 넘긴 정책 step 수
                "task/link_force_max_n": float(self.ep_force_max[ids].mean()),
                "task/approach_force_n": float(self.ep_app_force[ids].mean()),     # 내려오는 동안 접촉력 최대 (0 이어야)
                "task/approach_touch": float((self.ep_app_force[ids] > 0.2).float().mean()),   # 내려오다 닿은 에피소드 비율
                "task/mean_current_ma": float(cur_j.mean()),
                "task/max_joint_current_ma": float(cur_j.max(-1).values.mean()),
                "task/episode_return": float(sum(v[ids] for v in self.ep_rew.values()).mean()) if self.ep_rew else 0.0,
                # 실패 원인 (pipet_rl 에는 없음, 우리 종료 조건)
                "task/fail_drop": float((self.fail_reason[ids] == 1).float().mean()),
                "task/fail_tilt": float((self.fail_reason[ids] == 2).float().mean()),
                "task/fail_force": float((self.fail_reason[ids] == 3).float().mean()),
                # 진단 (tensorboard 만)
                "finished_click_frac": float(done.float().mean()),
                "heat_mean": float((self.ep_heat[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "task/heat_H": float(self.heat_H()[ids].mean()),
                "heat3_mean": float((self.ep_heat3[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "current_A_mean": float((self.ep_cur[ids] / self.ep_steps[ids].clamp(min=1)).mean()),
                "fail_force_thumb": float(((self.fail_reason[ids] == 3) & (self.force_finger[ids] == 0)).float().mean()),
                "fail_force_click": float(((self.fail_reason[ids] == 3) & self.fail_in_click[ids]).float().mean()),
            }
            if self.has_pose_target:                                     # H 계열 지표 (1 순위: 6DoF 오차). pose 구간 step 평균, 딸깍 구간은 최대
                hp, hc = self.ep_pose_n[ids] > 0, self.ck_pose_n[ids] > 0            # 그 구간까지 간 에피소드만
                pn, cn = self.ep_pose_n[ids].clamp(min=1), self.ck_pose_n[ids].clamp(min=1)
                avg = lambda x, m: float(x[m].mean()) if bool(m.any()) else float("nan")   # noqa: E731
                log.update({"task/pose_err_mm": avg(self.ep_pose_mm[ids] / pn, hp),
                            "task/pose_err_deg": avg(self.ep_pose_deg[ids] / pn, hp),
                            "task/pose_in_range": float((self.ep_pose_in[ids] / pn).mean()),        # 그 구간 전에 실패한 것은 0 으로 센다
                            "task/pose_click_max_mm": avg(self.ck_pose_mm[ids], hc),
                            "task/pose_click_max_deg": avg(self.ck_pose_deg[ids], hc),
                            "task/pose_click_in_range": float((self.ck_pose_in[ids] / cn).mean())})
                ok = (self.fail_reason[ids] == 0) & torch.isfinite(self.pose_err_mm[ids]) & torch.isfinite(self.pose_err_deg[ids])
                if bool(ok.any()):                                       # 2026-12-02: 끝 순간 오차 중앙 (평균은 터진 env 에 끌려간다)
                    log.update({"task/end_mm_med": float(self.pose_err_mm[ids][ok].median()),
                                "task/end_deg_med": float(self.pose_err_deg[ids][ok].median()),
                                "task/end_in10": float(((self.pose_err_mm[ids][ok] < 10) & (self.pose_err_deg[ids][ok] < 10)).float().mean())})
            log.update({"reward/" + k: float(v[ids].mean()) for k, v in self.ep_rew.items()})
            self.extras["log"] = log
        super()._reset_idx(ids)
        n = len(ids)
        # 로봇: approach + ready
        for a in (self.robot, self.pip):
            pose = a.data.default_root_pose.torch[ids].clone()
            pose[:, :3] += self.scene.env_origins[ids]
            a.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            a.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=ids)
            jp = a.data.default_joint_pos.torch[ids].clone()
            if a is self.robot and self.n_app:                           # 팔은 내려오기 경로의 맨 위에서 시작
                jp[:, self.arm_idx] = self.arm_path[0]
            a.write_joint_position_to_sim_index(position=jp, env_ids=ids)
            a.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=ids)
            a.set_joint_position_target_index(target=jp, env_ids=ids)
        self._randomize(ids)
        bt = torch.tensor([list(BUTTON_TARGETS.values())], device=self.device).expand(n, -1).contiguous()
        self.pip.set_joint_position_target_index(target=bt, joint_ids=self.pip_btn_idx, env_ids=ids)
        self.hand_target[ids] = self.q_ready
        self.goal_ma[ids] = self.cfg.hand_current_ma * self.dr["current"][ids, None]
        self.ref_delta[ids] = 0.0
        self.prev_action[ids] = 0.0
        self.force_over[ids] = 0.0
        self.z0[ids] = self.pip.data.default_root_pose.torch[ids, 2]
        self.success[ids] = False
        if hasattr(self, "ret_hold"):
            self.ret_hold[ids] = 0
            self.ret_ok_end[ids] = False
            self.click_succ_end[ids] = False
        if hasattr(self, "pose_need"):
            self.pose_need[ids] = True
        if hasattr(self, "p3_need"):
            self.p3_need[ids] = True
        if getattr(self.cfg, "max_pose_mm", None) is not None:          # P4H_b (12-11): 손 안 자세 이탈 실패가 지난 에피소드 값으로 바로 걸리지 않게
            self.pose_err_mm[ids] = float("nan")
            self.pose_err_deg[ids] = float("nan")
        self.success_deg[ids] = float("nan")
        self.btn_max[ids] = 0.0
        self.click_k[ids] = 0
        if getattr(self, "onset_set", None) is not None:
            self.onset_set[ids] = False
        self.tact_ema[ids] = 0.0
        c_ = self.cfg
        if c_.dr_tact_scale is not None:
            lo, hi = math.log(c_.dr_tact_scale[0]), math.log(c_.dr_tact_scale[1])
            self.tact_mult[ids] = torch.exp(lo + (hi - lo) * torch.rand(n, self.tact_mult.shape[1], device=self.device))
        if c_.dr_tact_drop > 0.0:
            self.tact_keep[ids] = (torch.rand(n, self.tact_keep.shape[1], device=self.device) >= c_.dr_tact_drop).float()
        self.prev_warp[ids] = 0.0
        self.ep_warp[ids] = 0.0
        self.relax_done[ids] = False
        self.push_off[ids] = 0.0
        self.push_cnt[ids] = 0
        self.click_hold[ids] = 0
        self.hold_max[ids] = 0
        self.fail_reason[ids] = 0
        self.ep_heat[ids] = 0.0
        self.ep_t2_j[ids] = 0.0
        self.ep_heat3[ids], self.ep_inhand[ids], self.ep_hold_steps[ids] = 0.0, 0.0, 0.0
        self.ep_spread3[ids] = 0.0
        self.ep_cur[ids] = 0.0
        self.ep_steps[ids] = 0.0
        self.ep_tau_sum[ids] = 0.0
        self.ep_tau_peak[ids] = 0.0
        self.ep_tau_j[ids] = 0.0
        self.ep_t4_press[ids] = 0.0; self.ep_t4_rest[ids] = 0.0; self.ep_n_press[ids] = 0.0; self.ep_n_rest[ids] = 0.0
        self.ep_dt4[ids] = 0.0; self.prev_t4[ids] = 0.0
        self.peak4_M[ids] = 0.0
        self.ep_force_max[ids] = 0.0
        self.ep_app_force[ids] = 0.0
        self.ep_act_rate[ids], self.ep_qd[ids], self.act_used[ids] = 0.0, 0.0, 0.0
        self.ep_act_acc[ids], self.prev_delta[ids] = 0.0, 0.0
        self.ck_now_slip[ids], self.ck_now_ok[ids] = 0.0, 0.0
        for b in (self.ep_pose_mm, self.ep_pose_deg, self.ep_pose_in, self.ep_pose_n, self.ck_pose_mm, self.ck_pose_deg, self.ck_pose_in, self.ck_pose_n, self.pose_on):
            b[ids] = 0.0
        self.ck_slip_mm[ids], self.ck_slip_deg[ids], self.ck_n3_min[ids], self.ck_press_steps[ids] = 0.0, 0.0, 3.0, 0.0
        for v in self.ep_rew.values():
            v[ids] = 0.0
        self.force_finger[ids] = -1
        if not hasattr(self, "fail_in_click"):
            self.fail_in_click = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if not hasattr(self, "click_done"):
            self.click_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
