"""Isaac Lab 위의 장면 래퍼 - upstream envs/scene.py 의 Scene 과 같은 이름의 API.

replay.py (demo_1 재생), check 스크립트, baseline 이 쓴다. RL env (DirectRLEnv) 는 계산식 (hand_targets, hand_current)
만 가져다 쓴다.

upstream 과 다른 점
  - 물리 120 Hz, 마찰 1.0 (configs/sim_lab.yaml). upstream 은 120 Hz x substep 2, 마찰 0.5.
  - 팔 IK: sim Jacobian 대신 numpy DLS IK (kinematics.py) 를 이전 해에서 시작해 푼다. 팔은 env 마다 같은 경로라
    env 0 기준으로 한 번 풀어 모든 env 에 같은 관절 목표를 준다 (env 원점만 다르고 로봇 기준 자세는 같다).
  - 손 토크: Lab data.applied_torque (implicit = step 직전 상태의 PD 식, upstream hand_tau 와 같은 양).
  - 접촉력: ContactSensor net (모든 상대와의 합, upstream 과 같다).
  - 쿼터니언 xyzw (Lab 3.0 = upstream 순서).
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from pipet_regrasp.demo import ARM_DOFS, HAND_DOFS, HAND_JOINTS, load_yaml
from pipet_regrasp.kinematics import ik_world
from pipet_regrasp.scene_cfg import BUTTON_TARGETS, FINGER_SENSORS, LAB, PALM_SENSORS, SIM, PipetSensorSceneCfg, PIP_CONTACT_BODIES, enable_contact_reports, filter_hand_self_pairs  # noqa: F401



class PipetSim:
    def __init__(self, num_envs=1, device="cuda:0", render=False, physics_hz=None, friction=None):
        """physics_hz: 물리 주기, friction: 전역 마찰. 기본은 configs/sim_lab.yaml (120 Hz, 1.0)."""
        self.cfg = SIM
        self.hand_cfg = load_yaml("configs", "hand_v6_force.yaml")
        self.dt = 1.0 / (physics_hz or LAB["physics_hz"])
        self.render = render
        sim_cfg = sim_utils.SimulationCfg(dt=self.dt, device=device)
        friction = LAB["friction"] if friction is None else friction
        sim_cfg.physics_material.static_friction = sim_cfg.physics_material.dynamic_friction = friction
        self.friction = friction
        self.sim = sim_utils.SimulationContext(sim_cfg)
        self.scene = InteractiveScene(PipetSensorSceneCfg(num_envs=num_envs, env_spacing=SIM["env_spacing_m"]))
        enable_contact_reports()
        if LAB.get("self_collision"):
            filter_hand_self_pairs()
        self.sim.reset()
        self.num_envs, self.device = num_envs, self.sim.device
        self.robot, self.pip, self.contact = self.scene["robot"], self.scene["pipette"], self.scene["hand_contact"]
        names = self.robot.joint_names
        self.arm_idx = [names.index(n) for n in ARM_DOFS]
        self.hand_idx = [names.index(n) for n in HAND_DOFS]
        self.pip_btn_idx = [self.pip.joint_names.index(n) for n in BUTTON_TARGETS]
        self.btn_names = list(BUTTON_TARGETS)
        self.flange_body = self.robot.body_names.index("j6_Link")
        self.palm_body = self.robot.body_names.index("rh_Palm")
        # 접촉 센서 body -> 손가락 (엄지..소지) / 센서 link 묶음
        cb = self.contact.body_names
        self.finger_bodies = [[i for i, n in enumerate(cb) if n.startswith("rh_Finger%02d" % f)] for f in range(1, 6)]
        self.sensor_bodies = [cb.index(n) for n in FINGER_SENSORS + PALM_SENSORS]

        hc = SIM["hand"]
        self.kp_hand, self.kd_hand = hc["stiffness"], hc["damping"]
        # 전류 모델 (upstream Scene 과 같은 식): I = clip(kp_ma_per_rad x 오차, ± goal_ma) + bias
        deg_per_rad = torch.tensor([self.hand_cfg["joints"][n]["scale"] * 360.0 / 4096.0 for n in HAND_JOINTS],
                                   device=self.device)
        self.kp_ma_per_rad = hc["kp_ma_per_deg"] * deg_per_rad
        self.max_goal_ma = float(hc["max_goal_ma"])
        self.bias_ma = float(hc.get("bias_ma", 0.0))
        N = num_envs
        self.hand_goal = torch.zeros(N, 20, device=self.device)
        self.hand_goal_ma = torch.full((N, 20), float(hc["baseline_current_ma"]), device=self.device)
        self.targets = self.robot.data.default_joint_pos.torch.clone()
        lim = self.robot.data.joint_pos_limits.torch
        self.dof_lower, self.dof_upper = lim[..., 0].clone(), lim[..., 1].clone()
        self.arm_joint_goal = None
        self.flange_p, self.flange_r = None, None
        self._ik_q = None
        self.pin_pipette = None           # (N, 7) world 자세 [x y z qx qy qz qw] - 주면 매 step 그 자리에 고정 (검증용)
        self.reset_state()

    # ---------- 상태 ----------
    @property
    def origins(self):
        return self.scene.env_origins

    def body_pos(self, i):
        return self.robot.data.body_pos_w.torch[:, i] - self.origins

    def body_quat(self, i):
        return self.robot.data.body_quat_w.torch[:, i]

    @property
    def arm_q(self):
        return self.robot.data.joint_pos.torch[:, self.arm_idx]

    @property
    def hand_q(self):
        return self.robot.data.joint_pos.torch[:, self.hand_idx]

    @property
    def hand_qd(self):
        return self.robot.data.joint_vel.torch[:, self.hand_idx]

    @property
    def hand_tau(self):
        """손 관절 토크 (N, 20) [N·m] = Lab data.applied_torque.
        implicit 구동에서 Lab 은 step 직전 상태로 PD 식 kp (목표 - q) - kd qd 를 계산해 effort 한계로 자른다
        (2026-11-17 확인: 직접 계산한 값과 차이 0). upstream hand_tau (PD 식) 와 같은 양이다."""
        return self.robot.data.applied_torque.torch[:, self.hand_idx]

    @property
    def hand_current(self):
        """손 관절 전류 (N, 20) [mA, 부호 있음] - upstream Scene.hand_current 와 같은 식."""
        i = self.kp_ma_per_rad * (self.hand_goal - self.hand_q)
        return torch.max(torch.min(i, self.hand_goal_ma), -self.hand_goal_ma) + self.bias_ma

    def pip_contact(self):
        """손 body 별 피펫 접촉력 크기 (N, len(PIP_CONTACT_BODIES)) - 손가락끼리·거치대 접촉 제외 (scene_cfg pc_*)."""
        if not LAB.get("pip_contact", True):                             # 센서 끔 (속도 비교용): net 힘 (자기 접촉 포함)
            f = self.contact.data.net_forces_w.torch.norm(dim=-1)
            cb = self.contact.body_names
            return f[:, [cb.index(b) for b in PIP_CONTACT_BODIES]]
        return torch.stack([self.scene["pc_" + b].data.force_matrix_w.torch.sum(dim=2).norm(dim=-1)[:, 0]
                            for b in PIP_CONTACT_BODIES], dim=-1)

    def finger_force(self):
        """손가락별 피펫 접촉력 합 (N, 5), 엄지..소지."""
        f = self.pip_contact()
        return torch.stack([f[:, [i for i, n in enumerate(PIP_CONTACT_BODIES) if n.startswith("rh_Finger%02d" % k)]].sum(dim=-1)
                            for k in range(1, 6)], dim=-1)

    def sensor_force(self):
        """힘 센서 link 피펫 접촉력 크기 (N, 13): 손가락 10 + 손바닥 3."""
        return self.pip_contact()[:, [PIP_CONTACT_BODIES.index(n) for n in FINGER_SENSORS + PALM_SENSORS]]

    def pipette_pose(self):
        return self.pip.data.root_pos_w.torch - self.origins, self.pip.data.root_quat_w.torch

    def button_pos(self):
        return self.pip.data.joint_pos.torch[:, self.pip_btn_idx]

    # ---------- 설정 ----------
    def reset_state(self, arm_q=None, hand_q=None):
        """모든 env 를 기본 상태 (scene_cfg: approach + ready, 피펫 거치대) 로. arm_q / hand_q 를 주면 그 자세."""
        for a in (self.robot, self.pip):
            pose = a.data.default_root_pose.torch.clone()
            pose[:, :3] += self.origins
            a.write_root_pose_to_sim_index(root_pose=pose)
            a.write_root_velocity_to_sim_index(root_velocity=a.data.default_root_vel.torch.clone())
            a.write_joint_velocity_to_sim_index(velocity=a.data.default_joint_vel.torch.clone())
        q = self.robot.data.default_joint_pos.torch.clone()
        if arm_q is not None:
            q[:, self.arm_idx] = torch.as_tensor(arm_q, dtype=q.dtype, device=self.device)
        if hand_q is not None:
            q[:, self.hand_idx] = torch.as_tensor(hand_q, dtype=q.dtype, device=self.device)
        self.robot.write_joint_position_to_sim_index(position=q)
        self.pip.write_joint_position_to_sim_index(position=self.pip.data.default_joint_pos.torch.clone())
        self.scene.reset()
        self.targets = q.clone()
        self.hand_goal = q[:, self.hand_idx].clone()
        self.arm_joint_goal = q[:, self.arm_idx].clone()
        self.flange_p = self.flange_r = None
        self.pin_pipette = None
        self._ik_q = q[0, self.arm_idx].cpu().numpy().astype(float)
        bt = torch.tensor([list(BUTTON_TARGETS.values())], device=self.device).expand(self.num_envs, -1)
        self.pip.set_joint_position_target_index(target=bt.contiguous(), joint_ids=self.pip_btn_idx)
        self.robot.set_joint_position_target_index(target=self.targets)

    def set_flange_target(self, pos, rot):
        """IK 목표: j6_Link 위치 (env 기준 m) 와 자세 (scipy Rotation). 관절 목표 모드를 끈다."""
        self.flange_p, self.flange_r = np.asarray(pos, dtype=float), rot
        self.arm_joint_goal = None

    def set_arm_joint_target(self, q):
        self.arm_joint_goal = torch.as_tensor(q, dtype=torch.float32, device=self.device).expand(self.num_envs, 6).clone()
        self.flange_p = self.flange_r = None

    def set_hand_target(self, q, goal_ma=None):
        """손 목표 자세 (rad) 와 관절별 goal_curr (mA, 스칼라 또는 20 개)."""
        self.hand_goal = torch.as_tensor(q, dtype=torch.float32, device=self.device).expand(self.num_envs, 20).clone()
        if goal_ma is not None:
            self.hand_goal_ma = torch.as_tensor(goal_ma, dtype=torch.float32, device=self.device) \
                .expand(self.num_envs, 20).clamp(0.0, self.max_goal_ma).clone()

    # ---------- 진행 ----------
    def hand_targets(self, hand_goal, hand_q, goal_ma):
        """전류 상한 흉내 (upstream physics_step 과 같은 식): 목표를 실측에서 goal_ma / kp 만큼만 앞서게 묶는다."""
        lead = goal_ma / self.kp_ma_per_rad
        return hand_q + torch.max(torch.min(hand_goal - hand_q, lead), -lead)

    def physics_step(self):
        """물리 1 step: 팔 (IK 또는 관절 목표) + 손 전류 상한 적용 후 simulate."""
        if self.flange_p is not None:
            q, _, _ = ik_world(self.flange_p, self.flange_r, self._ik_q, iters=20)
            self._ik_q = q
            arm_t = torch.tensor(q, dtype=torch.float32, device=self.device).expand(self.num_envs, 6)
        else:
            arm_t = self.arm_joint_goal
            self._ik_q = arm_t[0].cpu().numpy().astype(float)
        self.targets[:, self.arm_idx] = arm_t
        self.targets[:, self.hand_idx] = self.hand_targets(self.hand_goal, self.hand_q, self.hand_goal_ma)
        self.targets = torch.max(torch.min(self.targets, self.dof_upper), self.dof_lower)
        self.robot.set_joint_position_target_index(target=self.targets)
        if self.pin_pipette is not None:
            self.pip.write_root_pose_to_sim_index(root_pose=self.pin_pipette)
            self.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(self.num_envs, 6, device=self.device))
        self.scene.write_data_to_sim()
        self.sim.step(render=self.render)
        self.scene.update(self.dt)

    def step(self, n=1):
        for _ in range(n):
            self.physics_step()

    # ---------- 보조 ----------
    def flange_world(self):
        """env 0 의 j6_Link (위치, Rotation), env 기준."""
        p = self.body_pos(self.flange_body)[0].cpu().numpy().astype(float)
        return p, R.from_quat(self.body_quat(self.flange_body)[0].cpu().numpy().astype(float))

    def pipette_tilt_deg(self):
        _, q = self.pipette_pose()
        up = R.from_quat(q.cpu().numpy().astype(float)).apply([0.0, 0.0, 1.0])
        return np.degrees(np.arccos(np.clip(up[:, 2], -1.0, 1.0)))

