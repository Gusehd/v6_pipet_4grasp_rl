"""재파지 (G 계열) 와 규칙 동작 env 의 설정. env 코드와 나눈 이유: 설정은 Kit 이 켜지기 전에 import 된다 —
여기서 env.py (isaaclab.envs, pxr) 를 부르면 Kit 이 켜질 때 USD 가 두 번 올라가 죽는다 (free(): invalid pointer, 2026-12-04)."""
import os

from isaaclab.utils.configclass import configclass

from pipet_regrasp.demo import REPO

from .env_cfg import Grasp3PressH1sHoldEnvCfg, Grasp3PressR14EnvCfg
from .insert_path import T_GRASP4_END, schedule
from .rewards import G1Rewards, RewardsCfg

SEGS, HAND, MARKS = schedule()


@configclass
class Grasp3PressInsertEnvCfg(Grasp3PressH1sHoldEnvCfg):
    """task `Pipet-Insert-Rule-Direct-v0`. 시각 [s] 은 쥐기 시작부터 (앞에 내려오기 2 초)."""
    reference: list = [r for r in Grasp3PressR14EnvCfg().reference if r[0] <= T_GRASP4_END] + HAND
    t_hold_s: float = MARKS["end"] - 4.2                                 # 닫기 1.7 + 들기 2.5 = 4.2
    pose_from_s: float = MARKS["end"]


@configclass
class RegraspEnvCfg(Grasp3PressInsertEnvCfg):
    """task `Pipet-Regrasp-G1-Direct-v0`: 3지 12 관절."""
    rewards: RewardsCfg = G1Rewards()
    action_mode: str = "delta"
    delta_max_rad: float = 0.05
    g_range_rad: float = 0.4            # 손 목표는 시작 목표에서 이만큼 안에서만
    g_s: float = 8.0                    # 에피소드 [s]
    g_hold_s: float = 1.0               # 성공: 마지막 이 시간 동안 계속 범위 안
    g_tol_mm: float = 2.0
    g_tol_deg: float = 5.0
    g_levels_mm: tuple = (0.0, 2.0, 5.0, 10.0)
    g_up_rate: float = 0.7
    g_level0: int = 0
    g_eval_r_mm: float = 5.0            # 평가는 늘 이 반경 (학습 난이도와 상관없이 비교할 수 있게)
    g_fail_tilt_deg: float = 35.0
    g_fail_z_mm: float = 40.0
    h2_snapshot: str = os.path.join(REPO, "logs", "regrasp", "snap_ready.pt")
    h3_force_n: float = 0.0
    h3_torque_nm: float = 0.0
    h3_resample_s: float = 1.0
    h3_on_prob: float = 0.0
    h3_k_start: int | None = None
    dr_hand_kp: tuple = (0.9, 1.1)
    dr_current: tuple = (0.9, 1.1)
    dr_tact_drop: float = 0.3           # 채널마다 30 % 는 에피소드 내내 0 (실기 촉각은 자주 문턱 아래)
    g_xy_obs: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.observation_space += 2
        self.state_space += 2


@configclass
class RegraspAllEnvCfg(RegraspEnvCfg):
    """task `Pipet-Regrasp-G1All-Direct-v0`: 손 20 관절."""
    policy_fingers: str = "all"
    act_three_only: bool = False
