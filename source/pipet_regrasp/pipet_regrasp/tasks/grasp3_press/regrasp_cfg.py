"""재파지 (G 계열) 와 규칙 동작 env 의 설정. env 코드와 나눈 이유: 설정은 Kit 이 켜지기 전에 import 된다 —
여기서 env.py (isaaclab.envs, pxr) 를 부르면 Kit 이 켜질 때 USD 가 두 번 올라가 죽는다 (free(): invalid pointer, 2026-12-04)."""
import os

from isaaclab.utils.configclass import configclass

from pipet_regrasp.demo import REPO

from .env_cfg import Grasp3PressH1sHoldEnvCfg, Grasp3PressR14EnvCfg
from .insert_path import T_GRASP4_END, schedule
from .rewards import G1Rewards, G2Rewards, Hold3Rewards, RewardsCfg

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
    g_release_s: float = 0.0            # 2026-12-07: > 0 이면 재파지 (g_s) 뒤 규칙으로 엄지·검지를 이 시간 동안 3지 자세로 되돌린다
    g_settle_s: float = 0.0             # 떼기 뒤 대기. 성공 판정은 끝 g_hold_s (= 이 대기) 동안
    g_check_ready: bool = True          # 저장본 시각이 규칙 동작의 ready 인지 확인 (skill 2 는 재파지 끝 저장본이라 끔)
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
    g_xy_once: bool = False             # 2026-12-07: True 면 정책 관측의 (dx, dy) = 에피소드 시작 때 값 고정, 지금 남은 값은 priv (teacher) 로. student 로 옮기려면 필요

    def __post_init__(self):
        super().__post_init__()
        self.observation_space += 2
        self.state_space += 4 if self.g_xy_once else 2


@configclass
class RegraspAllEnvCfg(RegraspEnvCfg):
    """task `Pipet-Regrasp-G1All-Direct-v0`: 손 20 관절."""
    policy_fingers: str = "all"
    act_three_only: bool = False


@configclass
class RegraspAllConsEnvCfg(RegraspAllEnvCfg):
    """task `Pipet-Regrasp-G2All-Direct-v0` (2026-12-07, 2nd sprint skill 1 teacher B′): 손 20 관절, 보수적 촉각 (패드 중앙 0.5, 30°),
    1 차에서 hydra 로 준 값 (보상 1/10, delta 0.02) 을 기본으로, 센서 중앙 쥐기 보상 (D1). 재파지 8 초 + 규칙 떼기 1 초 + 대기 1 초, 성공은 떼고 난 뒤."""
    rewards: RewardsCfg = G2Rewards()
    delta_max_rad: float = 0.02
    tactile_model: str = "conservative"
    tact_r_frac: float = 0.5
    tact_cone_deg: float = 30.0
    g_xy_once: bool = True              # student (처음 한 번만 dx, dy) 로 옮길 수 있게
    g_release_s: float = 1.0            # 2026-12-07 사용자: skill 1 에 떼기 포함 (떼면 노즐이 중앙 3.3 mm 밀림, hold3_baseline)
    g_settle_s: float = 1.0


@configclass
class Hold3EnvCfg(RegraspEnvCfg):
    """task `Pipet-Hold3-S1-Direct-v0` (2026-12-07, 2nd sprint skill 2 teacher): 엄지·검지를 뗀 뒤 3지 (12 관절) 로 외력을 버틴다 (env_hold3).
    시작 = scripts/regrasp_snapshots_end.py 저장본 (skill 1 끝 + 규칙 떼기). 외력 크기는 실측 전 가정값 (계획서)."""
    rewards: RewardsCfg = Hold3Rewards()
    h2_snapshot: str = os.path.join(REPO, "logs", "regrasp", "snap_hold3.pt")
    g_check_ready: bool = False
    delta_max_rad: float = 0.02
    g_range_rad: float = 0.3            # 뗀 자세 + 잔차 (아이디어 2): 시작 목표 ±0.3 rad 안에서만
    g_s: float = 4.0
    g_hold_s: float = 3.5               # 외력이 켜지는 동안 (시작 0–0.5 초 뒤) 내내
    g_tol_mm: float = 1.0               # 옆
    g_tol_deg: float = 2.0              # 기울기 변화
    h_axial_tol_mm: float = 3.0         # 축 방향 밀림 (꽂는 깊이만 바뀜)
    g_fail_z_mm: float = 20.0
    g_fail_tilt_deg: float = 20.0
    g_levels_mm: tuple = (0.0, 0.0, 0.0, 0.0)   # 난이도 칸 수만 쓴다 (목표 이동 없음). 난이도 = 아래 외력 상한의 칸
    g_eval_r_mm: float = 0.0
    h_kind_p: tuple = (0.5, 0.2, 0.3)   # 꽂기 / 돌리기 / 일반 (사용자 12-07)
    h_axial_n: tuple = (2.0, 5.0, 10.0, 15.0)
    h_twist_nm: tuple = (0.01, 0.02, 0.04, 0.05)
    h_general_n: tuple = (1.0, 2.0, 4.0, 5.0)
    h_cone_deg: float = 15.0
    h_onset_s: float = 0.5
    h_ramp_s: float = 0.5
    h_twist_period_s: float = 1.0
    h_twist_up_n: float = 1.0
    h_ti_contact_n: float = 1.0         # 엄지·검지가 피펫을 이 힘 넘게 누르면 "다시 닿음" (뗀 뒤에도 엄지가 중앙 0.5 N 닿아 있어서 1 N)
    h3_on_prob: float = 0.0
    h3_resample_s: float = 1.0e4
    g_xy_once: bool = True
    tactile_model: str = "conservative"
    tact_r_frac: float = 0.5
    tact_cone_deg: float = 30.0
