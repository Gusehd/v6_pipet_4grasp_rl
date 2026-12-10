"""재파지 (G 계열) 보상 설계. 노즐을 목표 원 중심에, 수직으로, 놓치지 않고 (2026-12-04)."""
from isaaclab.utils.configclass import configclass

from .cfg import RewardsCfg


@configclass
class G1Rewards(RewardsCfg):
    """G1 (2026-12-04, 계획서 1 차). 토크 벌점은 성공한 뒤에 넣는다."""
    name: str = "G1"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    w_noz_xy: float = 1.0
    w_noz_tilt: float = 0.4
    w_noz_in: float = 0.5
    w_noz_z: float = 0.1
    w_inhand_vel: float = 0.05
    w_action_rate: float = 0.01


@configclass
class G2Rewards(RewardsCfg):
    """G2 (2026-12-07, 2nd sprint skill 1 B′): 1 차 G1rs 의 1/10 값을 기본으로 + 보수적 촉각 중앙 쥐기 보상 (D1).
    w_tact_center 0.005 / step = noz_xy 최대의 5 %, 에피소드 내내 받아도 0.8 (성공 2.0 보다 작다)."""
    name: str = "G2"
    succ_reward: float = 2.0
    fail_penalty: float = 1.0
    w_noz_xy: float = 0.1
    w_noz_tilt: float = 0.04
    w_noz_in: float = 0.05
    w_noz_z: float = 0.01
    w_inhand_vel: float = 0.005
    w_action_rate: float = 0.001
    w_tact_center: float = 0.005


@configclass
class Hold3Rewards(RewardsCfg):
    """skill 2 (2026-12-07): 시작 노즐 자세 지키기 (env_hold3: g_e 옆 mm, g_th 기울기 변화 deg, g_dz 축 밀림 mm).
    크기는 G2 (1 차 교훈: 작게) 수준. 엄지·검지 다시 닿음 벌점 (아이디어 7), 시작 목표에서 허용 구간 밖 벌점 (8)."""
    name: str = "S2H"
    succ_reward: float = 2.0
    fail_penalty: float = 1.0
    w_noz_xy: float = 0.1
    noz_fine_mm: float = 0.5
    noz_coarse_mm: float = 3.0
    w_noz_tilt: float = 0.04
    noz_tilt_free_deg: float = 0.3
    noz_tilt_scale_deg: float = 1.0
    w_noz_in: float = 0.05
    w_noz_z: float = 0.05
    w_inhand_vel: float = 0.005
    w_action_rate: float = 0.001
    w_ti_contact: float = 0.02
    w_pose_dead: float = 0.01
    pose_dead_rad: float = 0.1
