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
