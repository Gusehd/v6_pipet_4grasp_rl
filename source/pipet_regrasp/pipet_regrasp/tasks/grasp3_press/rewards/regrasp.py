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


@configclass
class RG1Rewards(RewardsCfg):
    """RG 1 단계 (2026-12-22 사용자 승인, 계획서 artifact 7cXMCb1BRjNPi5EEJa8y1P): 규칙 재파지 (11.5 s) 를 5 s 로 줄인 기준 동작 위 residual.
    손 안 피펫을 규칙 끝 자세로 + 전류·열은 처음부터 (사용자: "최대한"). 열은 두 갈래: 매 step 작은 벌점 (규칙이면 에피소드 합 약 -1) 과
    성공했을 때만 주는 효율 보너스 (12-17 P4Hs: 성공을 팔아 전류를 아끼지 못하게)."""
    name: str = "RG1"
    succ_reward: float = 5.0
    fail_penalty: float = 3.0
    w_pose_pos: float = 0.04
    pose_pos_scale_m: float = 0.003
    w_pose_rot: float = 0.02
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 5.0
    w_inhand_vel: float = 0.005
    w_action_rate: float = 0.001
    heat_lambda: float = 0.15            # 규칙 1 배 수준 (H 0.074) 이면 5 s 합 약 -1.1
    w_eff_bonus: float = 3.0
    heat_H_rule: float = 0.074           # 규칙 1 배 (11.6 s) 의 H, logs/rg/base_1x.log. 5 s 로 줄인 규칙은 0.044
    heat_p: float = 1.0


@configclass
class RG2Rewards(RewardsCfg):
    """RG 2 단계: 1 단계 + 다음 규칙 동작 (rdy_tip_insert -> 팁 위로 -> 다시 쥐기) 끝의 노즐로 연결 성공을 판정."""
    name: str = "RG2"
    succ_reward: float = 8.0
    fail_penalty: float = 3.0
    w_pose_pos: float = 0.04
    pose_pos_scale_m: float = 0.003
    w_pose_rot: float = 0.02
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 5.0
    w_inhand_vel: float = 0.005
    w_action_rate: float = 0.001
    heat_lambda: float = 0.15            # 규칙 1 배 수준 (H 0.074) 이면 5 s 합 약 -1.1
    w_eff_bonus: float = 3.0
    heat_H_rule: float = 0.074           # 규칙 1 배 (11.6 s) 의 H, logs/rg/base_1x.log. 5 s 로 줄인 규칙은 0.044
    heat_p: float = 1.0
    w_rg_pose_ok: float = 2.0
    w_rg_noz: float = 2.0
