"""재파지 residual (RG, 2026-12-22) 설정. env 코드 (env_rg.py) 와 나눈 이유는 regrasp_cfg.py 와 같다 (Kit 전에 import).

시작 = 고리 (검지·엄지) 를 뗀 직후 (index_out2 끝, 쥐기 시작부터 8.0 s). 그때부터 규칙의 pick -> up -> grasp3 -> grasp4 를 빨리 감은 기준 동작 위에 residual.
시각표 RG_T (환경 변수, 쉼표): pick 램프, 유지, up 램프, 유지, grasp3 램프, 유지, grasp4 램프, 유지, 정착 [s]
  규칙 1 배 = 1.5,0.2,1.5,5.0,1.5,0.2,1.5,0.2,0 (11.6 s, R14 와 같음). 기본 = 5 s 판
"""
import os

from isaaclab.utils.configclass import configclass

from .env_cfg import Grasp3PressR14EnvCfg
from .insert_path import schedule
from .regrasp_cfg import Grasp3PressInsertEnvCfg
from .rewards import RewardsCfg, RG1Rewards, RG2Rewards

from pipet_regrasp.demo import REPO

# 목표 = 규칙 1 배의 grasp4 끝 자세 가운데 다음 규칙 동작까지 성공한 쪽 (2026-12-22, logs/rg/goal_1x.npz 2048 회: 규칙 도착 18 %, 그중 연결 성공 77 %·놓침 0. 전체는 36 %·16 %)
RG_TARGET_P = (-0.1397, -0.0310, 0.0229)
RG_TARGET_Q = (0.5176, -0.0767, 0.8521, -0.0052)
T_START = 8.0                                                            # index_out2 끝 (R14 시각표)
RULE_1X = (1.5, 0.2, 1.5, 5.0, 1.5, 0.2, 1.5, 0.2, 0.0)
FAST_5S = (0.8, 0.0, 1.0, 0.6, 0.8, 0.0, 0.8, 0.0, 1.0)
RG_T = tuple(float(x) for x in os.environ["RG_T"].split(",")) if os.environ.get("RG_T") else FAST_5S
assert len(RG_T) == 9


def reference(d):
    up = {"index_cur": 800.0, "push_deg": 15.0}
    r, t = [x for x in Grasp3PressR14EnvCfg().reference if x[0] <= T_START], T_START
    for name, a, b, o in (("pick", d[0], d[1], {}), ("up", d[2], d[3], up), ("grasp3", d[4], d[5], {}), ("grasp4", d[6], d[7] + d[8], {})):
        t += a
        r.append((round(t, 3), name, dict(o)))
        if b > 0:
            t += b
            r.append((round(t, 3), name, {k: v for k, v in o.items() if k != "push_deg"}))
    return r, round(t, 3)


_REF, T_POL = reference(RG_T)                                            # T_POL = 정책 구간 끝 (grasp4 에 정착)
_SEGS, _HAND, RG_MARKS = schedule(T_POL)


@configclass
class RG0EnvCfg(Grasp3PressInsertEnvCfg):
    """거치대부터 규칙만 (저장본용). 관측·행동 모양은 RG1 과 같다."""
    reference: list = _REF + _HAND
    t_grasp4_end: float = T_POL
    t_hold_s: float = RG_MARKS["end"] - 4.2
    policy_fingers: str = "all"
    act_three_only: bool = False
    index_rule: bool = True             # 검지 = 규칙 그대로 (12-22 실기: 학습된 검지가 피펫을 밀었다)
    dr_pos_xy_m: float = 0.005
    dr_pos_z_m: float = 0.003
    dr_yaw_deg: float = 5.0
    dr_hand_kp: tuple = (0.9, 1.1)
    dr_current: tuple = (0.9, 1.1)
    dr_tact_drop: float = 1.0           # 촉각은 정책 입력에서 뺌 (12-16 결정): 늘 0
    residual_max_rad: float = 0.3
    rg_hand_kd: tuple | None = None     # 12-28: 손 모터 감쇠 [N·m·s/rad] 범위 (기본 0.068 고정). env·관절마다 reset 때 뽑는다
    rg_hand_jf: tuple | None = None     # 12-28: 손 모터 안쪽 정지 마찰 [N·m] 범위 (기본 0.0186 고정)
    rg_pinky_ma: float | None = None    # 12-28: 정책 구간 새끼 4 관절 전류 상한 [mA] (기본 None = 300). 실기에서 새끼가 피펫에 막혀 300 mA 로 포화하는 것 줄이기


@configclass
class RG1EnvCfg(RG0EnvCfg):
    """1 단계: 고리 뗀 직후 -> 5 s. 성공 = 끝 rg_hold_s 동안 손 안 피펫 6DoF 가 규칙 끝 자세 (pose_target) 에서 rg_tol 안."""
    rewards: RewardsCfg = RG1Rewards()
    h2_snapshot: str = os.path.join(REPO, "logs", "rg", "snap_rg.pt")
    h3_force_n: float = 0.0
    h3_torque_nm: float = 0.0
    h3_resample_s: float = 1.0
    h3_on_prob: float = 0.0
    h3_k_start: int | None = None
    pose_from_s: float = T_START
    pose_target_p: tuple | None = RG_TARGET_P
    pose_target_q: tuple | None = RG_TARGET_Q
    pose_tol_mm: float = 10.0
    pose_tol_deg: float = 10.0
    rg_tail: bool = False               # True = 정책 뒤 다음 규칙 동작까지 (2 단계, 평가)
    rg_fade_s: tuple = (1.0, 0.25)      # 정책 끝 1.0 s 전부터 residual 을 줄여 0.25 s 전에 0 -> 넘길 때 손 목표 = 규칙 grasp4 그대로
    rg_hold_s: float = 0.5
    rg_tols: tuple = ((10.0, 10.0), (5.0, 5.0))   # (mm, deg) 난이도
    rg_up_rate: float = 0.7
    rg_eval_level: int = 0              # 평가는 늘 10 mm · 10 deg (5 mm · 5 deg 는 따로 적는다)
    rg_noz_mm: float = 5.0              # 연결 성공: 노즐 xy
    rg_noz_deg: float = 5.0             #           피펫 축 기울기
    rg_noz_hold_s: float = 0.8
    rg_center: tuple = (0.4101, 0.2093)  # 규칙 1 배로 팁 위에 왔을 때 노즐 xy 중앙 [m]
    rg_fail_deg: float = float(os.environ.get("RG_FAIL_DEG", "70"))   # 목표 자세를 새로 뽑을 때만 999
    rg_desync: bool = False
    rg_friction: tuple = (0.8, 1.2)     # 피펫 마찰 (env 마다 고정)


@configclass
class RG2EnvCfg(RG1EnvCfg):
    """2 단계: 1 단계 + 다음 규칙 동작 (rdy_tip_insert -> 팁 위 -> 풀었다 다시 쥐기). 성공 = 끝 0.8 s 동안 노즐 5 mm · 5 deg 안."""
    rewards: RewardsCfg = RG2Rewards()
    rg_tail: bool = True
    rg_tols: tuple = ((10.0, 10.0),)    # 5 mm · 5 deg 로 조이지 않는다: 1 단계 끝이 목표에 1 mm 로 모여도 노즐은 6 mm 치우쳤다 (12-22) -> 노즐이 정하게 여유를 둔다
    rg_desync: bool = True              # 학습 첫 에피소드를 무작위로 잘라 env 마다 다른 단계에 있게 (정책이 쉬는 8 s 만 든 배치가 생기지 않게)
