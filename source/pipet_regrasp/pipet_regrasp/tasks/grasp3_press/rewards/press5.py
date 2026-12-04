"""보상 설계 — 5 지 누르기 계열 (정책이 손 20 관절로 쥐고 버튼까지 누른다. 학습 T<n>, S<n>).

설계마다 쓰는 항을 모두 적는다 (적지 않은 항은 0). 앞 설계에서 바뀐 것과 그 근거는 docstring 에.
쓰는 환경 (env_cfg): R1 = 기본 (Grasp3PressEnvCfg) / R2 = R2, R2-PolicyClick / R3 … R6 = 같은 이름 / R7 = R7, R8, R9, R10 / R11 = R11, R12, R13, R14
"""
from isaaclab.utils.configclass import configclass

from .cfg import RewardsCfg


@configclass
class R1Rewards(RewardsCfg):
    """처음 설계 (2026-11-18 direct_v6fr, PLAN 3 절). 성공 10 + shaping 0.05 x 3."""
    name: str = "R1"
    succ_reward: float = 10.0
    w_contact3: float = 0.05
    w_pre_dist: float = 0.05
    pre_dist_scale_m: float = 0.01
    w_tilt: float = 0.05


@configclass
class R2Rewards(RewardsCfg):
    """R2 (2026-11-20 MDP 검토, 사용자 결정). R1 에서:
      1. 실패 벌점 − 5 (성공 보상의 절반) + 남은 step 의 발열 벌점: λ 가 커도 '놓아 버리기' 가 이득이 되지 않게
      2. shaping 축소 0.05 x 3 -> 0.01 x 3: step 당 최대 0.02 x 135 step = 2.7 (예전 0.1 x 115 = 11.5 는 성공 보상 10 보다 컸다)
      3. 딸깍 구간 버튼 깊이 0.02 (새 성공 기준 10 mm 1 초에서 baseline 0 % 라): 35 step x 0.02 = 최대 0.7"""
    name: str = "R2"
    succ_reward: float = 10.0
    fail_penalty: float = 5.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.01
    w_pre_dist: float = 0.01
    pre_dist_scale_m: float = 0.01
    w_tilt: float = 0.01
    w_click_depth: float = 0.02


@configclass
class R3Rewards(RewardsCfg):
    """R3 (2026-11-21 사용자 결정). 근거: T4·T5 (R2) 모두 버튼 깊이가 50 회 1.9 mm -> 200 회 0.1 mm 아래로 떨어져 '꽉 쥐고 버튼은 건드리지 않는'
    정책으로 수렴 (T5: 성공 0 %, 버튼 0.02 mm). R2 는 누르다 실패하면 −5, 다 눌러도 깊이 보상은 최대 0.7 이라 안 누르는 쪽이 안전했다. R2 에서:
      1. 버튼 깊이 0.02 -> 0.3: 딸깍 구간 35 step 을 다 누르면 10.5
      2. 딸깍 구간 실패 벌점 5 -> 0: 누르다 실패하는 것이 안 누르는 것보다 나쁘지 않게 (그 전 구간의 실패는 그대로 −5)
      3. 엄지 거리 0.01 -> 0.1, 길이 눈금 1 cm -> 3 cm: T5 끝에서 이 항의 에피소드 합이 0.0005 (엄지가 약 8 cm 떨어짐) 라 1 cm 눈금으로는 기울기가 없다
      4. 성공 10 -> 30: shaping 합 (최대 약 25) 보다 크게"""
    name: str = "R3"
    succ_reward: float = 30.0
    fail_penalty: float = 5.0
    fail_penalty_click: float | None = 0.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.01
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 0.3


@configclass
class R4Rewards(RewardsCfg):
    """R4 (2026-11-21) = R3 + 미리 누르면 벌점 0.3. 근거: T6 (R3) 은 99 % 에피소드에서 버튼을 11.9 mm 까지 누르지만 성공 0 %.
    닫자마자 눌러 끝까지 누르고 있어 딸깍 구간 시작 때 이미 7.0 mm 눌려 있다 -> 성공 조건 '시작 때 5 mm 미만' 에 걸린다 (엄지 거리 보상이 엄지를 일찍 끌어온 결과).
    0.3 = 깊이 보상과 같은 크기 (딸깍 전 100 step 을 다 누르고 있으면 −30)."""
    name: str = "R4"
    succ_reward: float = 30.0
    fail_penalty: float = 5.0
    fail_penalty_click: float | None = 0.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.01
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 0.3
    w_pre_press: float = 0.3


@configclass
class R5Rewards(RewardsCfg):
    """R5 (2026-11-21) = R4 + 누르는 동안 버티기. 근거: T7 (R4) 평가: 딸깍 구간에 12 mm 를 1.63 초 누르지만 성공 0 %. 눌린 동안 피펫이 손 안에서
    15.9 mm·5.2° 밀리고 (기준 5 mm·5°), 3지 중 2 개 이상 접촉은 16.9 % 만 통과. R4 에서:
      1. 밀림 벌점 0.3: 기준의 1 배 밀리면 step 당 −0.3 (딸깍 구간 35 step)
      2. 조건이 모두 맞는 step 에 +0.5 (1 초 = 20 step 이면 +10)
      3. 3지 접촉 0.01 -> 0.1"""
    name: str = "R5"
    succ_reward: float = 30.0
    fail_penalty: float = 5.0
    fail_penalty_click: float | None = 0.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.1
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 0.3
    w_pre_press: float = 0.3
    w_click_slip: float = 0.3
    w_click_ok: float = 0.5


@configclass
class R6Rewards(RewardsCfg):
    """R6 (2026-11-21 사용자: 영상의 손 떨림이 심함) = R5 + 행동 변화율 벌점 1.0 (행동이 한 step 에 0.5 씩 튀면 −0.25).
    같이 바뀐 구성 (env_cfg R6): 행동 저역 통과 0.5, 전류 상한 켬. T11 은 이 값을 3.0 으로 올려 돌렸다 (hydra 인자)."""
    name: str = "R6"
    succ_reward: float = 30.0
    fail_penalty: float = 5.0
    fail_penalty_click: float | None = 0.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.1
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 0.3
    w_pre_press: float = 0.3
    w_click_slip: float = 0.3
    w_click_ok: float = 0.5
    w_action_rate: float = 1.0


@configclass
class R7Rewards(RewardsCfg):
    """R7 (2026-11-22 사용자: T11 에서 더 부드럽게) = R6 (T11 의 값: 변화율 3.0) + 떨림 전용 벌점. T11 은 변화율 벌점을 키우자 누르는 순간의 반동을
    덜 잡아 성공률이 내려갔다 (96.9 -> 85.8 %). 그래서 변화율은 그대로 두고:
      1. 행동 2 차 차분 3.0: 한 방향으로 움직이는 것은 벌점 없음, 왔다 갔다 할 때만
      2. 유지 구간 손 관절 속도 0.2: 가만히 들고 있어야 하는 구간의 떨림
    R8 (내려오기)·R9 (단계를 나눈 쥐기)·R10 (실물 기준 모션) 환경도 이 설계를 쓴다 (T16·T17 은 hydra 인자로 값을 바꿔 돌렸고 그 값이 R11 이 됐다)."""
    name: str = "R7"
    succ_reward: float = 30.0
    fail_penalty: float = 5.0
    fail_penalty_click: float | None = 0.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.1
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 0.3
    w_pre_press: float = 0.3
    w_click_slip: float = 0.3
    w_click_ok: float = 0.5
    w_action_rate: float = 3.0
    w_action_acc: float = 3.0
    w_hold_speed: float = 0.2


@configclass
class R11Rewards(RewardsCfg):
    """R11 (2026-11-24, 학습 T19·S19) — 실물 기준 모션 (에피소드 503 step) + 빨리 감기에 맞춘 값. 앞선 학습에서 굳은 자리를 하나씩 막은 결과:
      - 성공 30 -> 100, 3지 접촉 0.1 -> 0.02: 에피소드가 길어져 매 step 받는 3지 접촉 보상의 합이 성공 보상을 넘었다 -> 누르지 않고 쥐고만 있었다 (T16)
      - 조건 충족 0.5 -> 1.0, 깊이 0.3 -> 1.0
      - 밀림 벌점 0.3 -> 0.1, 실패 벌점 5 -> 10 (딸깍 구간도 0 -> 10): 딸깍 구간 밀림 벌점 합 (−14 ~ −17) 이 실패 벌점보다 커서 딸깍 전에 끝내는 쪽이 이득일 수 있었다 (T18)
      - 부드러움 벌점 (변화율·2 차 차분·유지 구간 속도) 0: 탐색 잡음만으로 벌점 합이 성공 보상을 덮는다. 누르기를 배운 뒤 이어받아 넣는다. 유지 구간에는 계속 움직인다
      - 빠른 성공 덤 0.1 x 아낀 step (빨리 감기, 성공 즉시 종료와 함께)
    R12 (정책은 들기 뒤부터)·R13 (형상 랜덤화)·R14 (기준 동작을 실기 실행에 맞춤) 환경도 이 설계를 쓴다."""
    name: str = "R11"
    succ_reward: float = 100.0
    w_fast: float = 0.1
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    fail_heat_remaining: bool = True
    w_contact3: float = 0.02
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    w_tilt: float = 0.01
    w_click_depth: float = 1.0
    w_pre_press: float = 0.3
    w_click_slip: float = 0.1
    w_click_ok: float = 1.0
