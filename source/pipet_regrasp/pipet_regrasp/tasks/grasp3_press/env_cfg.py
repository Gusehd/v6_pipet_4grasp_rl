import os
"""grasp3_press 설정 (PLAN 2–3 절): 환경의 구성 (시간·행동·관측·종료·랜덤화). 시간·계수는 모두 실험 변수 - 바꾸면 결과에 적는다.

보상은 여기 없다 (2026-11-25): 설정 class 마다 `rewards = <설계>()` 한 줄로 rewards/ 의 설계 하나를 가리킨다 (rewards/__init__.py).
한눈에 보기·비교: `python scripts/show_rewards.py`. hydra 로 바꿀 때는 `env.rewards.<이름>=<값>`."""
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.sim import RigidBodyMaterialCfg, SimulationCfg
from isaaclab.utils.configclass import configclass

from pipet_regrasp.scene_cfg import LAB, SIM, PipetSensorSceneCfg

from .rewards import J20Rewards, P4FRewards, P4GRewards, P4GcRewards, P4HRewards, P4HbRewards, P4HcRewards, P4HdRewards, P4Hd3Rewards, P4Hd4Rewards, P4HeRewards, P4HhRewards, P4HrRewards, P4HsRewards, P4Hs6Rewards, P4Hs0Rewards, P4HtRewards, P4Ht2Rewards, P4HtnRewards, P4HtrRewards, P4HtpRewards, P4Ht0Rewards, P4Ht4iRewards, P4Ht4hRewards, P4HtRRewards, P4HtR2Rewards, P4HtR2hRewards, P4RRewards, PTRewards
from .rewards import H1bRewards, H1dRewards, H1jRewards, H1kRewards, H1lRewards, H1q2Rewards, H1qRewards, H1Rewards, H2cRewards, H2fRewards, H2Rewards, H2tRewards, H3Rewards, H3TRewards, O2Rewards, P4Rewards, R1Rewards, R2Rewards, R3Rewards, R4Rewards, R5Rewards, R6Rewards, R7Rewards, R11Rewards, RewardsCfg

_DT = 1.0 / LAB["physics_hz"]                     # 120 Hz (configs/sim_lab.yaml)
_DECIMATION = int(round(LAB["physics_hz"] / SIM["control_hz"]))   # 정책 20 Hz -> 6


# 카메라 뷰 (env 원점 기준 eye, lookat). 2026-11-20 사용자: 피펫 버튼과 손 동작이 잘 보이게.
# 들어 올린 뒤 피펫 헤드 = (0.62, 0.11, 0.47), 거치대에 있을 때 = (0.65, 0.135, 0.32). 이젝터 패들은 (-0.83, -0.55, 0) 쪽으로 나와 있고
# 손바닥은 헤드의 -y 쪽, 엄지는 패들의 +y 쪽에서 내려온다 (scripts/diag_thumb_paddle.py 로 확인).
#   button: 패들 위쪽 비스듬히 - 패들 윗면과 엄지 끝이 내려오는 것 (기본)
#   side  : 패들 옆 - 버튼이 눌리는 깊이
#   wide  : 손·피펫·거치대 전체 (쥐고 드는 과정)
VIEWS = {
    "button": ((0.43, 0.20, 0.66), (0.615, 0.105, 0.455)),
    "side": ((0.47, 0.37, 0.52), (0.615, 0.105, 0.455)),
    "wide": ((0.25, 0.50, 0.62), (0.62, 0.10, 0.38)),
}


@configclass
class Grasp3PressEnvCfg(DirectRLEnvCfg):
    # ---------- 시간 (PLAN 2 절) ----------
    # 내려오기 (2026-11-23 사용자): 손이 거치대에서 떨어진 위 (approach_dz_m) 에서 수직으로 내려와 approach 에 선 뒤 쥔다. 0 = 예전 (approach 에서 시작)
    t_approach_s: float = 0.0
    approach_dz_m: float = 0.28     # demo_1 home 이 approach 바로 위 28 cm (자세 같음, movel). cup 거치대면 기운 피펫 축 방향으로
    approach_side_m: tuple = (-0.04, -0.015)  # 내려오는 동안 옆으로 떨어져 있는 거리 (피펫 좌표 x, y). -x = 손바닥 쪽 = 영상에서 오른쪽 (layout.approach_offset)
    approach_side_frac: float = 0.35  # 내려오기 시간 중 마지막 이 비율은 옆으로 붙는 단계 (그 앞은 내려오는 단계)
    approach_free: bool = False     # False = 내려오는 동안 정책 행동을 쓰지 않는다 (손 = ready 그대로; 2026-11-23 사용자: 접근 중에는 피펫에 닿지 않게)
    grasp_axis_m: float = 0.0       # 쥐는 자리 (approach) 를 피펫 축 방향으로 옮김 [m]. 음수 = 손이 아래로 = 거치대를 그만큼 높인 것과 같다 (2026-11-23 사용자: 걸이가 검지에 걸쳐지게 약 1 cm)
    lift_axis_m: float = 0.0        # cup 거치대: 들기 처음에 피펫 축 방향으로 이만큼 먼저 뽑는다 (0 = 바로 demo_1 lifting 으로 직선 + slerp)
    lift_axis_frac: float = 0.0     # 들기 시간 중 축 방향 뽑기에 쓰는 비율
    t_close_s: float = 1.5          # 손 닫기 (팔 approach 정지)
    t_lift_s: float = 2.0           # 들기 (팔 approach -> lifting, demo_1 경로)
    t_hold_s: float = 1.5           # 유지 (엄지를 누를 자세로)
    # 딸깍 시험 구간 (정책 정지). configs/click.yaml 의 click_time_s (0.5) + hold_s (1.0) 보다 길게.
    # 2026-11-20 사용자 성공 기준 (1 cm 깊이 1 초 유지) 으로 0.75 -> 1.75 (에피소드 5.75 -> 6.75 s, 정책 step 115 -> 135)
    t_click_s: float = 1.75
    # episode_length_s 는 __post_init__ 에서 위 합으로

    decimation = _DECIMATION
    episode_length_s = 6.75
    action_space = 20
    # 관측 (2026-11-19 asymmetric): actor 114 = 실기에서 아는 값 (손 관절각·각속도·목표·토크, 힘 센서 13 전체 접촉력, 진행도, 직전 행동)
    # critic 145 = actor + 특권 정보 (힘 센서 피펫 접촉만, 피펫 위치·자세·속도, 버튼 변위, 엄지 끝->이젝터). 배포 때 critic 은 버린다.
    # asym_obs = False 면 예전 (actor = critic = 132, direct_v6fr 재생용)
    asym_obs: bool = True
    # 촉각 센서 13 개를 actor 관측에 넣는 방식. None = configs/sim_lab.yaml tactile.obs (기본 binary: 접촉 여부 0/1, 2026-11-21 사용자).
    # "force" = 접촉력 [N] x 0.1 (T3 까지). 예전 checkpoint 를 재생·평가할 때는 env.tactile_obs=force 를 붙인다
    tactile_obs: str | None = None
    # 촉각 지수 이동 평균의 시간 상수 [s]. None = configs/sim_lab.yaml tactile.ema_tau_s. 0 = 끔 (T15 까지의 checkpoint 재생·평가는 env.tactile_ema_s=0)
    tactile_ema_s: float | None = None
    observation_space = 114
    # RMA / HORA (2026-11-20, pipet_regrasp/rl/rma.py): asym_obs 일 때 관측 묶음 priv (특권 15) 와 hist (관절 이력) 도 낸다
    hist_len: int = 30              # 이력 길이 [정책 step] = 1.5 s. step 마다 [관절각 20, 목표 20] (HORA propHistoryLen 30)
    state_space = 145

    # 마찰은 configs/sim_lab.yaml (1.0). 기본 0.5 로는 demo 걸이 들기가 실패한다 (TODO L2 표)
    sim: SimulationCfg = SimulationCfg(dt=_DT, render_interval=_DECIMATION,
                                       physics_material=RigidBodyMaterialCfg(static_friction=LAB["friction"],
                                                                             dynamic_friction=LAB["friction"]))
    scene: PipetSensorSceneCfg = PipetSensorSceneCfg(num_envs=1024, env_spacing=SIM["env_spacing_m"], replicate_physics=True)
    # 영상·화면 카메라: env 0 의 손·피펫 (--video 는 --num_envs 1 로: 이웃 env 로봇이 가림)
    viewer: ViewerCfg = ViewerCfg(eye=VIEWS["button"][0], lookat=VIEWS["button"][1], origin_type="env", env_index=0,
                                  resolution=(1280, 720))

    # ---------- 행동 (PLAN 3 절) ----------
    # 기본값 = 2026-11-18 direct_v6fr 학습 설정 (play/평가가 hydra 인자 없이도 같은 설정이 되도록. 예전엔 delta 로 재생돼 영상이 틀렸음)
    action_mode: str = "residual"   # "delta": 목표 += a x delta_max  /  "residual": 목표 = 참조(t) + a x residual_max
    delta_max_rad: float = 0.05
    residual_max_rad: float = 0.3
    # 행동 저역 통과 (2026-11-21, R6): 쓰는 행동 = ema x 새 행동 + (1 − ema) x 직전에 쓴 행동. 1.0 = 끔
    action_ema: float = 1.0
    # 참조 손 궤적 (residual 모드와 baseline): (시각 s, 손 자세 이름, {옵션}). 옵션: bend3 = 중지·약지·소지 J2–J4 추가 [deg],
    # thumb = 엄지만 이 자세로. 키프레임 사이는 5 차 램프. baseline = residual 모드 + 행동 0.
    # 2026-11-18 A 안 (사용자 결정): 걸이로 들고 손 안에서 옮기는 대신, 거치대에서 처음부터 골 자세 쪽으로 쥐고 든다.
    # direct_goal = configs/hand_poses.yaml (scripts/search_direct_grasp.py 로 찾음). 팔은 1.5–3.5 s 에 든다.
    # 예전 (demo_1 걸이 순서): ready -> grasp0 (1.5) -> grasp0 (3.5) -> grasp2+bend3 15 (4.0) -> +thumb rdy_push_tip (4.5)
    reference: list = [
        (0.0, "ready", {}),
        (1.5, "direct_goal", {}),
        (5.0, "direct_goal", {}),
    ]
    # 딸깍 구간 (마지막 t_click_s) 을 누가 움직이나 (2026-11-21 사용자 결정):
    #   "script": 정책 정지, configs/click.yaml 대로 엄지 한 관절만 굽힘 (예전)
    #   "policy": 정책이 계속 손 20 관절을 움직인다. 참조 = 스크립트 딸깍 x click_ref_scale, 보정 범위 = residual_max_click_rad.
    #             성공 판정·밀림 기준 (딸깍 구간 시작 때의 손 안 자세)·엄지 전류 800 mA·엄지 8 N 제외는 같다. 진행도 = step / 135
    # 근거: 패들 7 가지 x 엄지 자세 2048 가지 탐색에서 스크립트 딸깍은 10 mm 1 초 성공 0 (configs/sim_lab.yaml pipette_variants 주석)
    # 정책이 움직이는 손가락 (2026-11-21 사용자, O 계열): "all" = 20 관절 / "three" = 중지·약지·소지 12 관절만.
    # "three" 면 엄지·검지 (행동 0–7) 는 행동을 무시하고 참조 (티칭 동작) 그대로 간다. 행동 차원은 20 그대로 (앞 8 개는 버림)
    policy_fingers: str = "all"
    click_mode: str = "script"
    click_ref_scale: float = 1.0
    relax_deg: float = 1.5          # 참조 키프레임 "relax" 가 네 손가락을 푸는 각도 (demo 손 deg, motion_sequence_core.py RELAX_DEG)
    click_ref_thumb: str | None = None   # 손 자세 이름: 딸깍 참조가 J3 램프 대신 엄지 4 관절을 이 자세로 옮긴다 (click_mode "policy" 만, R9)
    residual_max_click_rad: float = 0.5
    # 전류 상한을 쓸지 (2026-11-21 사용자: 학습이 안 되면 전류 상한을 빼고 학습). False 면 손 목표를 그대로 서보에 보낸다
    # -> 토크는 서보 강성 2.32 N·m/rad x 각도 차이, 토크 한계 0.92 N·m 에서만 잘린다. hand_current_ma·dr_current·딸깍 엄지 800 mA 는 효과 없음
    use_current_limit: bool = True
    hand_current_ma: float = 300.0  # 손 전류 상한 (upstream baseline_current_ma). 딸깍 때 엄지만 click.yaml thumb_current_ma

    # ---------- 보상 ----------
    # 설계 하나를 가리킨다 (rewards/press5.py, hold3.py). 값을 여기서 덮어쓰지 않는다 — 다른 보상이 필요하면 rewards/ 에 설계를 새로 만든다
    rewards: RewardsCfg = R1Rewards()
    tau_ref_nm: float = 0.34        # 토크 눈금 = 300 mA 상당 (upstream configs/sim.yaml 주석). 관측의 토크와 발열 보상이 같이 쓴다

    # GPU 접촉 patch 버퍼. 손가락 자기 충돌 + convex decomposition 이면 기본 (163840) 이 4096 env 에서 넘쳐 접촉이 빠진다
    # ("Patch buffer overflow ... at least 204800", 2026-11-18). env.__init__ 에서 PhysxCfg 로 넣는다
    # (isaaclab_physx 를 설정 모듈이나 __post_init__ 에서 import 하면 Kit 시작 전이라 멈추거나 죽는다)
    gpu_max_rigid_patch_count: int = 2**20

    # 웹 3D 보기 (viser, 2026-11-19): 영상 녹화 없이 브라우저에서 바로 본다. play.py ... env.viser=true
    # 이 PC 안에서만 열린다 (127.0.0.1). 원격: ssh -L 8080:localhost:8080 후 http://localhost:8080
    viser: bool = False
    viser_port: int = 8080
    viser_max_envs: int = 16

    # ---------- 도메인 랜덤화 (2026-11-19, ROADMAP 7 단계). 기본은 모두 끔 ----------
    # 피펫·거치대는 고정 물체라 못 옮긴다 -> 로봇 받침을 반대로 옮겨 '손 기준 피펫 위치' 를 바꾼다 (팔 경로는 관절 공간이라 로봇 전체가 강체로 같이 움직임)
    dr_pos_xy_m: float = 0.0        # 로봇 받침 x, y ± [m] (= 피펫이 손 기준으로 반대로 어긋남)
    dr_pos_z_m: float = 0.0         # 높이 ±
    dr_yaw_deg: float = 0.0         # 피펫 축 (세로) 둘레 회전 ± — 이젝터 패들이 엄지를 보는 방향이 바뀜
    dr_btn_k: tuple = (1.0, 1.0)    # 이젝터 스프링 강성 배율 (log 균등) — 누르는 힘 상·중·하
    dr_hand_kp: tuple = (1.0, 1.0)  # 손 서보 강성 배율 (log 균등)
    dr_current: tuple = (1.0, 1.0)  # 손 전류 상한 배율
    dr_obs_noise: float = 0.0       # actor 관측의 관절각·속도·토크에 더하는 가우스 잡음 std (정규화된 관측 단위)
    dr_obs_delay: int = 0           # actor 관측의 센서 값 (관절각·속도·토크·촉각) 지연 0..n 정책 step (env 마다 reset 때 뽑음)
    dr_obs_delay_fixed: bool = False  # True 면 모든 env 가 정확히 dr_obs_delay step 늦다 (평가용, 2026-11-30 1차조언 2.4: 0..n 무작위면 n=1 평가에서 절반만 늦음)
    # 촉각 랜덤화 (2026-11-29 밤: 실기 쥐기 압력 상승 +9–45 hPa < sim 문턱 41 hPa 환산 -> 실기 촉각은 대부분 0). actor (와 그 안의 π3) 의 0/1 촉각만
    dr_tact_scale: tuple | None = None   # (lo, hi): env·채널마다 문턱 x 배율 (log 균등). 평가에서 고정 배율은 (x, x)
    dr_tact_drop: float = 0.0            # env·채널마다 이 확률로 그 에피소드 내내 0 (끊김). 1.0 = 촉각 전부 0
    # 보수적 촉각 (2026-12-07 사용자: 실기 센서는 패드 중앙에, 수직에 가까운 힘이어야 읽힌다 -> sim 1 이면 실기도 1 이 되게).
    # "net" = 예전 (센서 body 의 전체 접촉력 크기). "conservative" = 피펫 접촉만, 접촉점이 패드 중심에서 정규화 반지름 tact_r_frac 안,
    # 접촉 법선이 패드 법선에서 tact_cone_deg 안일 때 그 수직 성분 (pipet_regrasp.tactile_pads). 중심 근처 (r_frac ~ near_frac) 는 step 마다 확률 tact_near_p 로 넣는다
    tactile_model: str = "net"
    tact_r_frac: float = 0.5
    tact_cone_deg: float = 30.0
    tact_near_frac: float = 1.5
    tact_near_p: float = 0.0

    # ---------- 종료 (PLAN 2 절) ----------
    min_lift_m: float = 0.10        # 들기 끝난 뒤 피펫 높이가 시작보다 이만큼 안 올라가 있으면 실패 (낙하)
    max_tilt_deg: float = 60.0      # 들기 끝난 뒤 기울기
    max_finger_force_n: float = 8.0 # 손가락 접촉력이 이 값을 max_force_s 넘게 계속 넘으면 실패
    max_force_s: float = 0.5

    # ---------- 2026-11-24: 촉각 센서 배치, 빨리 감기, 성공 즉시 종료 (기본은 예전 그대로) ----------
    tactile_layout: str = "s13"     # "s13": 손가락 마디 패드 2 개씩 + 손바닥 3 (T17 까지) / "p18": 실기 채널 순서 18 개 (손끝 패드 포함, scene_cfg.TACTILE18)
    warp_max: int = 0               # > 0 이면 행동이 21 개: 21 번째 = 빨리 감기 (들기 뒤 ~ 딸깍 전, 한 step 에 최대 warp_max step 을 더 넘김)
    success_ends: bool = False      # 성공 판정이 나면 에피소드를 바로 끝낸다
    # 12-21 P4HtR (사용자: 누른 뒤 다음 규칙 모션 (거치대 걸기) 시작 상태로 돌려놓기). ret_s > 0 이면 누르기 ret_press_s 뒤에 복귀 ret_s 초를 붙인다 (에피소드도 그만큼 길어짐).
    # 복귀: 엄지 목표 -> 시작 목표 (rdy_push_tip, step 당 free_delta), 3지 참조 -> 누르기 시작 참조 (ret_ramp_s), 엄지 전류 300 mA.
    # 성공 = 누르기 성공 그리고 끝 ret_hold_s 동안 계속 (손 안 피펫 자세 오차 < ret_tol_mm·deg, 손 목표 - 시작 목표 최대 < ret_tol_j_deg). 기본 0 = 끔 (예전 그대로)
    ret_s: float = 0.0
    ret_press_s: float = 4.0
    ret_ramp_s: float = 0.5
    ret_hold_s: float = 1.0
    ret_tol_mm: float = 6.0
    ret_tol_deg: float = 6.0
    ret_tol_j_deg: float = 5.0
    prog_n_act: int | None = None   # 진행도 분모의 n_act (None = 지금 n_act). 이어 학습 때 예전 눈금 (684) 을 두면 복귀 구간에서 진행도가 1 을 넘는다
    # 12-22 깔때기 측정 (사용자: 정책 끝 상태가 다음 규칙 동작에서 먹히는지 재기). tail_s > 0 이면 복귀 (ret_s) 끝 뒤에 규칙 뒷부분 tail_seq 를 재생 (정책 행동 무시,
    # 실패 종료 끔 = 끝까지 돌림), 에피소드도 tail_s 만큼 길어짐. 평가 전용. tail_seq = ((자세 이름 또는 "hold", 초), ...), demo_1.yaml 순서 (팔 이동은 hold 로 대신)
    tail_s: float = 0.0
    tail_seq: tuple = (("hold", 1.0), ("rdy_push_button", 1.0), ("regrasp1", 1.0), ("regrasp0", 1.0), ("hold", 1.0))
    ret_rule: bool = False          # 12-21 P4Ht3cR3: True 면 복귀 구간 손 목표 20 관절 = 규칙 (누르기 끝 목표 -> 시작 목표 램프), 정책 행동 무시
    index_rule: bool = False        # 12-22: 검지 4 관절 정책 행동 0 (목표 = 시작 rdy_push_tip). 실기 검지 밀기 대책. 평가만이면 env INDEX_RULE=1
    policy_from_lift: bool = False  # True 면 정책은 들기가 끝난 뒤부터 움직인다 (접근·쥐기·들기는 기준 동작 그대로)
    # 넘겨 밀기 (키프레임 옵션 push_deg) 의 규칙 값 = motion_sequence_full.V6Hand.wait_arrive 기본값: 도착 허용 3°, 멈춤 판정 0.3° / 0.3 초, 한 번에 1.5°
    # 마찰을 부위별로 (2026-11-24 사용자: 센서 패드는 고무라 다른 link 보다 마찰이 높다). None = 전역 값 (configs/sim_lab.yaml friction, 지금 1.0) 그대로.
    # PhysX 는 두 물체의 마찰 계수를 평균한다 -> 패드-피펫 = (friction_pad + friction_pipette) / 2
    friction_pad: float | None = None       # 촉각 패드 18 개 (scene_cfg.TACTILE18: 손끝 Link05, 마디 패드 S01-S10, 손바닥 패드 3)
    friction_link: float | None = None      # 손의 나머지 link (플라스틱·금속)
    friction_pipette: float | None = None   # 피펫 (본체·버튼·캡)
    relax_thumb_actual: bool = False   # relax 때 엄지 목표 = 그 순간의 실제 자세 (실기 relax_fingers 와 같다). False = 참조 자세 그대로 (R10·R11)
    click_ref_all: bool = False        # 딸깍 참조를 엄지만이 아니라 20 관절 모두 click_ref_thumb 자세로 (실기 push_tip)
    push_tol_deg: float = 3.0
    push_move_deg: float = 0.3
    push_stall_steps: int = 6
    push_step_deg: float = 1.5
    # ---------- 2026-11-25: 3지만 학습하는 계열 (O2) 용 옵션 (기본은 예전 그대로) ----------
    act_ti_only: bool = False       # True 면 행동이 8 개 = 엄지·검지 8 관절뿐 (H2, 2026-11-27: 3지는 고정 π3 가 env 안에서 움직인다). 관측의 직전 행동도 8 개
    contact_points_per_prim: int = 32   # 보수적 촉각 센서 (pc_<패드>) 의 env 당 접촉점 버퍼. 넘치면 "Incomplete contact data" 경고와 함께 접촉점이 버려진다 (P4G 2048 env 에서 넘침, 2026-12-09)
    succ_depth_only: bool = False   # True 면 성공 = 이젝터 pressed_m 이상을 hold_s 동안 (밀림·3지 접촉 조건 없음. H2: 6DoF 유지는 π3 와 작은 보상 항이 맡는다)
    act_four_only: bool = False     # True 면 행동이 16 개 = 검지·중지·약지·소지 16 관절 (policy_fingers "four", 2026-12-08 P4 4지 파지). 관측의 직전 행동도 16 개
    act_thumb_only: bool = False    # True 면 행동이 4 개 = 엄지 4 관절 (πT, 2026-12-08: 4지 16 관절은 env 안의 고정 π4 가 움직인다, env_pt.py). 관측의 직전 행동도 4 개
    residual_thumb_scale: float = 1.0   # 엄지 4 관절의 residual 범위 배율 (πT: 시작 자세가 옛 정답에서 떨어져 있어 엄지가 버튼을 찾아가야 한다)
    pt_pit: str | None = None       # P4R: 고정 πT (PT teacher export, 입력 = [πT 관측 103, priv 15]). 주면 엄지 = πT (규칙 아님)
    pt_pi4: str | None = None       # πT: 고정 π4 (rsl_rl RMA teacher 를 export 한 TorchScript, 입력 = [π4 관측 115, priv 15])
    residual_index_scale: float = 1.0   # 검지 4 관절의 residual 범위 배율 (P4: 기준 동작에서 펴져 있는 검지가 피펫까지 감아 쥘 수 있게)
    act_three_only: bool = False    # True 면 행동이 12 개 = 중지·약지·소지 12 관절뿐 (policy_fingers "three" 와 같이 쓴다). 관측의 직전 행동도 12 개
    # ---------- 2026-11-26: 손 안 6DoF 정답값 (H 계열). None = 안 씀 ----------
    pose_target_p: tuple | None = None   # 손바닥 (rh_Palm) 기준 피펫 root 위치 [m]
    pose_target_q: tuple | None = None   # 같은 좌표의 피펫 자세 (x, y, z, w)
    pose_tol_mm: float = 5.0        # 유효 범위 (지표 pose_in_range): 위치 오차 < tol 이고 자세 오차 < tol_deg
    pose_tol_deg: float = 5.0
    pose_from_s: float = 0.0        # 오차를 보상·지표에 넣기 시작하는 시각 (쥐기 시작 기준, reference 의 시각과 같은 눈금)
    # 엄지·검지 동작 다양화 (H1HoldVar, 2026-11-27 사용자: 누르기 모션이 늘 같으니 여러 가지로 바꿔 외란을 다양하게). pose 구간 (pose_from_s 뒤) 에만, env 마다 reset 때 뽑음
    ti_var: bool = False
    ti_var_frac: float = 0.8        # 다양화를 쓰는 env 비율 (나머지는 원래 모션 그대로)
    ti_jitter_deg: float = 12.0     # 엄지·검지 8 관절 목표에 더하는 고정 오프셋 ± [deg] (0.5 초에 걸쳐 들어감) -> 누르는 자세·방향이 바뀜
    ti_speed: tuple = (0.6, 1.5)    # 누르기 (딸깍 참조 램프) 속도 배율
    ti_wiggle_deg: float = 8.0      # 기다리는 동안 엄지·검지가 꼼지락: 관절마다 진폭 0..이 값 [deg] 의 사인
    ti_wiggle_hz: tuple = (0.5, 2.0)
    pipette_shapes: int = 0         # > 0 이면 형상이 다른 피펫 real_s0 … 를 env 마다 돌아가며 놓는다 (env i -> 변형 i % n). scene 복제를 못 쓴다 (replicate_physics False)

    def __post_init__(self):
        n_tact = 18 if self.tactile_layout == "p18" else 13
        n_warp = 1 if self.warp_max > 0 else 0
        n_a = 4 if self.act_thumb_only else 8 if self.act_ti_only else (12 if self.act_three_only else (16 if self.act_four_only else 20))
        self.action_space = n_a + n_warp
        self.observation_space = 81 + n_a + n_tact + n_warp              # 관절각·속도·목표·토크 80 + 촉각 + 진행도 1 + 직전 행동 20 (3지만이면 12) (+ 직전 빨리 감기)
        self.state_space = self.observation_space + n_tact + 18          # critic = actor + 특권 (센서별 피펫 접촉력 + 피펫 상태 18)
        if not self.asym_obs:
            self.observation_space, self.state_space = 132, 0
        if self.pipette_shapes > 0:                                      # 형상 랜덤화 (2026-11-24 사용자): 변형 USD 여러 개를 env 마다 다르게
            import isaaclab.sim as sim_utils
            from pipet_regrasp.scene_cfg import USD_DIR
            names = ["pipette_real_s%d" % i for i in range(self.pipette_shapes)]
            sp = self.scene.pipette.spawn
            self.scene.pipette.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=[os.path.join(USD_DIR, n, n, n + ".usda") for n in names], random_choice=False,
                activate_contact_sensors=sp.activate_contact_sensors, articulation_props=sp.articulation_props, collision_props=sp.collision_props)
            self.scene.replicate_physics = False
        self.episode_length_s = self.t_approach_s + self.t_close_s + self.t_lift_s + self.t_hold_s + self.t_click_s + self.ret_s + self.tail_s
        if self.tactile_model == "conservative":                         # 접촉점·센서 자세가 있어야 한다 (pc_<센서> 필터 센서)
            from pipet_regrasp.scene_cfg import TACTILE18
            assert self.tactile_layout == "p18", "보수적 촉각은 p18 배치만"
            for b in TACTILE18:
                sc = getattr(self.scene, "pc_" + b)
                sc.track_contact_points, sc.track_pose, sc.max_contact_data_count_per_prim = True, True, self.contact_points_per_prim


@configclass
class Grasp3PressR2EnvCfg(Grasp3PressEnvCfg):
    """R2 (2026-11-20 MDP 검토, 사용자 결정). task `Pipet-Grasp3Press-R2-Direct-v0`.
    구성 (환경·관측·행동·성공 판정) 은 기본과 같고 보상만 다르다 -> rewards/press5.py R2Rewards."""
    rewards: RewardsCfg = R2Rewards()


@configclass
class Grasp3PressR2PolicyClickEnvCfg(Grasp3PressR2EnvCfg):
    """R2 보상 + 딸깍 구간도 정책이 움직임 (2026-11-21 사용자 결정). task `Pipet-Grasp3Press-R2-PolicyClick-Direct-v0`.
    관측·행동 차원은 같다. 정책 step 100 -> 135, 딸깍 구간의 보정 범위 0.5 rad."""
    click_mode: str = "policy"


@configclass
class Grasp3PressR3EnvCfg(Grasp3PressR2PolicyClickEnvCfg):
    """R3 (2026-11-21 사용자 결정). task `Pipet-Grasp3Press-R3-Direct-v0`. 구성은 R2-PolicyClick 에서 전류 상한만 뺀다
    (2026-11-21 사용자: '이번에 전류 한계는 빼고 진행'. 토크는 0.92 N·m 한계에서만 잘린다). 보상 -> rewards/press5.py R3Rewards."""
    rewards: RewardsCfg = R3Rewards()
    use_current_limit: bool = False


@configclass
class Grasp3PressR4EnvCfg(Grasp3PressR3EnvCfg):
    """R4 (2026-11-21). task `Pipet-Grasp3Press-R4-Direct-v0`. 구성은 R3 와 같다. 보상 (미리 누르면 벌점) -> rewards/press5.py R4Rewards."""
    rewards: RewardsCfg = R4Rewards()


@configclass
class Grasp3PressR5EnvCfg(Grasp3PressR4EnvCfg):
    """R5 (2026-11-21). task `Pipet-Grasp3Press-R5-Direct-v0`. 구성은 R4 와 같다. 보상 (누르는 동안 버티기) -> rewards/press5.py R5Rewards."""
    rewards: RewardsCfg = R5Rewards()


@configclass
class Grasp3PressR6EnvCfg(Grasp3PressR5EnvCfg):
    """R6 (2026-11-21 사용자: 영상의 손 떨림이 심함, 전류 상한 되돌리기). task `Pipet-Grasp3Press-R6-Direct-v0`. R5 에서 바뀐 구성:
      1. 행동 저역 통과 0.5: 손 목표가 한 step 에 반만 따라간다 (20 Hz 에서 시상수 약 0.07 초)
      2. 전류 상한 켬 (T9 와 같음)
    보상 (행동 변화율 벌점) -> rewards/press5.py R6Rewards. 지표: task/action_rate (행동 변화율), task/joint_speed (손 관절 속도 크기)"""
    rewards: RewardsCfg = R6Rewards()
    action_ema: float = 0.5
    use_current_limit: bool = True


@configclass
class Grasp3PressR7EnvCfg(Grasp3PressR6EnvCfg):
    """R7 (2026-11-22 사용자: T11 에서 더 부드럽게). task `Pipet-Grasp3Press-R7-Direct-v0`. R6 에서 바뀐 구성: 행동 저역 통과 0.3 (T11 의 값).
    보상 (떨림 전용 벌점) -> rewards/press5.py R7Rewards. 지표: task/action_acc"""
    rewards: RewardsCfg = R7Rewards()
    action_ema: float = 0.3


@configclass
class Grasp3PressR8EnvCfg(Grasp3PressR7EnvCfg):
    """R7 + 위에서 내려와 접근 (2026-11-23 사용자: 손은 거치대에서 떨어진 곳에서 시작해 위에서 아래로 접근한 뒤 쥔다, rule-based 와 같게).
    task `Pipet-Grasp3Press-R8-Direct-v0`. 거치대는 configs/sim_lab.yaml holder_model: cup (피펫 10° 기울기) 과 함께 쓴다.
    에피소드 8.75 초 = 175 step: 내려오기 2.0 (옆으로 떨어져 내려옴 1.3 + 옆으로 붙음 0.7) / 닫기 1.5 / 들기 2.0 / 유지 1.5 / 딸깍 1.75. 보상은 R7 그대로."""
    t_approach_s: float = 2.0


@configclass
class Grasp3PressR9EnvCfg(Grasp3PressR8EnvCfg):
    """R8 + 단계를 나눈 쥐기 (2026-11-23 사용자). task `Pipet-Grasp3Press-R9-Direct-v0`, 거치대 holder_model: back (뒷면 지지, 헤드만 열림).
    거치대가 피펫 뒷면을 다 받치고 있어 처음에는 엄지·검지로만 잡을 수 있다. 엄지의 역할이 바뀌는 것이 핵심:
      1. 내려오기 2.0 s (손 ready, 정책 행동 0)
      2. 걸어 쥐기 1.5 s: demo_1 grasp0 — 검지가 걸이 밑으로, 엄지는 위에서 받침, 중지·약지·소지는 벌려 거치대를 비킴
      3. 들기 2.0 s: grasp0 그대로 거치대에서 뽑아 올림
      4. 감싸 쥐기 1.0 s: direct_goal 의 3지 (손끝을 더 만 자세) - 10° — 지지가 3지로 넘어감. 엄지는 아직 받침 (grasp0)
         (키운 피펫 big 기준. grasp2 + 3지 -12° 보다 손 안 퍼짐이 작다: 축 방향 2.3°, 걸이 방향 7.8°. 0° 는 힘 초과로 절반이 끝남)
      5. 엄지 떼기 0.6 s (엄지 = ready) -> 누를 자리로 0.8 s (direct_goal 의 엄지)
      6. 유지 0.6 s, 그다음 딸깍 1.75 s
    에피소드 10.25 초 = 205 step. 기준 동작은 실물 demo_1 순서 (grasp0 -> lifting -> grasp1/2 -> ... -> rdy_push_tip -> push_tip) 를 줄인 것.
    **미해결 (2026-11-23)**: 기준 동작의 누르기는 0 mm. 걸이에 걸어 든 피펫은 손 안에서 머리가 손바닥 쪽으로 약 30° 쓰러져 있어
    (누르기가 되던 직접 쥐기 대비, 손바닥 좌표 quat xyzw (-0.74, -0.22, -0.63, -0.03) vs (-0.61, -0.03, -0.77, -0.05)) 엄지 끝이 패들에서 약 80 mm 떨어지고,
    엄지가 헤드를 지나지 않고는 패들 윗면에 닿지 못한다. 3지 굽힘을 바꿔도 이 각도는 안 바뀐다. demo_1 은 이 사이에 재파지 (index_out … grasp4) 가 있다.
    보상은 R7 그대로."""
    t_hold_s: float = 3.0
    reference: list = [
        (0.0, "ready", {}),
        (1.5, "grasp0", {}),
        (3.5, "grasp0", {}),
        (4.5, "direct_goal", {"bend3": -10.0, "thumb": "grasp0"}),          # 3지 감싸기 (손끝을 말아 그립 아래를 손바닥으로 당김), 엄지는 아직 받침
        (5.1, "direct_goal", {"bend3": -10.0, "thumb": "ready"}),           # 엄지 떼기
        (5.9, "direct_goal", {"bend3": -10.0, "thumb": "direct_goal"}),     # 엄지를 누를 자리로
        (6.5, "direct_goal", {"bend3": -10.0, "thumb": "direct_goal"}),
    ]


@configclass
class Grasp3PressR10EnvCfg(Grasp3PressR9EnvCfg):
    """기준 동작 = 실물 규칙 기반 동작 그대로 (2026-11-23 사용자가 준 motion_sequence_core.py: demo_1 에서 버튼을 누르는 데 필요한 동작만 남긴 것.
    팔이 다가가는 높이·위치는 그대로 쓰고 손동작만 학습한다. 실물에서 거의 90 % 성공). task `Pipet-Grasp3Press-R10-Direct-v0`.
    손 자세마다 ms 동안 5 차 곡선으로 움직이고 0.2 초 정착 (실물과 같다). 시각은 쥐기 시작부터 [s]:
      1. 집기          grasp0 1.5 (검지 갈고리) -> 팔 lifting 2.0 -> grasp1 0.5 -> grasp2 0.5 (3 지 파지)
      2. 손 안 올리기   index_out 1.5 -> index_out2 0.5 -> pick 1.5 -> up 1.5 (검지 800 mA 로 피펫을 밀어 올림, 1.2 초 유지) -> grasp3 1.5 -> grasp4 1.5
      3. 고쳐 잡기      rdy_tip_insert 1.5 (400 mA) -> relax 1.0 (네 손가락을 실제 자세에서 1.5° 풂, 300 mA) -> rdy_tip_insert 1.0 (400 mA)
                       (실기 기록: 이 '풀었다 다시 쥐기' 가 없으면 엄지가 버튼을 빗나간다)
      4. 옆으로        팔 lifting -> press (y -50 mm): sim 에서는 뺐다 (손목 방향이 같고 누르기와 무관), 그 시간 0.5 초만 기다린다
      5. 누르기        rdy_push_tip 1.0 -> 딸깍 = push_tip 0.5 (엄지 800 mA, 엄지 J2 30° -> 90°)
    실물과 다른 점: wait_arrive 의 push_deg (멈춘 관절 목표를 15° 더 넘겨 밂) 없음, 팔 속도는 추정.
    에피소드 2.0 + 1.7 + 2.0 + 17.7 + 1.75 = 25.15 초 = 503 step."""
    t_close_s: float = 1.7
    t_hold_s: float = 17.7
    click_ref_thumb: str | None = "push_tip"
    approach_side_m: tuple = (0.0, 0.0)    # 실물: home -> approach 는 28 cm 수직 하강 (옆으로 비키지 않는다)
    reference: list = [
        (0.0, "ready", {}),
        (1.5, "grasp0", {}), (3.7, "grasp0", {}),
        (4.2, "grasp1", {}), (4.4, "grasp1", {}),
        (4.9, "grasp2", {}), (5.1, "grasp2", {}),
        (6.6, "index_out", {}), (6.8, "index_out", {}),
        (7.3, "index_out2", {}), (7.5, "index_out2", {}),
        (9.0, "pick", {}), (9.2, "pick", {}),
        (10.7, "up", {"index_cur": 800.0}), (12.1, "up", {"index_cur": 800.0}),
        (13.6, "grasp3", {}), (13.8, "grasp3", {}),
        (15.3, "grasp4", {}), (15.5, "grasp4", {}),
        (17.0, "rdy_tip_insert", {"cur": 400.0}), (17.2, "rdy_tip_insert", {"cur": 400.0}),
        (18.2, "relax", {}),
        (19.2, "rdy_tip_insert", {"cur": 400.0}), (19.9, "rdy_tip_insert", {"cur": 400.0}),
        (20.9, "rdy_push_tip", {}), (21.4, "rdy_push_tip", {}),
    ]


@configclass
class Grasp3PressR11EnvCfg(Grasp3PressR10EnvCfg):
    """R10 (실물 기준 모션) + 2026-11-24 사용자 요청 세 가지. task `Pipet-Grasp3Press-R11-Direct-v0`.
      1. 촉각 18 개 (실기와 같다: 손가락마다 손끝 P1 + 마디 P2·P3, 손바닥 3) -> 관측 120 = 80 + 촉각 18 + 진행도 1 + 직전 행동 20 + 직전 빨리 감기 1
      2. 빨리 감기: 행동 21 번째로 기준 동작의 시각을 한 step 에 최대 warp_max step 더 넘긴다 (들기가 끝난 뒤 ~ 딸깍 전).
         기준 동작의 중간 절차 (손 안 올리기·고쳐 잡기) 를 정책이 필요한 만큼만 거치고 누르기로 갈 수 있다. 행동 0 = 기준 동작 그대로 (25 초)
      3. 성공 판정이 나면 바로 끝 (+ 보상의 빠른 성공 덤) -> 빨리 누를수록 이득 (감가율로도 이른 성공이 유리하다)
    종료 값 (힘·기울기 한계) 은 T17 에서 쓴 것. 보상 -> rewards/press5.py R11Rewards (R12·R13·R14 도 같은 설계)."""
    rewards: RewardsCfg = R11Rewards()
    tactile_layout: str = "p18"
    warp_max: int = 4
    success_ends: bool = True
    max_finger_force_n: float = 25.0     # 기준 동작의 엄지가 11-14 N (assumed)
    max_tilt_deg: float = 75.0           # 누를 때 피펫이 약 45-60° 눕는다


@configclass
class Grasp3PressR12EnvCfg(Grasp3PressR11EnvCfg):
    """R11 + 정책은 들어 올린 뒤부터 (2026-11-24 사용자: 계속 안 되면 피펫으로 접근하는 것은 규칙 기반으로 하고, 들어 올린 뒤 버튼 누르기까지만 학습).
    task `Pipet-Grasp3Press-R12-Direct-v0`. 내려오기·쥐기 (grasp0)·들기는 기준 동작 그대로 (새 피펫 위치에서 들기 256 / 256), 정책 행동·진행도는 들기 끝 (정책 step 114) 부터.
    탐색 잡음이 쥐기·들기를 흔들지 않으므로 학습 처음부터 손 안 조작과 누르기만 배운다. 대신 쥐는 방법은 정책이 못 바꾼다."""
    policy_from_lift: bool = True


@configclass
class Grasp3PressR13EnvCfg(Grasp3PressR11EnvCfg):
    """R11 + 피펫 형상 랜덤화 (2026-11-24 사용자: 피펫 헤드 형상과 버튼 크기 (길이·폭) 를 다양하게 해서 학습). task `Pipet-Grasp3Press-R13-Direct-v0`.
    scripts/build_pipette_real.py --shapes 8 이 만든 변형 real_s0 … real_s7 (0 번 = 기준 모양) 을 env 마다 돌아가며 놓는다:
    헤드 폭 45 ± 3 mm, 앞으로 뻗은 길이 ± 3.5 mm, 아랫면·윗면 높이 ± 1.5 mm, 캡 길이 31.6 ± 3 mm, 캡 폭 20 ± 2 mm (범위는 assumed). 걸이·그립·노즐은 그대로.
    관측·행동은 R11 과 같아 T19 teacher 에서 이어받을 수 있다. 엄지 -> 누르는 점 (특권 관측·거리 보상) 은 env 마다의 캡 길이로 계산한다."""
    pipette_shapes: int = 8


@configclass
class Grasp3PressR14EnvCfg(Grasp3PressR11EnvCfg):
    """R11 + 기준 동작을 실기 스크립트의 실제 실행에 맞춤 (2026-11-24). task `Pipet-Grasp3Press-R14-Direct-v0`.
    실기에서 내 기준 동작 (--zero-action, R11 시각표) 은 두 번 모두 엄지가 캡이 아니라 헤드 앞 (화면) 에 놓였다 (엄지 J2 38° 에서 막힘). 같은 날 같은 세팅에서
    원래 motion_sequence_core.py 는 62° 에서 누른다 (run_20261124_155600). 두 기록을 겹치면 (scripts/compare_real_logs.py) pick 까지 관절각이 같고,
    `up` 뒤부터 달라진다 (grasp3 에서 엄지 J2 5°, rdy_tip_insert 부터 검지 J0 7-9°; 압력도 성공 실행은 약지 P2·검지 P3, 내 실행은 엄지 P1). 내 기준 동작에 없던 것:
      1. `up` 뒤 hand.wait_arrive(push_deg=15) + 1 초 대기: 실기에서 약 4 초 동안 검지 J0 36.2 -> 37.7°, 엄지 J0 70.0 -> 67.8° 로 더 간다. 내 것은 up 을 1.4 초만 유지
      2. 들기 시간: 실기 팔은 20 cm 를 2.5 초에 든다. 내 시각표는 2.0 초로 잡아 팔이 아직 올라가는 중에 grasp1 을 시작했다
      3. relax 때 엄지 목표 = 실제 자세 (스크립트의 relax_fingers: 엄지가 밀던 힘이 풀린다). R10·R11 은 엄지를 참조 자세에 둬서 계속 밀었다
      4. 누르기 자세 push_tip 을 20 관절 모두에 (약지·소지 J3 +10°)
    자세마다의 시간은 R11 과 같다 (실기 기록과 일치: 5 차 곡선 ms + 정착 0.2 초). 시각 [s] 은 쥐기 시작부터, 실기 기록 (grasp0 시작 = 0) 과 0.05 초 안으로 같다.
    남은 차이: 팔 press 이동 (옆으로 50 mm, 그 시간 1.3 초만 기다림), push_tip 의 엄지 J2·J3 목표가 sim 관절 한계 (81°, 80°) 로 잘림 (실기 스크립트는 90°).
    에피소드 기준 2.0 + 1.7 + 2.5 + 22.0 + 1.75 = 29.95 초 = 599 step (빨리 감기로 줄일 수 있다)."""
    t_lift_s: float = 2.5
    t_hold_s: float = 22.0
    relax_thumb_actual: bool = True
    click_ref_all: bool = True
    reference: list = [
        (0.0, "ready", {}),
        (1.5, "grasp0", {}), (4.2, "grasp0", {}),                         # 들기 1.7 - 4.2
        (4.7, "grasp1", {}), (4.9, "grasp1", {}),
        (5.4, "grasp2", {}), (5.6, "grasp2", {}),
        (7.1, "index_out", {}), (7.3, "index_out", {}),
        (7.8, "index_out2", {}), (8.0, "index_out2", {}),
        (9.5, "pick", {}), (9.7, "pick", {}),
        (11.2, "up", {"index_cur": 800.0, "push_deg": 15.0}), (16.2, "up", {"index_cur": 800.0}),   # 넘겨 밀기 4 초 + 대기 1 초 (실기 11.24 - 16.20)
        (17.7, "grasp3", {}), (17.9, "grasp3", {}),
        (19.4, "grasp4", {}), (19.6, "grasp4", {}),
        (21.1, "rdy_tip_insert", {"cur": 400.0}), (21.3, "rdy_tip_insert", {"cur": 400.0}),
        (22.3, "relax", {}),
        (23.5, "rdy_tip_insert", {"cur": 400.0}), (25.0, "rdy_tip_insert", {"cur": 400.0}),     # 23.7 - 25.0 = 팔 press 이동 시간
        (26.0, "rdy_push_tip", {}), (26.2, "rdy_push_tip", {}),
    ]


@configclass
class Grasp3PressO2EnvCfg(Grasp3PressR14EnvCfg):
    """3지만 학습 (2026-11-25 사용자: 엄지와 검지는 규칙 기반 동작 그대로, 중지·약지·소지만 학습해서 피펫을 잘 잡고 있게 —
    엄지·검지의 동작을 잘 받쳐 주고 전력 효율적으로). task `Pipet-Grasp3Press-O2-Direct-v0`. 5 지를 모두 학습하는 R11·R14 와 따로 둔다 (O 계열, O1 = R7 + policy_fingers=three).
    기준 동작 = R14 (실기 motion_sequence_core.py 의 실제 실행에 맞춘 시각표·넘겨 밀기·relax·push_tip). R14 와 다른 구성:
      1. 행동 12 개 = 중지·약지·소지 12 관절의 보정 (± 0.3 rad, 딸깍 구간도 0.3). 엄지·검지 8 관절은 참조 (규칙 기반) 그대로 — 전류 상한 (검지 800 mA 밀어 올리기 등) 도 그대로
      2. 정책은 들기가 끝난 뒤부터 (policy_from_lift): 내려오기·걸어 쥐기 (grasp0)·들기 동안은 3지도 규칙 기반 (거치대를 비켜 벌린 자세) 그대로
      3. 빨리 감기 없음 (warp_max 0): 엄지·검지 동작의 시각표를 바꾸지 않는다. 에피소드는 기준 29.95 초 = 599 step (성공하면 바로 끝)
      4. 관측 111 = 관절각·속도·목표·토크 80 (20 관절 모두 — 엄지·검지가 무엇을 하는지 봐야 받쳐 줄 수 있다) + 촉각 18 + 진행도 1 + 직전 행동 12. critic 147
    성공 판정·종료 조건은 R14 와 같다. 보상 -> rewards/hold3.py O2Rewards (발열, 손 안 흔들림, 엄지 거리는 누르기 직전부터).
    지표: task/torque_sum_three_nms (3지 토크 합), task/torque_sum_ti_nms (엄지·검지), task/inhand_spin (들기 뒤 손 안 피펫 각속도 평균)."""
    rewards: RewardsCfg = O2Rewards()
    policy_fingers: str = "three"
    act_three_only: bool = True
    policy_from_lift: bool = True
    warp_max: int = 0
    residual_max_click_rad: float = 0.3



# H 계열 정답 6DoF (2026-11-26, scripts/h1_target.py): S_O2_three 1024 평가에서 성공한 에피소드가 '누른 순간' 의 손바닥 기준 피펫 자세.
# 위치 = 중앙, 자세 = 평균. 유효 범위 = 그 분포의 p90 반경. 엄지·검지 누르기 모션은 늘 같으므로 이 자세면 규칙 기반 엄지가 누른다
# 결과 (2026-11-26 18:30, 성공 633 / 1024, 누른 순간 = 딸깍 시작 + 0.25 s): 성공 분포의 정답 대비 퍼짐 중앙 1.8 mm / 1.7°, p90 3.3 mm / 3.5°.
# 그 전 단계의 S_O2_three 자세는 정답에서 멀다: 들기 끝 39 mm / 30°, 손 안 조작 중 27-80 mm, rdy_tip_insert 19-24 mm / 25-33°, 딸깍 시작 4.5 mm / 3.1°
H1_TARGET_P: tuple = (-0.1477, -0.0388, 0.0022)
H1_TARGET_Q: tuple = (0.4436, -0.0015, 0.8903, 0.1031)
H1_TOL_MM: float = 3.3
H1_TOL_DEG: float = 3.5


@configclass
class Grasp3PressH1HoldEnvCfg(Grasp3PressO2EnvCfg):
    """H1-hold (2026-11-26 사용자 1 차 목표: 엄지·검지가 무슨 일을 해도 손 안 피펫 6DoF 를 정해진 정답값에 붙잡아 두는 3지 정책).
    task `Pipet-Grasp3Press-H1Hold-Direct-v0`. 대비책 변형 = '정답에서 버티기': 순서는 O2 (= R14 기준 동작) 그대로라 고쳐 잡기 (rdy_tip_insert) 까지는
    규칙 기반 손 안 조작이 피펫을 옮기고, 그 뒤 (relax -> 엄지·검지 누르기 준비 -> 누르기) 동안 3지가 정답 자세에 붙잡는다.
    행동·관측은 O2 와 같다 (행동 12, 관측 111). 보상 -> rewards/hold3.py H1Rewards (6DoF 오차만). 성공 즉시 종료 끔 (끝나면 유지 보상이 끊김)."""
    rewards: RewardsCfg = H1Rewards()
    success_ends: bool = False
    pose_target_p: tuple | None = H1_TARGET_P
    pose_target_q: tuple | None = H1_TARGET_Q
    pose_tol_mm: float = H1_TOL_MM
    pose_tol_deg: float = H1_TOL_DEG
    pose_from_s: float = 26.2       # R14 의 엄지·검지가 누르기 준비 자세 (rdy_push_tip) 에 도착한 뒤
    t_hold_s: float = 24.0          # R14 22.0 + 기다림 2.0 초: 누르기 준비 자세로 2 초 기다린 뒤 누른다 (그동안·누르는 동안 3지가 정답 자세에 붙잡음)
    # 순서는 R14 그대로 (첫 시도로 3지를 먼저 쥐는 자세로 옮기고 엄지·검지를 나중에 떼게 바꿨더니 O2 teacher 가 정답에서 42 mm 였다.
    # R14 그대로면 S_O2_three 가 딸깍 시작 때 4.5 mm / 3.1° 까지 온다) + 마지막 자세에서 2 초 기다림. 에피소드 31.95 초 = 639 step
    reference: list = Grasp3PressR14EnvCfg().reference + [(28.2, "rdy_push_tip", {})]


# 스캔 피펫 (PIPET_MODEL=scan) 정답 (2026-11-30 밤 사용자: O2 성공을 기다리지 말고 규칙 기반 자세에서 따오기). logs/tgt_r15.npz
# R14 규칙 동작 512 env (토크 0.23, 위치 ±5 mm ±5°): 끝까지 들고 있고 버튼이 5 mm 넘게 눌린 62 env 의 rdy_push_tip 도착 순간 자세 (위치 중앙, 자세 평균).
# 퍼짐 p50/p90 7.5/17.2 mm, 4.2/7.1°. 토크 0.92 에서 눌린 7 env 도 같은 자세 (1.8 mm, 1.6°). 옛 정답 (real 모델) 과 21 mm / 4°
H1S_TARGET_P: tuple = (-0.1477, -0.0337, 0.0228)
H1S_TARGET_Q: tuple = (0.4724, -0.0099, 0.8734, 0.1177)


@configclass
class Grasp3PressH1sHoldEnvCfg(Grasp3PressH1HoldEnvCfg):
    """H1s-hold: H1-hold 그대로 + 정답만 스캔 피펫 규칙 기반 자세 (PIPET_MODEL=scan 와 같이 쓴다)."""
    pose_target_p: tuple | None = H1S_TARGET_P
    pose_target_q: tuple | None = H1S_TARGET_Q


@configclass
class Grasp3PressH1ReachEnvCfg(Grasp3PressH1HoldEnvCfg):
    """H1-reach (2026-11-26 사용자가 원하는 쪽: 정답 자세까지 가는 길도 3지가 맡는다). task `Pipet-Grasp3Press-H1Reach-Direct-v0`.
    순서: 엄지·검지 고리로 걸어 쥐고 들기 (R14 grasp0, 규칙) -> 3지가 쥠 (참조 = rdy_push_tip 의 3지 자세 + 정책 보정) -> 엄지·검지를 뗌 (rdy_push_tip)
    -> 기다림 -> 누르기 (push_tip). R14 의 손 안 조작 (index_out, pick, 검지 800 mA 로 밀어 올리기 up, grasp3·4, 고쳐 잡기) 은 없다 = 그 일을 3지가 한다.
    시각 [s] (쥐기 시작 기준): 들기 끝 4.2, 3지 쥐기 4.2-5.2, 엄지·검지 떼기 5.4-6.4, 기다림 -9.6, 누르기 (딸깍 구간 1.75 초).
    에피소드 2.0 + 1.7 + 2.5 + 5.4 + 1.75 = 13.35 초 = 267 step. 보상은 들기 끝 (4.2 초) 부터.
    들기 끝의 피펫은 정답에서 39 mm / 30° (S_O2_three 기록) -> 3지 (+ 손바닥, 중력) 만으로 그만큼 옮겨야 한다. 보정 범위를 0.5 rad 로 넓혔다."""
    t_hold_s: float = 2.7 + 3.0 - 0.3
    residual_max_rad: float = 0.5
    residual_max_click_rad: float = 0.5
    pose_from_s: float = 4.2        # 들기 끝 = 정책이 움직이기 시작할 때부터 (첫 시도 5.4 초: 정책이 무너진 뒤 '쥐고만 있어도' 받는 보상이 없어 다시 못 배웠다)
    reference: list = [
        (0.0, "ready", {}),
        (1.5, "grasp0", {}), (4.2, "grasp0", {}),                                     # 걸어 쥐기 + 들기 (R14 와 같음)
        (5.2, "grasp0", {"three": "rdy_push_tip"}), (5.4, "grasp0", {"three": "rdy_push_tip"}),   # 3지 쥐기 (엄지·검지는 고리 그대로)
        (6.4, "rdy_push_tip", {}), (6.6, "rdy_push_tip", {}),                         # 엄지·검지 뗌 = 누르기 준비 자세
    ]


@configclass
class Grasp3PressH1HoldVarEnvCfg(Grasp3PressH1HoldEnvCfg):
    """H1-hold + 엄지·검지 동작 다양화 (2026-11-27 사용자 아이디어 A). task `Pipet-Grasp3Press-H1HoldVar-Direct-v0`.
    1 차 목표의 '엄지·검지가 무슨 일을 해도' 를 넓힌다: H1-hold 는 늘 같은 누르기 모션만 겪는다 -> 기다리는 2 초와 누르기 동안 env 마다
    엄지·검지 목표에 오프셋 ± 12°, 누르는 속도 0.6-1.5 배, 기다리는 동안 꼼지락 (진폭 0-8°, 0.5-2 Hz) 을 준다 (80 % env, 나머지 20 % 는 원래 모션).
    정답 6DoF·보상·관측·행동은 H1-hold 와 같다 (H1-hold checkpoint 에서 이어받는다). 버튼은 안 눌릴 수 있다 (지표는 6DoF).
    실기 묶음은 원래 모션으로 만든다 (export 때 --set ti_var=False): 실기 runner 는 다양화를 하지 않는다."""
    ti_var: bool = True


@configclass
class Grasp3PressH1bHoldEnvCfg(Grasp3PressH1HoldEnvCfg):
    """H1b-hold = π3-1 (2026-11-27 사용자): H1-hold 와 같고 보상만 H1b (6DoF + 3지 토크 분산 벌점). task `Pipet-Grasp3Press-H1bHold-Direct-v0`.
    H1 teacher (2026-11-26_18-47-52_H1_teacher_hold model_998) 에서 이어받는다."""
    rewards: RewardsCfg = H1bRewards()


@configclass
class Grasp3PressH1cHoldEnvCfg(Grasp3PressH1bHoldEnvCfg):
    """H1c = π3-1 을 π2 와 번갈아 학습 (2026-11-27 밤 사용자). task `Pipet-Grasp3Press-H1cHold-Direct-v0`, env class `env_h1c.Grasp3PressH1cEnv`.
    H1b (6DoF + 3지 토크 분산) 와 같고, 누르기 구간의 엄지·검지를 에피소드마다 규칙 / 멈춤 / 고정 π2 중 하나가 움직인다 (h1c_mix 비율).
    π2 는 h1c_pi2 의 TorchScript 들 (H2, H2w student exported policy.pt) 중 하나. 실기 묶음은 H1bHold task 로 만든다 (같은 관측·행동, 규칙 누르기)."""
    h1c_pi2: str = "auto"            # "auto" = logs/rsl_rl/grasp3_press 의 마지막 *_<h1c_pi2_runs 각각> /exported/policy.pt. 아니면 ':' 로 이은 경로
    h1c_pi2_runs: str = "H2_student_press:H2w_student_press"
    h1c_mix: tuple = (0.3, 0.2, 0.5)  # rule, zero, pi2
    h1c_pi2_steps: int = 80           # π2 진행도 분모 (H2 의 π2 구간 step 수)
    h2_delta_rad: float = 0.08        # π2 한 step 최대 목표 이동 (H2 와 같음)
    h1c_pi2_freeze: str = "none"      # "pressed" = π2 가 버튼을 10 mm 넘게 누르면 그때 엄지·검지 목표를 고정 (H1g, 2026-11-28 사용자: π3 는 올바른 누르기의 외란만 버티면 된다)



@configclass
class Grasp3PressH1jHoldEnvCfg(Grasp3PressH1cHoldEnvCfg):
    """H1j = 새 π3 (2026-11-29 사용자): π2 = H2c 고정 (누른 뒤에도 4 초 유지를 배운 π2) 을 상대로, 세 손가락이 다 받치게 (보상 H1j = H1 + 받침 항).
    엄지·검지 섞기 비율은 h1c_mix (기본 규칙 30 / 멈춤 20 / π2 50 %). 누른 뒤 고정 없음. 옛 H1 teacher 에서 lr 1e-4 로 이어받기. task `Pipet-Grasp3Press-H1jHold-Direct-v0`."""
    rewards: RewardsCfg = H1jRewards()
    h1c_pi2_runs: str = "H2c_student_press"


@configclass
class Grasp3PressH1kHoldEnvCfg(Grasp3PressH1jHoldEnvCfg):
    """H1k = H1j 와 같은 env, 보상만 H1k (받침 항 mean). task `Pipet-Grasp3Press-H1kHold-Direct-v0`."""
    rewards: RewardsCfg = H1kRewards()


@configclass
class Grasp3PressH1gHoldEnvCfg(Grasp3PressH1cHoldEnvCfg):
    """H1g = 새 π3 (2026-11-28 18 시 사용자 승인): 섞는 env 에서 π2 가 누른 뒤에도 배운 적 없는 행동으로 피펫을 흔들어 (마지막 행동 크기 0.69)
    H1d / H1e / H1f 가 600 회 뒤 나빠졌다 -> π2 방식은 버튼이 10 mm 눌리면 엄지·검지 목표를 고정 (규칙 누르기처럼 누른 채 유지).
    보상 H1 (6DoF 만 + 실패). O2 teacher model_499 에서 시작. task `Pipet-Grasp3Press-H1gHold-Direct-v0`. 실기 묶음은 H1bHold task 로."""
    rewards: RewardsCfg = H1Rewards()
    h1c_pi2_freeze: str = "pressed"


@configclass
class Grasp3PressH1dHoldEnvCfg(Grasp3PressH1cHoldEnvCfg):
    """H1d = 새 π3 (2026-11-28 사용자): H1c 와 같은 env (누르기 구간 엄지·검지 = 규칙 / 멈춤 / 고정 π2 H2·H2w 섞음) + 보상 H1d
    (6DoF + 3지 토크 분산 + 버튼 깊이 약 33 %). 이어받기 대신 O2 teacher (2026-11-25_11-04-03_O2_teacher_rma_three model_499) 에서 시작 (H1 과 같은 출발점).
    task `Pipet-Grasp3Press-H1dHold-Direct-v0`. 실기 묶음은 H1bHold task 로 만든다."""
    rewards: RewardsCfg = H1dRewards()

# H2 (3rd sprint, 2026-11-27): 고정 π3 + 엄지·검지 누르기 정책 π2. 시작 상태 = scripts/h2_snapshots.py 가 저장한 파일
H2_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "logs", "h2")


@configclass
class Grasp3PressH2EnvCfg(Grasp3PressH1HoldEnvCfg):
    """H2 (2026-11-27 사용자, docs/3rd_sprint_plan.md): 3지는 고정한 π3 (H1_student_hold1000, env 안에서 TorchScript) 가 6DoF 를 붙잡고,
    엄지·검지 8 관절은 π2 (이 env 의 행동 8) 가 버튼을 누른다. task `Pipet-Grasp3Press-H2-Direct-v0`, env class `env_h2.Grasp3PressH2Env`.
    시작 = H1-hold 를 π3 로 '누르기 준비 자세 2 초 대기' 끝 (정책 step 604) 까지 돌린 상태 (저장 파일에서 복원). 규칙 기반 엄지·검지 누르기는 없다.
    π2 행동: 잔차 없음, 목표 += a x h2_delta_rad (관절 범위 전체). 길이 4 초 (80 step). 성공 = 이젝터 10 mm 를 1 초 (깊이만), 성공하면 끝.
    관측 107 = 관절각·속도·목표·토크 80 + 촉각 18 + 진행도 1 (π2 시작 0 -> 끝 1) + 직전 행동 8. 보상 -> rewards/hold3.py H2Rewards."""
    rewards: RewardsCfg = H2Rewards()
    act_three_only: bool = False
    act_ti_only: bool = True
    policy_fingers: str = "all"
    succ_depth_only: bool = True
    success_ends: bool = True
    t_click_s: float = 4.0
    h2_pi3: str = os.path.join(H2_DIR, "..", "..", "pipet_rl_deploy", "bundles", "H1_student_hold1000", "policy.pt")
    h2_snapshot: str = os.path.join(H2_DIR, "snap_hold1000.pt")
    h2_delta_rad: float = 0.08      # π2 한 step 최대 목표 이동 (1.6 rad/s)
    h2_pi3_ema: float = 0.3         # π3 학습 때 값 (H1-hold action_ema)
    h2_pi3_rmax: float = 0.3        # π3 보정 범위 (H1-hold residual_max_click_rad)
    h2_pi3_k0: int = 124            # π3 진행도: H1-hold 의 정책 시작 step
    h2_pi3_n_act: int = 639         # π3 진행도: H1-hold 의 에피소드 길이 (그 뒤는 1)
    h2_thumb_only: bool = False     # H2t (2026-12-01): 깊이 보상·성공 = 엄지가 버튼을 h2_thumb_min_n 넘게 밀고 검지는 안 닿을 때만
    h2_thumb_min_n: float = 1.0
    h2_pi2_rmax: float = 0.0        # > 0 이면 π2 = 규칙 기반 엄지·검지 누르기 참조 + 행동 x 이 값 (rad, 저역 통과 h2_pi3_ema). 0 = 옛 적분 방식 (2026-12-01)
    h2_blend_s: float = 0.0         # > 0 이면 넘겨받은 뒤 이 시간 동안 3지 목표를 저장본의 손 목표 (앞 스킬 π1 의 마지막) -> π3 목표로 선형으로 섞는다 (2026-12-02, MESSI 식 전환 어댑터의 학습 없는 판). 0 = 바로 전환


@configclass
class Grasp3PressH2cEnvCfg(Grasp3PressH2EnvCfg):
    """H2c = 새 π2 (2026-11-28 사용자): H2 와 같은 env, 보상 H2c (6DoF 몫 약 33 %), 성공해도 4 초 끝까지 (실기 DualRunner 와 같게).
    π3 는 새 π3 (H1d student 묶음) — h2_pi3 / h2_snapshot 은 학습 명령에서 준다. task `Pipet-Grasp3Press-H2c-Direct-v0`."""
    rewards: RewardsCfg = H2cRewards()
    success_ends: bool = False


@configclass
class Grasp3PressH2tEnvCfg(Grasp3PressH2cEnvCfg):
    """H2t (2026-12-01 사용자): 자유 8 관절 π2 가 '엄지로' 누르게. H2c env + h2_thumb_only + 보상 H2t. task `Pipet-Grasp3Press-H2t-Direct-v0`."""
    rewards: RewardsCfg = H2tRewards()
    h2_thumb_only: bool = True



@configclass
class Grasp3PressH3EnvCfg(Grasp3PressH1sHoldEnvCfg):
    """H3 = 새 π3 '버티기' (2026-11-30 밤 사용자: π1 재파지 -> π3 버티기 -> π2 누르기). env class `env_h3.Grasp3PressH3Env`, task `Pipet-Grasp3Press-H3-Direct-v0`.
    시작 = π1 (H1s-hold 정책) 으로 누르기 준비 자세 2 초 대기 끝 (정책 step 604) 까지 돌린 상태 (h2_snapshots.py, 경로는 학습 명령에서 env.h2_snapshot=…).
    그 뒤 4 초 (80 step): 규칙 기반 엄지 누르기 (딸깍 참조 램프) + 피펫 몸통에 임의 힘·토크 외란, π3 (행동 12, 관측 111 = H1-hold 와 같음) 가 6DoF 를 붙잡는다.
    외란 크기 (assumed): 힘 ≤ 2 N (피펫 무게 약 1–2 N, 엄지 누르는 힘 수 N 과 같은 자릿수), 토크 ≤ 0.05 N·m (2 N x 2.5 cm), 1 초마다 다시 뽑고 70 % 켬."""
    rewards: RewardsCfg = H3Rewards()
    t_click_s: float = 4.0
    success_ends: bool = False
    h2_snapshot: str = os.path.join(H2_DIR, "..", "h3", "snap_pi1.pt")
    h3_force_n: float = 2.0
    h3_torque_nm: float = 0.05
    h3_resample_s: float = 1.0
    h3_on_prob: float = 0.7
    h3_k_start: int | None = None   # π3 시작 step (None = n_policy 604). 564 = 누르기 준비 자세 도착 (26.2 s), 저장본도 그 시각 (h2_snapshots.py --k 564)

@configclass
class Grasp3PressH3TEnvCfg(Grasp3PressH3EnvCfg):
    """H3T (2026-12-03): H3 + 3지 토크 제곱 벌점 (`rewards/hold3.py H3TRewards`). task `Pipet-Grasp3Press-H3T-Direct-v0`. 시작 상태는 학습 명령에서 (env.h2_snapshot=…/snap_end_H1q4.pt)."""
    rewards: RewardsCfg = H3TRewards()


P4_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "logs", "p4")


@configclass
class Grasp4PressP4EnvCfg(Grasp3PressH3TEnvCfg):
    """P4 = π4 '4지 파지 + 규칙 엄지 누르기' (2026-12-08 사용자, docs/plan_sprint3_1208.md). env class `env_h3.Grasp3PressH3Env`, task `Pipet-Grasp4Press-P4-Direct-v0`.
    시작 = R14 규칙 동작 (행동 0) 으로 누르기 준비 자세 (rdy_push_tip) 도착 (26.2 s = step 564) 저장본 (h2_snapshots.py --zero --k 564).
    그 뒤 2 초 대기 + 4 초 딸깍 (규칙 엄지 push_tip) = 120 step. 정책 = 검지·중지·약지·소지 16 관절 (행동 16), 엄지는 기준 동작 그대로.
    검지는 기준 동작에서 펴져 있으므로 residual 범위를 2 배 (1.0 rad) 로 해 감아 쥘 수 있게. 외란 = H3 (힘 ≤ 2 N, 토크 ≤ 0.05 N·m, 1 초마다, 70 %).
    촉각은 보수적 모델 (2026-12-07 결정)."""
    rewards: RewardsCfg = P4Rewards()
    policy_fingers: str = "four"
    act_three_only: bool = False
    act_four_only: bool = True
    residual_index_scale: float = 2.0
    pose_from_start: bool = True    # 6DoF 정답 = 그 env 의 시작 자세 (저장본은 옛 H1 정답에서 중앙 13 mm / 21° 떨어져 있어, 정답으로 끌면 재파지가 된다)
    h2_snapshot: str = os.path.join(P4_DIR, "snap_rule564.pt")
    h3_k_start: int | None = 564
    tactile_model: str = "conservative"
    tact_r_frac: float = 0.5
    tact_cone_deg: float = 30.0


@configclass
class Grasp4PressPTEnvCfg(Grasp4PressP4EnvCfg):
    """πT = 엄지 누르기 (2026-12-08 사용자, docs/plan_sprint3_1208.md 3 절 2 단계를 1 단계보다 먼저: π4 밤 학습에서 규칙 엄지가 버튼을 거의 못 눌렀다 —
    시작 저장본의 피펫이 옛 H1 정답에서 중앙 13 mm / 21° 떨어져 규칙 push_tip 이 빗나간다. 성공 신호가 없으니 π4 도 버티기만 배웠다).
    env class `env_pt.Grasp4PressPTEnv`, task `Pipet-Grasp4Press-PT-Direct-v0`. 시작 상태·외란·길이는 P4 와 같다 (step 564 저장본, 2 초 대기 + 4 초 누르기).
    행동 4 = 엄지 4 관절 residual (기준 = rdy_push_tip -> push_tip 800 mA, 범위 x residual_thumb_scale). 4지 16 관절 = 고정 π4 (pt_pi4, P4_S1 model_450).
    보상 -> rewards/hold3.py PTRewards (엄지 끝 ↔ 이젝터 거리, 버튼 깊이, 딸깍 판정, 미리 누르기·밀림·엄지 토크 벌점)."""
    rewards: RewardsCfg = PTRewards()
    policy_fingers: str = "all"
    act_four_only: bool = False
    act_thumb_only: bool = True
    residual_thumb_scale: float = 1.5
    pt_pi4: str = os.path.join(P4_DIR, "pi4_S1_450.pt")


@configclass
class Grasp4PressP4REnvCfg(Grasp4PressP4EnvCfg):
    """P4R = π4 재학습 (번갈아 2 단계, 2026-12-08): P4 와 같은 4지 16 관절, 엄지 = 고정 πT (PT_S1 저장본). env class `env_pt.Grasp4PressP4REnv`,
    task `Pipet-Grasp4Press-P4R-Direct-v0`. πT 는 버튼을 84 % 끝까지 누르지만 피펫이 손 안에서 9 mm 밀려 성공 0 % -> 4지가 그 반력을 버티게.
    보상 P4R = P4 + 딸깍 밀림 벌점."""
    rewards: RewardsCfg = P4RRewards()
    residual_thumb_scale: float = 1.5
    pt_pit: str = os.path.join(P4_DIR, "piT_300.pt")


@configclass
class Grasp4PressJ20EnvCfg(Grasp4PressP4EnvCfg):
    """J20 = 엄지 + 4지 20 관절을 정책 하나로 같이 (2026-12-08 대조 실험: 번갈아 학습 대신 한 번에). env class `env_h3.Grasp3PressH3Env`,
    task `Pipet-Grasp4Press-J20-Direct-v0`. 엄지 residual x 1.5, 검지 x 2. 보상 J20 = P4 (자세·성공) + PT 의 엄지 접근·깊이 항."""
    rewards: RewardsCfg = J20Rewards()
    policy_fingers: str = "all"
    act_four_only: bool = False
    residual_thumb_scale: float = 1.5


@configclass
class Grasp4PressP4FEnvCfg(Grasp4PressP4EnvCfg):
    """P4F (2026-12-09 사용자 설계) = 4지 π4 를 '버튼 외력' 으로 먼저 단단하게. env class `env_p4f.Grasp4PressP4FEnv`, task `Pipet-Grasp4Press-P4F-Direct-v0`.
    엄지는 누르기 준비 자세 그대로 (딸깍 참조 끔), 이젝터 패들 윗면 한 점에 엄지 대신 힘: 작용점 (길이 ± 6, 폭 ± 8 mm) x 방향 (누르는 축 원뿔 30°) x 크기 (8–15 N).
    크기 근거: 버튼 강성 420 N/m (x 0.7–1.4) x 10 mm + 예압 ≈ 5–7 N 이 끝까지 누르는 데 필요, sim 성공 영상의 엄지 힘 7–10 N.
    보상 P4F = P4R (자세·딸깍 판정·밀림·성공) + 4지 전류 합 벌점 (토크 제곱 벌점 대신)."""
    rewards: RewardsCfg = P4FRewards()
    click_ref_thumb: str | None = None
    click_ref_scale: float = 0.0
    p4f_force_n: tuple = (8.0, 15.0)
    p4f_cone_deg: float = 30.0
    p4f_len_mm: float = 6.0
    p4f_wid_mm: float = 8.0
    p4f_onset_s: tuple = (0.0, 0.5)
    p4f_ramp_s: float = 0.3
    p4f_grid: int = 0               # 평가: 9 면 env 번호로 9 x 9 격자 작용점


@configclass
class Grasp4PressP4GEnvCfg(Grasp4PressP4FEnvCfg):
    """P4G (2026-12-09 새 sprint 첫 학습, docs/plan_sprint4_1209): P4F 와 같은 env class, 바뀐 것만
    - 시작 = 실기 순서 재생 (흡입·분주 건너뜀) 의 rdy_push_tip 도착 상태 + 손 안 피펫 ± 2 mm / 3° (scripts/p0d_make_snap.py, snap_ces_rdy.pt 214 개)
    - 외력 6–10 N (실기 엄지 약 8 N), 원뿔 10°, 작용점 ± 3 mm, 0.5 s 램프
    - 성공 = 외력이 다 걸린 동안 밀림 < 5 mm·5° + 3지 접촉, 1 s 연속 (버튼 깊이 안 봄, P0-a). 성공해도 끝내지 않음
    - 열 = 라그랑주 제약 (4지 ∑I²dt, 가장 뜨거운 관절), 선형 전류 벌점 끔
    - 패드 마찰 2.0, 피펫 1.5 (PhysX 평균 -> 패드-피펫 1.75; 시뮬 손끝이 실기 고무보다 덜 잡는 것 보정, P0-c 마찰 2 시험)"""
    rewards: RewardsCfg = P4GRewards()
    h2_snapshot: str = os.path.join(P4_DIR, "snap_ces_rdy.pt")
    p4f_force_n: tuple = (6.0, 10.0)
    p4f_cone_deg: float = 10.0
    p4f_len_mm: float = 3.0
    p4f_wid_mm: float = 3.0
    p4f_onset_s: tuple = (0.0, 0.5)
    p4f_ramp_s: float = 0.5
    succ_no_button: bool = True
    success_ends: bool = False
    heat4_target: float = 0.3       # 4지 에피소드 ∑I²dt [A²·s] 목표 (시뮬 규칙 4지 마찰 2, 8 N 2 s 에 0.32. 실기 규칙 push_tip 2 s 는 0.078)
    hot4_target: float = 0.1        # 가장 뜨거운 4지 관절 ∑I²dt 목표
    lam_lr: float = 0.002           # λ 갱신 (reset 이 있는 step 마다, 비용/목표 − 1 에 비례)
    lam_max: float = 5.0
    contact_points_per_prim: int = 128
    lam_gate_succ: float = 0.5      # 성공률 EMA 가 이 값을 넘어야 λ 를 갱신 (그 전에는 λ = 0 그대로)
    friction_pad: float | None = 2.0
    friction_pipette: float | None = 1.5
    max_tilt_deg: float = 180.0     # 12-10 00:10: 이 시작 자세는 피펫이 세계 수직에서 약 80° 누워 있어 75° 기준이면 가만히 있어도 0.5 s 만에 '기울기 실패'. 손 안 밀림 (5 mm·5°) 과 놓침으로만 판정



@configclass
class Grasp4PressP4GbEnvCfg(Grasp4PressP4GEnvCfg):
    """P4G_b (2026-12-09 18:50 사용자 동의): P4G_a 가 성공 30 % 에서 정체 (외력 동안 밀림 중앙 10 mm, 중지 하나에 힘 몰림).
    - 성공 밀림 기준 5 mm·5° -> 10 mm·8°
    - 열 라그랑주 λ 를 처음부터 갱신 (성공률 문 없음) -> 중지 쏠림을 다른 손가락으로 나누게"""
    succ_max_slip_mm: float | None = 10.0
    succ_max_slip_deg: float | None = 8.0
    lam_gate_succ: float = 0.0


@configclass
class Grasp4PressP4GcEnvCfg(Grasp4PressP4GEnvCfg):
    """P4G_c (2026-12-09 22:40, 사용자: 외력을 잘 견디는 것이 목표, 열은 나중에).
    - 열 제약 끔 (heat4_target 0 -> λ 안 움직임, w_heat4 0)
    - 외력 커리큘럼: 크기 x f_level, f_level 0.05 에서 시작 (P4G_c 는 0.3), 성공 EMA > 0.6 이면 +0.05, < 0.3 이면 -0.05 (최대 1)
    - 외력 동안 밀림 벌점·유지 보상 키움 (P4GcRewards). 성공 기준은 그대로 5 mm·5°
    평가는 P4G task (외력 전부, 커리큘럼 없음) 로 한다."""
    rewards: RewardsCfg = P4GcRewards()
    heat4_target: float = 0.0
    p4f_curr: tuple | None = (0.05, 0.6, 0.3, 0.05)   # 00:00 P4G_d: 0.3 에서 시작하면 출력 0 정책이 2–3 N 에도 기울어짐 70 % -> 0.05 (0.3–0.5 N) 부터

@configclass
class Grasp3PressH1qEnvCfg(Grasp3PressH1sHoldEnvCfg):
    """H1q = 짧은 π1, 잔차 없음 (2026-12-02 사용자: 긴 기준 모션 위의 잔차 대신 에피소드를 5–10 초로 줄이고 손 안 6DoF 정답으로 가져다 두기).
    env class `env_h1q.Grasp3PressH1qEnv`, task `Pipet-Grasp3Press-H1q-Direct-v0`.
    시작 = 기준 동작의 들기 끝 (정책 step k0, 엄지·검지 고리로 피펫을 매단 자세) 저장본 (h2_snapshots.py --zero --k <k0>, env.h2_snapshot=…).
    행동 20 = 손 20 관절 목표 변화량 (action_mode delta, step 마다 ± delta_max_rad), 기준 동작 (시각표) 을 따르지 않는다. 팔은 들기 끝 자세 그대로.
    전류 상한 = 관절마다 기준 동작 π1 구간 (k0 – n_policy) 의 최대 (검지 밀어 올리기 800 mA 등) 로 고정 (시각에 따라 바뀌지 않음).
    에피소드 h1q_s 초. 성공 = 끝날 때 마지막 h1q_hold_s 초 동안 계속 정답 범위 안 (pose_tol_mm / deg). 정답은 학습 명령에서 (p16t 와 같은 새 정답)."""
    rewards: RewardsCfg = H1qRewards()
    policy_fingers: str = "all"
    act_three_only: bool = False
    action_mode: str = "delta"
    delta_max_rad: float = 0.05     # 20 Hz 에서 최대 1 rad/s (assumed)
    success_ends: bool = False
    h2_snapshot: str = os.path.join(H2_DIR, "..", "h1q", "snap_lift.pt")
    h1q_s: float = 8.0
    h1q_hold_s: float = 1.0
    h3_force_n: float = 0.0         # H3 env 의 외란: 끔
    h3_torque_nm: float = 0.0
    h3_resample_s: float = 1.0
    h3_on_prob: float = 0.0
    h3_k_start: int | None = None   # env 가 저장본의 시각으로 채운다
    h1q_goal_snapshot: str | None = None   # H1q2: 끝 손 자세 목표 = 이 저장본의 손 관절 평균
    h1q_squeeze_s: float = 0.0             # H1q3 (2026-12-02): > 0 이면 끝 (h1q_hold_s + 이 값) 초 전부터 3지 목표 범위를 ref[n_policy+1] ± h1q_squeeze_rmax 로 선형으로 조임 (끝 h1q_hold_s 초는 그 범위)
    h1q_squeeze_rmax: float = 0.27         # π3 보정 범위 (h2_pi3_rmax 0.3) 보다 조금 안쪽
    h1q_squeeze_ti_rmax: float = 0.0       # H1q4 (2026-12-02): > 0 이면 같은 시간표로 엄지·검지 8 관절 목표도 q_goal[:8] (π2 시작 = snap_pi1 실제 관절 평균) ± 이 값으로 조임


# π3 (H3 student) 가 실제로 넘겨받은 시작 상태 (logs/h3/snap_pi1.pt, π3+π2 92.6 %) 의 손바닥 기준 피펫 자세 중심 (위치 중앙, 자세 고유벡터 평균).
# 중심에서 퍼짐 p50 2.6 mm / 4.9°, 10 mm / 10° 안 85 % (2026-12-02, docs/1202조언_검토.md)
PI3_START_P: tuple = (-0.1333, -0.0240, 0.0211)
PI3_START_Q: tuple = (0.4889, -0.0368, 0.8678, 0.0811)


@configclass
class Grasp3PressH1q2EnvCfg(Grasp3PressH1qEnvCfg):
    """H1q2 (2026-12-02 사용자): π3·π2 를 고정하고 π1 은 π3 시작 위치에 가져다 놓기만. task `Pipet-Grasp3Press-H1q2-Direct-v0`.
    H1q 와 다른 점: 정답 = π3 시작 상태 중심 (PI3_START), 성공 범위 10 mm / 10°, 시작 상태 풀 (h1q_pool_snapshots.py + snap_pi1, 학습 때만 섞음 —
    평가는 env.h2_snapshot=logs/h1q/pool_lift.pt 로 들기 끝만), 보상 H1q2 (끝 2 초 손 자세 -> π3 시작 손 자세)."""
    rewards: RewardsCfg = H1q2Rewards()
    pose_target_p: tuple | None = PI3_START_P
    pose_target_q: tuple | None = PI3_START_Q
    pose_tol_mm: float = 10.0
    pose_tol_deg: float = 10.0
    h2_snapshot: str = os.path.join(H2_DIR, "..", "h1q", "pool_mix.pt")
    h1q_goal_snapshot: str = os.path.join(H2_DIR, "..", "h3", "snap_pi1.pt")


def set_value(cfg, key: str, value):
    """설정 값 하나 바꾸기 (스크립트의 --set 이름=값). 점으로 안쪽을 가리킨다 (rewards.heat_lambda).
    보상 이름을 점 없이 써도 (w_contact3, succ_reward …) cfg.rewards 에서 찾는다 — 2026-11-24 까지의 명령과 같게."""
    obj, name = cfg, key
    while "." in name:
        head, name = name.split(".", 1)
        obj = getattr(obj, head)
    if obj is cfg and not hasattr(cfg, name) and hasattr(cfg.rewards, name):
        obj = cfg.rewards
    if not hasattr(obj, name):
        raise AttributeError("설정에 없는 이름: %s" % key)
    cur = getattr(obj, name)
    if value in ("None", "none", "null"):                               # 어느 형이든 None 으로 (2026-11-30: tuple 기본값을 끌 때)
        setattr(obj, name, None)
        return
    if isinstance(cur, bool):
        value = value in (True, "True", "true", "1", 1)
    elif isinstance(cur, (int, float)) and not isinstance(value, (int, float)):
        value = type(cur)(float(value))
    elif isinstance(value, str) and "," in value and (cur is None or isinstance(cur, (tuple, list))):   # "(2,2)" -> (2.0, 2.0)
        value = tuple(float(x) for x in value.strip("()[] ").split(","))
    elif cur is None and isinstance(value, str):
        value = None if value in ("None", "none") else float(value)
    setattr(obj, name, value)


@configclass
class Grasp3PressH2fEnvCfg(Grasp3PressH2cEnvCfg):
    """H2f = π2 (2026-11-29 밤): H2c + 6DoF 를 벌점 대신 점수로 (보상 H2f) + 촉각 문턱 배율 0.7–5 배·채널 끊김 20 % 랜덤화.
    π3 는 옛 H1 (h2_pi3 / h2_snapshot 은 학습 명령에서). task `Pipet-Grasp3Press-H2f-Direct-v0`."""
    rewards: RewardsCfg = H2fRewards()
    dr_tact_scale: tuple | None = (0.7, 5.0)
    dr_tact_drop: float = 0.2


@configclass
class Grasp3PressH1lHoldEnvCfg(Grasp3PressH1jHoldEnvCfg):
    """H1l = π3 (2026-11-29 밤): π2 = H2c 를 섞은 env (H1j 와 같음) + 약지 항 (보상 H1l) + 촉각 랜덤화 (H2f 와 같은 범위).
    옛 H1 처럼 O2 teacher 499 에서 시작. task `Pipet-Grasp3Press-H1lHold-Direct-v0`."""
    rewards: RewardsCfg = H1lRewards()
    dr_tact_scale: tuple | None = (0.7, 5.0)
    dr_tact_drop: float = 0.2


@configclass
class Grasp3PressH1q3EnvCfg(Grasp3PressH1q2EnvCfg):
    """H1q3 (2026-12-02 사용자): H1q2 + 끝 3지 손 모양을 π3 가 넘겨받을 수 있는 범위로. task `Pipet-Grasp3Press-H1q3-Direct-v0`.
    H1q2 student 끝 상태로 π3 ∥ π2 (H2t) 를 돌리면 0 % (피펫 6DoF 는 3.1 mm / 3.0° 로 맞았지만 3지 목표가 π3 범위 ref ± 0.3 rad 를 최대 59° 벗어나
    넘겨받는 순간 목표가 튀어 1 초 안에 기울어 떨어짐). 사용자 (10:30): 조이는 시간을 넉넉히 5 초 -> 에피소드 10 초:
    0–4 s 자유, 4–9 s 동안 3지 목표 범위를 ref[605] ± 0.27 rad 로 선형으로 조이고, 9–10 s 는 그 범위 안에서 6DoF 유지 (성공 판정)."""
    h1q_s: float = 10.0
    h1q_squeeze_s: float = 5.0


@configclass
class Grasp3PressH1q4EnvCfg(Grasp3PressH1q3EnvCfg):
    """H1q4 (2026-12-02 저녁 사용자 승인): H1q3 + 끝에 엄지·검지 8 관절도 π2 가 넘겨받는 손 모양 (snap_pi1 실제 관절 평균) ± 0.15 rad 로 조임.
    H1q3 끝 -> π3 ∥ H2t 체인: π2 행동 0 이면 99.5 % 생존 (π3 은 잘 받음), π2 를 켜면 45.9 % / 성공 0 % — 엄지 접촉 1 % (snap_pi1 76 %) 등 엄지·검지 상태가 π2 학습 분포 밖.
    task `Pipet-Grasp3Press-H1q4-Direct-v0`."""
    h1q_squeeze_ti_rmax: float = 0.15


@configclass
class Grasp4PressP4GTEnvCfg(Grasp4PressP4GEnvCfg):
    """P4GT (2026-12-10, 평가·영상용): 실기에 올릴 'P4G 정책 + 규칙 엄지 누르기' 를 sim 에서 그대로.
    - 외력 끔. 엄지가 딸깍 구간에 rdy_push_tip -> push_tip (0.5 s, 800 mA) 으로 실제로 누른다
    - 정책이 보는 엄지 값 (관절각·속도·목표·τ·촉각) 은 누르기 직전 값으로 고정 (deploy/policy_runner.py P4GPressRunner 와 같다)
    - 성공 판정 구간 = 딸깍 시작 + thumb_gate_s 부터 (엄지가 다 내려온 뒤)"""
    p4f_force_n: tuple = (0.0, 0.0)
    click_ref_thumb: str | None = "push_tip"
    click_ref_scale: float = 1.0
    freeze_thumb_obs: bool = True
    thumb_gate_s: float = 0.5


@configclass
class Grasp4PressP4HEnvCfg(Grasp4PressP4GEnvCfg):
    """P4H (2026-12-10 초안, 사용자 결정: 엄지·검지 제로베이스, 3지 residual, 정책 하나 처음부터. 보상은 같이 다듬는다).
    실기 12-10: P4G_a_S 는 잘 쥐었지만 버튼을 엄지에 너무 가깝게 끌어와 엄지로 못 누름 -> 외력 대신 엄지가 실제로 누르고, 성공 = 버튼 실제 깊이.
    - 행동 20: 엄지·검지 8 관절 = 자유 (목표 += a x free_delta_rad, 시작은 rdy_push_tip 쥐기), 중지·약지·소지 12 = 규칙 자세 + a x 0.3 rad
    - 외력 0, 엄지 전류 = 기다림 300 mA (규칙) / 딸깍 구간 800 mA. 엄지 규칙 참조 (push_tip) 끔
    - 성공 = 버튼 10 mm (configs/click.yaml) + 밀림 < 5 mm·5° + 3지 접촉, 1 s 연속 (버튼 깊이 봄)
    - 열 라그랑주 끔 (토크 제곱 벌점으로)"""
    rewards: RewardsCfg = P4HRewards()
    policy_fingers: str = "all"
    act_four_only: bool = False
    residual_index_scale: float = 1.0
    free_joints: tuple = (0, 1, 2, 3, 4, 5, 6, 7)
    free_delta_rad: float = 0.05
    p4f_force_n: tuple = (0.0, 0.0)
    click_ref_thumb: str | None = None
    click_ref_scale: float = 0.0
    succ_no_button: bool = False
    heat4_target: float = 0.0
    track_face: bool = True
    start_push3_deg: float = 0.0    # P4H_c (12-11): > 0 이면 첫 step 에 3지 막힌 관절 목표를 이만큼 더 넘김 (실기 push_deg 흉내, 시작 쥐기를 실기처럼 단단히)


@configclass
class Grasp4PressP4HbEnvCfg(Grasp4PressP4HEnvCfg):
    """P4H_b (2026-12-11 아침, 사용자: '너가 리워드 조정해서 다시'). P4H_a 결과 (teacher 60.1 %, student 41.3 %):
    대기 2 s 동안 피펫을 손 안에서 42 mm·17° 돌려 놓고 (밀림은 누르기 구간 시작 기준이라 안 잡힘) 누르는 동안 밀림 4.9 mm·5.1° 로 기준에 걸림.
    - 손 안 자세 (에피소드 시작 대비) 실패 기준 커리큘럼 60 mm·30° -> 20 mm·10° (원인 2 로 셈)
    - 보상 P4HbRewards: 자세 유지 0.5 -> 1.0 (위치·자세 각각), 누르는 동안 밀림 벌점 0.25 -> 1.0
    - 대기 구간에 미리 누르는 것은 허용 (이 구간 자체가 rdy_push_tip -> push_tip 누르기)"""
    rewards: RewardsCfg = P4HbRewards()
    max_pose_mm: float | None = 60.0
    max_pose_deg: float = 30.0
    pose_curr: tuple | None = (0.33, 0.45, 0.93)
    # 12-11 09:36 첫 시도 (고정 25 mm·12°): 에피소드 99.9 % 가 4 step 만에 실패, 40 회 동안 안 늘어남.
    # 행동 0 이면 시작 자세의 엄지·검지 접촉력 0 N (중지 1.4 N 만) 이라 4 s 안에 66 % 놓침 -> 정책은 처음부터 엄지·검지로 다시 쥐어야 하고 그때 피펫이 돈다.
    # -> 60 mm·30° 에서 시작, 성공 EMA > 0.45 면 배율 x 0.93, 최소 0.33 (20 mm·10°)


@configclass
class Grasp4PressP4HcEnvCfg(Grasp4PressP4HEnvCfg):
    """P4H_c (2026-12-11 저녁, 주말 학습. 사용자: 실기 rdy_push_tip 쥐기는 완벽, 월요일 실기).
    원인: sim 시작 (snap_ces_rdy) 은 엄지 0 / 검지 0 / 중지 1.4 / 약지 0 / 소지 0.35 N 으로 헐거워 행동 0 이면 4 s 에 66 % 놓침 ->
    P4H_a·b 정책이 처음부터 다시 쥐며 피펫을 37–42 mm·17° 돌림. 실기 규칙에는 wait_arrive push_deg (막힌 관절 목표 15° 더) 가 있어 단단히 쥔다.
    - 첫 step 에 3지 막힌 관절 목표를 start_push3_deg 만큼 더 (값은 행동 0 sweep 으로 고름)
    - 보상 P4HcRewards (사용자와 정함: click_ok 2.0, success 30, 자세 0.5, 밀림 1.0), 손 안 자세 실패 커리큘럼 60 mm·30° -> 30 mm·15° (끝까지 버틴 비율로 조임)
    - 처음부터 학습"""
    rewards: RewardsCfg = P4HcRewards()
    start_push3_deg: float = 10.0
    max_pose_mm: float | None = 60.0
    max_pose_deg: float = 30.0
    pose_curr: tuple | None = (0.5, 0.7, 0.93)
    pose_curr_on: str = "alive"
    # 12-11 20:16 첫 시도 (고정 30 mm·15°): 처음부터 학습하는 정책이 엄지·검지로 피펫을 쳐서 98 % 가 1.8 s 안에 실패, 36 step 에서 정체.
    # 행동 0 도 1.5 s 에 11° 돈다 (시작이 헐거움: 약지가 안 닿음, 3지 넘겨 밀기 15° 로도 놓침 66 % 그대로).
    # -> 사용자 동의 (20:50): 커리큘럼 60 mm·30° 에서 시작, 실패 없이 끝까지 간 비율 EMA > 0.7 이면 x 0.93, 최소 0.5 배 (30 mm·15°)
    # 21:00 처음부터 + 커리큘럼도 65 회 동안 나빠짐 (길이 47 -> 33, 실패 98 %) -> 사용자: P4H_a model_1900 에서 이어서 (chain CLI --resume)


@configclass
class Grasp4PressP4Hc2EnvCfg(Grasp4PressP4HcEnvCfg):
    """P4H_c2 (2026-12-11 23:00, 22:30 제안 뒤 답 없어 추천안대로 진행): P4H_c (P4H_a 이어받기) 가 자세는 26 mm·8.7° 로 좋아졌지만
    버튼을 거의 안 누름 (0.1 %), 기준 36 mm 에서 멈춤. -> 조임 조건 = '끝까지 + 버튼 10 mm' 비율 EMA > 0.6 이면 x 0.93 (최소 0.5 = 30 mm·15°),
    < 0.3 이면 / 0.93 로 다시 풂 (최대 60 mm·30°). P4H_c model_2200 에서 이어서"""
    pose_curr: tuple | None = (0.5, 0.6, 0.93, 0.3)
    pose_curr_on: str = "alive_pressed"


@configclass
class Grasp4PressP4HdEnvCfg(Grasp4PressP4HEnvCfg):
    """P4H_d (2026-12-12 09:40, 사용자: "성공 가정하에 피펫 위치는 크게 상관없다. 누를 때 피펫이 안 움직이는지가 중요", 실기 모션은 이미 단단히 잡음).
    P4H_b·c·c2 의 '시작 대비 손 안 자세' 실패·보상은 잘못 잡은 목표였음 (c2: 눌림 0~6 %, 성공 0 %) -> 뺌.
    P4H_a 설정 (start_push3 0, 자세 실패 없음) 에 보상만 P4Hd (성공 30, click_ok 2.0, 누를 때 밀림 1.0, 자세 보상 0). P4H_a model_1900 에서 이어서"""
    rewards: RewardsCfg = P4HdRewards()


@configclass
class Grasp4PressP4Hd2EnvCfg(Grasp4PressP4HdEnvCfg):
    """P4H_d2 (2026-12-12 15:00, 사용자: "유지하는 시간은 크게 안 중요, 눌린 깊이가 중요"). P4H_d 가 밀림 벌점을 피하려 짧게 눌러
    (유지 0.62 s) 성공 조건 hold_s 1 s 에 걸림 (학습 중 성공 21 %). -> 성공 연속 유지 1.0 s -> 0.1 s (10 mm + 밀림 + 3지 접촉은 그대로).
    P4H_d 마지막 checkpoint 에서 이어서"""
    succ_hold_s: float | None = 0.1


@configclass
class Grasp4PressP4Hd2R2SEnvCfg(Grasp4PressP4Hd2EnvCfg):
    """P4H_r2s (2026-12-15 밤): P4H_d2 와 같고 시작 상태 하나만 바꿈 = 실기 RealSense 로 잰 손 안 피펫 자세 + 실기 손 관절각
    (scripts/r2s_fit_pipette.py -> p0d_make_snap.py --inhand_json --hand_q). 학습·평가·묶음 대조가 같은 시작 상태를 쓰게 task 로 둔다."""
    h2_snapshot: str = os.path.join(P4_DIR, "snap_r2s_1215.pt")


@configclass
class Grasp4PressP4Hd3EnvCfg(Grasp4PressP4Hd2EnvCfg):
    """P4H_d3 (2026-12-12 저녁, 안 B): P4H_d2 가 대기 구간에 버튼을 미리 5.8 mm 눌러 (딸깍 시작부터 재는 밀림을 피함)
    '딸깍 시작 때 5 mm 이상 눌림 = 성공 아님' 규칙에 걸려 성공 35 -> 18 %. -> 언제 눌러도 됨 (그 규칙 끔, 미리 누르기 벌점 0),
    대신 밀림 기준 자세 = 버튼이 press_onset_mm 넘게 움직인 첫 순간 (대기 구간이면 그때, 아니면 딸깍 시작). 성공 유지 0.1 s 그대로"""
    rewards: RewardsCfg = P4Hd3Rewards()
    press_onset_mm: float | None = 1.0


@configclass
class Grasp4PressP4Hd4EnvCfg(Grasp4PressP4Hd3EnvCfg):
    """P4H_d4 (2026-12-13 사용자 동의): P4H_d3 + 대기 중 미리 누르기 버릇 억제 (보상만: 미리 누름 0.5, 누르기 시작부터 밀림 1.0)"""
    rewards: RewardsCfg = P4Hd4Rewards()


@configclass
class Grasp4PressP4HeEnvCfg(Grasp4PressP4Hd2EnvCfg):
    """P4H_e (2026-12-14 저녁): P4H_d2 + 토크 벌점 -> 라그랑주 전류 제약 (엄지 포함 손 20 관절). 바꾼 것 하나 (보상의 전류 항).
    실기 규칙 30 회 (11-11) 누르기 6 s: 5지 ∑I²dt 1.77 A²s, 가장 뜨거운 관절 0.99 -> 목표 x 0.8 ("룰보다 전류 덜").
    λ 는 성공률 EMA 0.4 넘은 뒤에만 움직임. sim 과 실기 전류는 같은 세계가 아니라 목표는 근사 (추측)"""
    rewards: RewardsCfg = P4HeRewards()
    heat_all20: bool = True
    heat4_target: float = 1.4
    hot4_target: float = 0.8
    lam_lr: float = 0.002
    lam_max: float = 5.0
    lam_gate_succ: float = 0.4


@configclass
class Grasp4PressP4Hd2R2SHEnvCfg(Grasp4PressP4Hd2R2SEnvCfg):
    """P4H_r2s_h (2026-12-16 01:50, 사용자 23:23 선택 '외란 절반'): P4H_r2s 에서 외란만 절반 (2 N·0.05 N·m -> 1 N·0.025 N·m).
    P4H_r2s teacher 평가 8.2 %, 실패 794/1024 가 놓침 (끝까지 버팀 22 %). 외란 없는 규칙 판정은 놓침 0.3 % -> 새 시작 쥐기 (엄지·검지 힘 0) 가 2 N 외란을 못 버팀.
    예측: 놓침 78 -> 30 % 아래, 성공 8 -> 30 % 위. P4H_r2s model_6649 에서 이어서"""
    h3_force_n: float = 1.0
    h3_torque_nm: float = 0.025


@configclass
class Grasp4PressP4HrrEnvCfg(Grasp4PressP4Hd2R2SEnvCfg):
    """P4H_rr (2026-12-16 09:20, 사용자 선택): P4H_r2s 에서 엄지만 바꿈 = 규칙 push_tip (실기 4/4 딸깍, sim 새 시작 상태 딸깍 95 %·놓침 0.3 %) + 정책 보정 ± 0.15 rad.
    근거: P4H_r2s_S 는 외란을 꺼도 성공 5.1 %·놓침 83 % -> 외란이 아니라 정책 엄지 움직임이 피펫을 쳐 떨어뜨림 (옛 시작에서 배운 버릇, 추측).
    검지·3지·보상·외란 (2 N)·시작 상태는 P4H_r2s 그대로. 예측: 놓침 < 5 %, 성공 > 규칙 (밀림 기준 통과 38 %). P4H_r2s model_6649 에서 이어서"""
    free_joints: tuple = (4, 5, 6, 7)
    thumb_rule_push4: tuple | None = (0.2335, -1.1245, 1.309, 1.1836)   # deploy/bundles/P4G_a_S/bundle.json push_tip_rad[:4] (real2sim_probe --rule_push 와 같음)
    thumb_res_rad: float = 0.15


@configclass
class Grasp4PressP4Hrr0EnvCfg(Grasp4PressP4HrrEnvCfg):
    """P4H_rr0 (2026-12-16 10:15, 사용자: "실기는 외란을 안 준다, 자기 누르기 반력만 견디면 된다"): P4H_rr 에서 외란만 0.
    강건함은 시작 상태 퍼짐 (실기 자세 281 개 + 위치 ±1 mm·1.5°) 이 맡음. 예측: 놓침이 규칙 (외란 없음) 수준으로, 성공 > 규칙 기준선 (외란 없음)"""
    h3_force_n: float = 0.0
    h3_torque_nm: float = 0.0
    h3_on_prob: float = 0.0


@configclass
class Grasp4PressP4Hrr0T0EnvCfg(Grasp4PressP4Hrr0EnvCfg):
    """P4H_rr0t (2026-12-16 19:20, 사용자: 5지 residual, 잘 누르고·안 떨어뜨리고·누르기 시작 때 손 안 피펫 6DoF 유지, 촉각 없이):
    P4H_rr0 에서 촉각 입력만 0 (매 에피소드 모든 채널 끊김). 칸은 남겨 둬서 P4H_rr0z0 (residual 0 = 규칙) 에서 이어 학습한다. critic 의 특권 접촉력은 그대로.
    근거: 실기 촉각은 대부분 0 (검지만 반응), 실기는 이미 tact0 로 돌았다 -> 학습과 배포 입력을 같게.
    예측: 성공 > 규칙 28.5 % (규칙 실패는 누를 때 밀림 7 mm), 학습 중 결정적 평가 (eval/success) 가 오른다"""
    dr_tact_drop: float = 1.0


@configclass
class Grasp4PressP4Hrr0T0HEnvCfg(Grasp4PressP4Hrr0T0EnvCfg):
    """P4H_rr0h (2026-12-16 20:20, 사용자): P4H_rr0s (P4Hrr0T0, std 0.05) 에서 보상만 P4Hd -> P4Hh (발열 벌점 20 관절, 엄지 가중 0.3)."""
    rewards: RewardsCfg = P4HhRewards()


@configclass
class Grasp4PressP4Hrr0T0HCEnvCfg(Grasp4PressP4Hrr0T0HEnvCfg):
    """P4H_rr0c (2026-12-16 22:00, 사용자: "3지 접촉 2 개 이상 조건은 빼도 된다. 잘 지탱하려면 어차피 3지를 쓰고, residual 이라 자연스럽게 나올 듯"):
    P4H_rr0h 에서 성공 판정의 3지 접촉 조건만 뺌 (min_three_contacts 2 -> 0). 근거: rr0h 100 회에서 누르기 99.5 %·밀림 기준 안인데
    3지 접촉 수가 2.99 -> 2.02 로 줄며 성공 4 % (발열 벌점이 3지를 풀게 함). 남는 판정 = 10 mm 누르기 + 밀림 5 mm·5° + 놓침·기울기 실패 없음.
    예측: 성공률이 rr0h 보다 크게 오르고, 놓침은 0 근처 유지. 3지 접촉은 지표로 계속 본다"""
    succ_min_three_contacts: int | None = 0


@configclass
class Grasp4PressP4HrEnvCfg(Grasp4PressP4Hrr0T0HCEnvCfg):
    """P4H_r (2026-12-17 낮, 사용자): 성공 밀림 판정 5 mm·5° -> 9 mm·8° (실기에서 되는 규칙 모션의 sim 밀림 분포 90 % 지점 8.7 mm / 7.6°,
    scripts/relax_sweep_1217.py) + 보상 P4Hr (실패·덜 누름 -50, 발열 λ 3, 밀림 벌점 기준 5 mm·5° 고정). 깊이 10 mm 그대로
    (사용자: 이젝터는 sim 스프링 그대로, 분에 넘치게 누르는 게 낫다 -> 10 mm (sim 행정 12 의 83 %) 를 보수적 기준으로).
    뒤틀림 (~10 mm·10°) 은 나중에 재파지 정책이 되돌린다. 외란 0, 촉각 끔, 3지 접촉 조건 없음 (rr0c 와 같음)"""
    succ_max_slip_mm: float | None = 9.0
    succ_max_slip_deg: float | None = 8.0
    rewards: RewardsCfg = P4HrRewards()


@configclass
class Grasp4PressP4HsEnvCfg(Grasp4PressP4HrEnvCfg):
    """P4H_s (2026-12-17 오후): P4Hr 과 판정 (9 mm·8°, 10 mm) 같고 보상만 P4Hs (성공 시 효율 보너스, p-노름 H, 유도 항 1/3, 성공 +100)."""
    rewards: RewardsCfg = P4HsRewards()


@configclass
class Grasp4PressP4Hs6EnvCfg(Grasp4PressP4HsEnvCfg):
    """P4H_s6 (2026-12-17 저녁): P4Hs 에서 효율 보너스 30 -> 6 만 바꿈 (rewards/hold3.py P4Hs6Rewards)."""
    rewards: RewardsCfg = P4Hs6Rewards()


@configclass
class Grasp4PressP4Hs0EnvCfg(Grasp4PressP4HsEnvCfg):
    """P4H_s0 (2026-12-17 21:20): 대조군. 효율 보너스 0 (rewards/hold3.py P4Hs0Rewards)."""
    rewards: RewardsCfg = P4Hs0Rewards()


@configclass
class Grasp4PressP4Hs0R15EnvCfg(Grasp4PressP4Hs0EnvCfg):
    """평가용 (2026-12-17 22:50, 사용자 "추천쪽으로"): 성공 밀림 판정 9 mm·8° -> 15 mm·12°. 보상은 P4Hs0 그대로 (밀림 벌점 기준 5·5 도 그대로).
    근거: 기존 평가 (s0 7350/7450, s2 7550) 를 판정만 바꿔 다시 세면 15·12 에서 거의 10 mm 도달 천장에 닿음 (20·15 는 +0~1 %p).
    재파지를 전제로 각도는 넉넉히, 거리는 덜 풀었다 (손 안에서 축 방향 이동은 다시 잡기가 필요해 더 어렵다고 봄, 추측)."""
    succ_max_slip_mm: float = 15.0
    succ_max_slip_deg: float = 12.0


@configclass
class Grasp4PressP4Hs0T3EnvCfg(Grasp4PressP4Hs0EnvCfg):
    """P4H_s0T3 (2026-12-17 22:50, 사용자 "추천쪽으로"): P4H_s0 에서 엄지 보정 범위 ± 0.15 -> ± 0.3 rad 하나만 바꿈.
    근거: 10 mm 도달 93~95 % 가 성공 천장. 엄지 = 규칙 push_tip + 정책 보정이라 보정 범위가 좁으면 규칙이 못 누르는 경우를 못 고친다 (추측).
    시작 정책은 7350 의 엄지 4 출력 (마지막 층 행·std) 을 0.5 배 한 것 -> 시작 행동이 7350 과 같다 (logs/rsl_rl/grasp3_press/P4H_T3_init).
    예측: 10 mm 도달 95 -> 97 % 이상. 안 오르면 못 누름의 원인은 엄지 범위가 아님."""
    thumb_res_rad: float = 0.3


@configclass
class Grasp4PressP4Hs0T3R15EnvCfg(Grasp4PressP4Hs0T3EnvCfg):
    """평가용: P4H_s0T3 를 15 mm·12° 판정으로."""
    succ_max_slip_mm: float = 15.0
    succ_max_slip_deg: float = 12.0


@configclass
class Grasp4PressP4HtEnvCfg(Grasp4PressP4Hs0EnvCfg):
    """P4H_t (2026-12-18 01:30, 사용자 승인): 누를 때만 꽉 (rewards/hold3.py P4HtRewards). 판정: 누름 7 mm 0.1 s, 밀림 20 mm·15°. 엄지 ± 0.15 rad 그대로."""
    succ_max_slip_mm: float = 20.0
    succ_max_slip_deg: float = 15.0
    succ_pressed_m: float = 0.007
    rewards: RewardsCfg = P4HtRewards()


@configclass
class Grasp4PressP4Ht2EnvCfg(Grasp4PressP4HtEnvCfg):
    """P4H_t2 (2026-12-18 01:50, 사용자 승인): P4Ht + 4지 피크 벌점 (P4Ht2Rewards). 판정 깊이 10 mm 로 되돌림 (사용자: 7 과 10 차이 거의 없음,
    못 누름은 0~3 mm 라 기준과 무관). 밀림 20 mm·15° 그대로, 엄지 residual ± 0.15 rad 그대로 (자유 엄지는 안 함: ±34° 탐색에서 새로 눌리는 상태 0)."""
    succ_pressed_m: float | None = None
    rewards: RewardsCfg = P4Ht2Rewards()


@configclass
class Grasp4PressP4HtnEnvCfg(Grasp4PressP4Ht2EnvCfg):
    """P4H_tn (2026-12-18, ablation): P4Ht2 에서 피크 벌점만 끔."""
    rewards: RewardsCfg = P4HtnRewards()


@configclass
class Grasp4PressP4HtrEnvCfg(Grasp4PressP4Ht2EnvCfg):
    """P4H_tr (2026-12-18 03:10): P4Ht2 에서 전류² 벌점을 누르기 구간 밖에서만 (rewards/hold3.py P4HtrRewards)."""
    rewards: RewardsCfg = P4HtrRewards()


@configclass
class Grasp4PressP4Ht0EnvCfg(Grasp4PressP4Ht2EnvCfg):
    """P4H_t0 (2026-12-18, 대조군): P4Ht2 에서 전류 벌점 둘 다 끔."""
    rewards: RewardsCfg = P4Ht0Rewards()


@configclass
class Grasp4PressP4HtpEnvCfg(Grasp4PressP4HtrEnvCfg):
    """P4H_tp (2026-12-18 14:20, 주말 계획 2): P4Htr + 누르기 구간 밀림 벌점 (rewards/hold3.py P4HtpRewards). 판정은 P4Ht2 그대로."""
    rewards: RewardsCfg = P4HtpRewards()


@configclass
class Grasp4PressP4Ht3cEnvCfg(Grasp4PressP4Ht2EnvCfg):
    """P4H_t3c (2026-12-18 14:20, 주말 계획 3, 실기 대비): P4Ht2 에서 하나만 바꿈 - 성공 판정의 3지 (중지·약지·소지) 접촉 수 하한 2 -> 3.
    근거: P4Ht2f 7600 (teacher·student) 영상에서 중지·소지 둘로만 쥐고 약지·검지 0 N. 실기에서 피펫이 손 안에서 돌 위험 (실패 영상 14° 회전).
    출발점 (P4Ht2f 7600, 1024 평가) 의 누르는 동안 최소 접촉 수: 3 개 7 %, 2 개 92 % -> 이 판정으로는 출발 성공 약 7 %.
    예측: 약지 접촉이 생김, 4지 전류 약간 증가, 누르는 동안 회전 감소, 성공은 7 % 에서 시작해 회복 (회복 못 하면 판정이 너무 세다는 뜻)."""
    succ_min_three_contacts: int | None = 3


@configclass
class Grasp4PressP4Ht3c0EnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t3c0 (2026-12-19 01:20, ablation): P4Ht3c 에서 전류 벌점 둘 (열·피크) 만 끔 (rewards P4Ht0Rewards = P4Ht2 - 열 - 피크).
    가설 (12-18 23:00): '시점이 정해진 요구 (누를 때 3지 접촉) + 상시 비용 (전류)' 이 미리 조이기를 만든다. t3c7999_S: 대기 F0 2.6 N -> 직전 F1 5.6 N (+3.1).
    예측: 비용이 없으면 대기 중 헐겁게 쥘 이유가 없음 -> F0 상승 (>= 3.5 N), 미리 조임 (F1-F0) 감소 (< +1.5 N), 4지 토크 증가, 성공은 비슷."""
    rewards: RewardsCfg = P4Ht0Rewards()


@configclass
class Grasp4PressP4Ht3cHEnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t3cH (2026-12-20 03:50, 사용자 "공격적으로"): P4Ht3c 에서 하나만 바꿈 - 학습 때 시작 상태 뽑기 가중치 (어려운 시작을 더 자주).
    근거 (1024 기록 평가 5 개): teacher 실패는 거의 모두 손 안 피펫이 크게 어긋난 시작 (281 개 중 26 개, 8 개는 늘 실패) 에서 10 mm 를 못 누름. 정상 시작은 거의 0.
    가중치 = 1 + 4 x (그 시작의 teacher 실패율) (logs/p4/snap_r2s_w_hard_1220.pt) -> 실패 있던 시작 몫 9 % -> 약 25 %.
    평가는 가중치 없는 P4Ht3c task 로 (고른 시작). 예측: 어려운 시작 성공 ↑ (teacher 1024 실패 53 -> 35 이하, 성공 96.5 % 이상), 정상 시작 성공은 그대로, 전류 비슷.
    위험: 늘 실패 8 개가 물리적으로 불가능하면 거기에 매달려 다른 데가 나빠질 수 있음."""
    snap_weight_file: str | None = os.path.join(P4_DIR, "snap_r2s_w_hard_1220.pt")


@configclass
class Grasp4PressP4Ht4iEnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t4i (2026-12-21 10:50, 사용자 "진행"): P4Ht3c (판정 3지 접촉 3) 에서 보상만 P4Ht4i (= P4Ht2 + 누르기 구간 검지 받침 +0.25 x min(F/2 N, 1)).
    가설·예측은 rewards/hold3.py P4Ht4iRewards. 시작 = P4H_t3cs2 model_7999 (실기 1 순위의 teacher)."""
    rewards: RewardsCfg = P4Ht4iRewards()


@configclass
class Grasp4PressP4Ht4hEnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t4h (2026-12-21 12:00, 사용자: C = 검지를 catch 점에 걸어 두기): P4Ht3c 에서 보상만 P4Ht4h (= P4Ht2 + 검지 걸이 +0.15 x exp(-d/2 cm) x (0.3 + 0.7 x 접촉)).
    가설·예측은 rewards/hold3.py P4Ht4hRewards. 시작 = P4H_t3cs2 model_7999. 3 갈래 비교 (A+ P4Ht3c 400 회 더, B P4Ht2 판정 접촉 0, C 이것)."""
    rewards: RewardsCfg = P4Ht4hRewards()


@configclass
class Grasp4PressP4Ht3cREnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t3cR (2026-12-21 15:40, 사용자: 누른 뒤 다음 규칙 모션 시작 상태로 복귀 4 s): P4Ht3c + 복귀 구간 (env_cfg ret_*) + 보상 P4HtR.
    에피소드 6 -> 10 s (대기 2 + 누르기 4 + 복귀 4). 복귀: 엄지 -> 시작 목표 (300 mA), 3지 참조 -> rdy_push_tip, 검지 자유 그대로.
    성공 = 누르기 성공 (3지 판정 그대로) 그리고 끝 1 s 동안 손 안 피펫 자세 < 8 mm·8° (에피소드 시작 기준), 손 목표 - 시작 목표 < 5° (20 관절 최대).
    허용 범위는 임시 8 mm·8° (smoke 에서 규칙이 6 mm·6° 를 58 % 만 통과). 거치대 모듈 허용 범위를 sim 에서 재서 고칠 것.
    진행도는 예전 눈금 (n_act 684) 을 써서 t3cs2 7999 에서 이어 학습 (관측 칸 그대로, 복귀 구간 진행도 1 -> 1.67)."""
    rewards: RewardsCfg = P4HtRRewards()
    ret_s: float = 4.0
    ret_tol_mm: float = 8.0         # smoke (256): 규칙 복귀 끝 손 안 자세 중앙 3.8 mm·3.7°, p90 10.7 mm·14.9°, 6 mm·6° 통과 58 % -> 8 mm·8° (규칙 수준은 되게)
    ret_tol_deg: float = 8.0
    prog_n_act: int | None = 684


@configclass
class Grasp4PressP4Ht3cR2EnvCfg(Grasp4PressP4Ht3cREnvCfg):
    """P4H_t3cR2 (2026-12-21 17:50): P4Ht3cR 과 같고 보상만 P4HtR2 (복귀 길잡이 폭 15, 세기 1.0·0.5)."""
    rewards: RewardsCfg = P4HtR2Rewards()


@configclass
class Grasp4PressP4Ht3cR2hEnvCfg(Grasp4PressP4Ht3cREnvCfg):
    """P4H_t3cR2h (2026-12-21 19:00): P4Ht3cR2 와 같고 보상만 P4HtR2h (복귀 구간 heat · peak4 끔)."""
    rewards: RewardsCfg = P4HtR2hRewards()


@configclass
class Grasp4PressP4Ht3cR3EnvCfg(Grasp4PressP4Ht3cREnvCfg):
    """P4H_t3cR3 (2026-12-21 19:30, 사용자: "손의 각도는 무조건 다음 시퀀스 시작 동작으로, 피펫 6DoF 는 얼추"):
    P4Ht3cR2 에서 하나만 바꿈 - 복귀 구간에는 정책 행동을 끄고 손 목표 20 관절을 규칙으로 시작 목표 (rdy_push_tip) 에 0.5 s 램프.
    근거: R2z (처음부터) · R · R2f 모두 끝 손 목표 차이 26° 에서 안 내려옴 (자유 검지로 추측) -> 복귀 통과 0 %, 성공 +100 이 한 번도 안 나옴.
    손 모양은 구조로 보장 (목표 차이 0°), 피펫 자세 (8 mm·8°) 는 대기·누르기 동안 덜 옮기기로 배워야 함. 복귀 구간 전류는 정책이 바꿀 수 없음.
    예측: 복귀 통과 > 0 %, 대기 중 피펫 이동 11.9 mm 에서 줄어듦, 누르기 성공은 처음엔 떨어질 수 있음."""
    rewards: RewardsCfg = P4HtR2Rewards()
    ret_rule: bool = True


@configclass
class Grasp4PressP4Ht3cR3TEnvCfg(Grasp4PressP4Ht3cR3EnvCfg):
    """P4H_t3cR3T (2026-12-22, 평가 전용, 깔때기 측정): P4Ht3cR3 + 복귀 끝 뒤 규칙 뒷부분 5 s (env_cfg tail_seq: 1 s 멈춤 (팔 이동 자리) -> rdy_push_button -> regrasp1 -> regrasp0 -> 1 s 멈춤).
    묻는 것: 정책마다 다른 복귀 끝 피펫 자세가 regrasp0 (검지 갈고리 + 중력) 뒤에 한 곳으로 모이나 (깔때기), 아니면 차이가 그대로 남나.
    관측·행동 크기는 R3 와 같아 R3 · t3cs2 checkpoint 를 그대로 쓴다."""
    tail_s: float = 5.0


@configclass
class Grasp4PressP4Ht3cIEnvCfg(Grasp4PressP4Ht3cEnvCfg):
    """P4H_t3cI (2026-12-22 16:00, 사용자 승인): 실기 결과 반영, P4Ht3c 에서 두 가지를 같이 바꿈 (둘 다 실기에서 해롭거나 없던 것).
    1) 검지 고정 (index_rule): 12-22 실기에서 정책 검지가 관측과 무관하게 감겨 (J1 +27~32°, 300 mA 상한) 피펫을 옆으로 밀어 거치대 3/3 실패.
       sim 에서 검지만 고정하면 (S600s2, INDEX_RULE=1) 성공 95.2 -> 84.2 % -> 처음부터 검지 없이 배우게 한다.
    2) 성공 판정 3지 접촉 하한 3 -> 0 (rr0c 와 같음): 실기에서 규칙도 1 순위도 중지만 닿음 (약지·소지 떠 있음). 규칙은 그 상태로 거치대 OK.
    처음부터 학습. 예측: 성공 ~95 % 회복, 검지 토크 규칙 수준 (~0.7), 약지 접촉 감소, 대기 중 피펫 이동 감소 (3지 접촉 위해 옮길 이유 없음)."""
    index_rule: bool = True
    succ_min_three_contacts: int | None = 0
