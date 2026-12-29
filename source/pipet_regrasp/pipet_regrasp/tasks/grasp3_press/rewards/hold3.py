"""보상 설계 — 3 지 계열 (엄지·검지는 규칙 기반 동작 그대로, 정책은 중지·약지·소지만. 학습 O<n>).

목표: 세 손가락이 피펫을 잘 붙들어 엄지·검지의 동작을 받쳐 주고, 전력을 적게 쓴다. 쓰는 환경 (env_cfg): O2 = Grasp3PressO2EnvCfg
"""
from isaaclab.utils.configclass import configclass

from .cfg import RewardsCfg


@configclass
class O2Rewards(RewardsCfg):
    """O2 (2026-11-25 사용자). 엄지는 규칙대로만 누르므로 '버튼이 10 mm 1 초 눌림 = 3지가 피펫을 제자리에 잡아 줌' 으로 본다 -> 끝·누르기 항은 R11 과 같은 값.
    3지용으로 넣은 것:
      - 발열 λ 0.1, 손 20 관절: 3지가 잘 받치면 엄지·검지 부하도 준다. 기준 동작 (행동 0) 의 에피소드 합 약 −7.5
        (20 관절 평균 0.129 가운데 3지 몫은 0.022 = 17 %; 토크 합 엄지·검지 25.4, 3지 9.6 N·m·s). 3지만 세려면 heat_fingers "three"
      - 손 안 흔들림 0.03: 정책 step 사이 손바닥 기준 피펫 자세 변화로 잰다. sim 기준 동작에서 grasp3 -> grasp4 사이 피펫이 축 둘레로 도는 것을 3지가 막게.
        기준 동작 평균 0.22 rad/s -> 에피소드 합 약 −7
      - 엄지 거리 0.1 은 딸깍 전 2 초와 딸깍 구간에만: 그 전에는 규칙 기반 엄지가 다른 자리에 있어야 하므로 피펫을 엄지 쪽으로 끌어당기면 안 된다
      - 기울기 벌점 없음 (누를 때 피펫이 약 45° 눕는 것이 정상), 빠른 성공 덤 없음 (빨리 감기가 없다)"""
    name: str = "O2"
    succ_reward: float = 100.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    fail_heat_remaining: bool = True
    heat_lambda: float = 0.1
    heat_fingers: str = "all"
    w_contact3: float = 0.02
    w_inhand_vel: float = 0.03
    w_pre_dist: float = 0.1
    pre_dist_scale_m: float = 0.03
    pre_dist_last_s: float = 2.0
    w_click_depth: float = 1.0
    w_pre_press: float = 0.3
    w_click_slip: float = 0.1
    w_click_ok: float = 1.0


@configclass
class H1Rewards(RewardsCfg):
    """H1 (2026-11-26 사용자: 1 차 목표 = 엄지·검지가 무슨 일을 해도 손 안 피펫 6DoF 를 정해진 정답값에 붙잡아 두는 3지 정책).
    지표 1 순위 = 6DoF 오차 -> 보상도 그 오차만 (버튼은 보지 않는다: 정답 자세면 규칙 기반 엄지가 누른다. 버튼 성공률은 지표로만).
    O2 의 누름 깊이 보상은 피펫이 밀려도 깊이만큼 줘서 학습 곡선이 출렁였다 -> 뺐다. 발열은 1 차에서 0 (규칙 기반과 토크를 공정하게 비교, 2 차에서 켬).
    매 step 최대 1.0 (위치 0.5 + 자세 0.5). 실패 (놓침·기울기·힘 초과) 는 −10 + 그 뒤 보상을 못 받음. 성공 즉시 종료는 끈다 (끝나면 유지 보상이 끊김)."""
    name: str = "H1"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0        # 거친 눈금 40 mm / 20°: 정답에서 30 mm 떨어져 있어도 보상이 기울기를 준다 (H1-reach 의 들기 끝 39 mm / 30°)


@configclass
class H1jRewards(RewardsCfg):
    """H1j (2026-11-29 사용자: π3 가 약지를 안 쓴다 -> 토크 분산 대신 '세 손가락이 다 받치게' 하는 보상, π2 = H2c 고정).
    H1 (6DoF 만) + 받침 항: 매 step w x min(중지·약지·소지 접촉력 / 1 N, 1) — 가장 약한 손가락이 1 N 이상 받치면 만점.
    분산 벌점과 달리 중지 힘을 줄이라고 하지 않고, 안 닿은 손가락만 끌어들인다. w 0.2 = 6DoF 만점 (1.0) 의 20 %."""
    name: str = "H1j"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_support3: float = 0.2
    support3_ref_n: float = 1.0


@configclass
class H1kRewards(RewardsCfg):
    """H1k (2026-11-29 14:30): H1j 의 받침 항을 '가장 약한 손가락' (min) 에서 '세 손가락 각각' (mean) 으로.
    H1j 는 약지가 거의 안 닿아 (옛 H1: 0.5 N 넘게 닿은 시간 4 %) min 이 82 회 중 80 회 0 — 학습 신호가 없었다.
    mean 이면 약지가 닿는 순간 바로 +w/3. 중지·소지는 이미 대부분 닿아 있어 거의 상수로 더해진다. w 0.3 (약지 몫 0.1 = 6DoF 만점의 10 %)."""
    name: str = "H1k"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_support3: float = 0.3
    support3_mode: str = "mean"
    support3_ref_n: float = 1.0


@configclass
class H1lRewards(RewardsCfg):
    """H1l (2026-11-29 밤): 약지만 따로 보는 항. H1k (세 손가락 평균 받침) 는 이미 닿는 중지·소지로 점수를 채워 약지가 0.03 N 으로 오히려 줄었다.
    약지 접촉력이 0.5 N 까지 차오를수록 + w (pose 구간 매 step). w 0.15 = 6DoF 만점 (1.0) 의 15 %. 처음부터 학습 (이어받기는 늘 무너짐)."""
    name: str = "H1l"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_ring: float = 0.15
    ring_ref_n: float = 0.5


@configclass
class H2Rewards(RewardsCfg):
    """H2 (2026-11-27 사용자, docs/3rd_sprint_plan.md): 엄지·검지 누르기 정책 π2. 파지는 고정 π3 의 몫이라 6DoF 정답값 항은 없다.
    한 에피소드 = 4 초 (80 step), 성공하면 바로 끝.
      접근: 엄지 끝 <-> 누르는 점 거리 커널 (검지로 누르는 꼼수 방지), 매 step 최대 0.5
      깊이: 이젝터 눌린 깊이 / 10 mm, 매 step 최대 1
      6DoF 유지 (작게, 사용자: 성공의 약 10 %): π2 시작 순간의 손 안 피펫 자세 대비 밀림 (mm / 5 + deg / 5) / 2 벌점 x 0.125
        -> 밀림 5 mm / 5° 로 4 초 내내면 합 −10. 엄지가 누르는 동안 검지가 받치기를 기대 (보상이 검지를 직접 말하지는 않는다)
      성공 +100 (10 mm 1 초), 실패 −10 (떨어뜨림·기울어짐·힘 초과). 떨림 벌점은 처음에는 없음."""
    name: str = "H2"
    succ_reward: float = 100.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    pre_dist_last_s: float = 0.0
    w_click_depth: float = 1.0
    w_click_slip: float = 0.125


@configclass
class H1bRewards(RewardsCfg):
    """H1b = π3-1 (2026-11-27 사용자): H1 (6DoF 오차만) + 3지 손가락 간 토크 분산 벌점. H1-hold 의 π3 는 약지를 안 쓰고 중지가 다 문다
    (누르기 준비 자세에서 중지 9.6 N, 소지 1.8 N, 약지 0 %) -> 세 손가락이 고르게 나눠 물게.
    분산 = Var_{중지·약지·소지} ( Σ_j∈f (τ_j / τ_ref)² ), 정책 구간 매 step − μ x 분산. μ 는 학습 명령에서 준다 (scripts/measure_spread3.py:
    π3 의 분산 벌점 합이 6DoF 보상 최대의 10 % 가 되는 값). 일찍 실패해서 벌점을 피하지 않게 실패 때 남은 step 만큼 한 번에 뺀다."""
    name: str = "H1b"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    spread_mu: float = 0.1
    spread_fingers: str = "three"
    fail_heat_remaining: bool = True


@configclass
class H1dRewards(RewardsCfg):
    """H1d = 새 π3 (2026-11-28 사용자: 이어받은 π3-1 이 100 회 만에 무너져 O2 base 에서 새로. 서로를 조금 신경 쓰게 -> π3 에 버튼 보상 약 33 %).
    H1b (6DoF + 3지 토크 분산 μ) + 누름 깊이 (딸깍 구간 매 step 깊이 / 10 mm x w_click_depth).
    크기: H1 teacher 끝의 6DoF 보상 에피소드 합 약 53, 규칙 누르기의 깊이 합은 w 1 에서 약 20 -> w 1.3 이면 26 = 전체 양의 보상의 약 33 %.
    엄지·검지가 '멈춤' 인 에피소드는 눌리지 않으므로 깊이 보상이 저절로 0. 6DoF 가 1 순위라 학습 중 6DoF 를 같이 본다."""
    name: str = "H1d"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    spread_mu: float = 0.0713       # scripts/measure_spread3.py (2026-11-28 00:07): 분산 벌점 합 = 6DoF 보상 최대의 10 %
    spread_fingers: str = "three"
    fail_heat_remaining: bool = True
    w_click_depth: float = 1.3


@configclass
class H2cRewards(RewardsCfg):
    """H2c = 새 π2 (2026-11-28 사용자: 서로를 조금 신경 쓰게 -> π2 에 6DoF 몫 약 33 %). H2 와 같은 항, 6DoF 유지 (밀림 벌점) 만 키움.
    성공 뒤에도 끝내지 않는다 (env success_ends False, 2026-11-28 00:10 결정: 실기 DualRunner 는 π2 를 4 초 끝까지 돌린다 -> 누른 뒤도 배워야 함).
    크기 (H2 teacher 끝 값으로 어림): 4 초 내내 돌면 양의 보상 = 성공 100 + 깊이 약 55 + 접근 약 20 = 약 175.
    밀림 벌점 합을 그 절반 (약 87 = 전체 크기의 33 %) 으로: 평균 밀림 (mm / 5 + deg / 5) / 2 약 1.2 x 80 step x w -> w 0.75 (H2 는 0.125).
    벌점이라 '안 누르면 밀림도 0' 이 되지만, 누르면 +155 − 87 > 0 이라 누르는 쪽이 이득으로 남는다 (학습 중 is_success 로 확인)."""
    name: str = "H2c"
    succ_reward: float = 100.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    pre_dist_last_s: float = 0.0
    w_click_depth: float = 1.0
    w_click_slip: float = 0.75


@configclass
class H2fRewards(RewardsCfg):
    """H2f (2026-11-29 밤): H2c 의 6DoF 밀림 벌점 (w 0.75) 을 점수로 바꿈 — 매 step + 0.75 x exp(−밀림). H2d·H2e 는 밀림 벌점을 키우자
    힘 초과로 일찍 끝내는 쪽을 배웠다 (벌점 + 종료 = 끝내면 이득). 점수면 일찍 끝날수록 손해. 4 초 만점 60 < 누르기 (성공 100 + 깊이 약 55) 라 누르는 쪽이 여전히 이득.
    env 쪽: 촉각 문턱 배율·채널 끊김 랜덤화 (실기 압력 상승이 sim 가정보다 작다, 2026-11-24 로그)."""
    name: str = "H2f"
    succ_reward: float = 100.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    pre_dist_last_s: float = 0.0
    w_click_depth: float = 1.0
    w_click_hold6: float = 0.75


@configclass
class H2tRewards(RewardsCfg):
    """H2t (2026-12-01 사용자): π2 는 '엄지로' 누른다, 검지는 받치기만. H2free (H2c + 밀림 0.125) 가 엄지를 위로 치우고 검지로 눌러
    버튼이 30 % 쯤만 눌리는 것을 막는다. env h2_thumb_only: 깊이 보상과 성공은 엄지가 버튼을 1 N 넘게 밀고 검지는 버튼에 안 닿을 때만.
    + 검지가 버튼에 닿으면 −0.5 / step, 검지를 규칙 기반 받침 자세 근처로 −0.5 x 평균 |오차| rad (0.2 rad 어긋나면 80 step 에 −8, 성공 100 대비 작게)."""
    name: str = "H2t"
    succ_reward: float = 100.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    pre_dist_last_s: float = 0.0
    w_click_depth: float = 1.0
    w_click_slip: float = 0.125
    w_index_cap: float = 0.5
    w_index_ref: float = 0.5


@configclass
class H1qRewards(RewardsCfg):
    """H1q (2026-12-02 사용자: 잔차 없이 짧은 π1). 들기 끝 (엄지·검지 고리로 매단 자세) 저장본에서 시작해 8 초 안에 손 안 6DoF 를 정답으로.
    H1 의 6DoF 항 (거친 눈금 4 배: 들기 끝은 정답에서 수십 mm) + 끝에 정답 범위 1 초 유지면 성공 20 + 엄지·검지 누르기 준비 자세 0.3 (끝으로 갈수록)."""
    name: str = "H1q"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_ti_ready: float = 0.3


@configclass
class H1q2Rewards(RewardsCfg):
    """H1q2 (2026-12-02 사용자: π3·π2 는 고정, π1 은 π3 시작 위치 (snap_pi1 중심) 에 10 mm / 10° 안으로). H1q 와 다른 점:
    엄지·검지 준비 자세 항 -> 손 20 관절 전체를 π3 시작 손 자세 (snap_pi1 평균) 로, 끝 2 초만 (H1q 는 3지를 한 번도 안 굽혔다).
    6DoF 항·성공·실패는 H1q 와 같다. 자세 진척 (w_rot_progress) 은 0 — 켠 비교 run 은 hydra env.rewards.w_rot_progress=5 (H1q2r)."""
    name: str = "H1q2"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_hand_ready: float = 0.3
    hand_ready_last_s: float = 2.0


@configclass
class H3Rewards(RewardsCfg):
    """H3 = 새 π3 '버티기' (2026-11-30 밤 사용자, 스킬 3 조각). π1 이 재파지를 끝낸 상태에서 시작해, 규칙 기반 엄지 누르기 + 피펫에 임의 힘·토크 외란을
    받는 동안 손 안 6DoF 를 정답에 붙잡는다. H1 (6DoF 만) + 손 안 흔들림 벌점 0.05 (재파지가 끝났으니 움직일 이유가 없다 — H1 때 조심한 '검지 밀어 올리기 막음' 이 없음)."""
    name: str = "H3"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05


@configclass
class H3TRewards(RewardsCfg):
    """H3T = H3 + 3지 토크 제곱 벌점 (2026-12-03 사용자: π3 만 토크 줄이기, 벌점 넣기 전·후 비교 — 대조군은 같은 이어받기를 H3 로).
    λ 1.0: H3 teacher 의 3지 mean (τ/τ_ref)² 가 step 당 약 0.086 → 벌점 약 −0.09 / step = 6DoF 보상 (약 0.5 / step) 의 약 15–20 %, 에피소드 (80 step) 합 약 −7 < 실패 벌점 10 + 남은 6DoF 보상."""
    name: str = "H3T"
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0


@configclass
class P4Rewards(RewardsCfg):
    """P4 = π4 '4지 파지' (2026-12-08 사용자, docs/plan_sprint3_1208.md): 엄지는 규칙 (rdy_push_tip -> push_tip 800 mA) 대로 누르고,
    검지·중지·약지·소지 16 관절이 그 반력 + 외란을 버티며 피펫을 잡는다. 목표 1 순위 = 누르기 성공 (규칙 엄지로 버튼 끝까지).
    H3T (6DoF 정답 + 손 안 흔들림 + 토크 제곱) 에 누르기 성공 항을 더했다:
      - 딸깍 판정 (ck_now_ok: 눌림·유지·쥠) 이 맞는 딸깍 구간 step 마다 +0.5, 끝에서 성공이면 +20
      - 토크 제곱 벌점은 정책 4지 16 관절 (env.t3_j0 = 4, 전류 효율 — 회의 조건이라 처음부터)"""
    name: str = "P4"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 0.5


@configclass
class PTRewards(RewardsCfg):
    """PT = πT '엄지 누르기' (2026-12-08): 고정 π4 (4지) 위에서 엄지 4 관절이 이젝터를 끝까지 누른다. H2t 처럼 접근·깊이 shaping + 성공.
      - 엄지 끝 ↔ 이젝터 누르는 점 거리 커널 (3 cm 눈금) 매 step 최대 0.5
      - 딸깍 구간 버튼 깊이 / 10 mm 매 step 최대 1, 딸깍 판정 (눌림·밀림 < 5 mm/5°·3지 접촉) 이 맞으면 +1, 끝에 성공 +20
      - 대기 구간에 미리 누르면 −0.5 x 깊이 (미리 눌린 버튼은 성공 판정에서 빠진다), 밀림 −0.25, 엄지 토크 제곱 −0.2 (전류)"""
    name: str = "PT"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_click_ok: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 0.25
    torque3_lambda: float = 0.2


@configclass
class P4RRewards(RewardsCfg):
    """P4R = π4 재학습 (고정 πT 엄지): P4 + 딸깍 밀림 벌점 −0.5 x (밀림 mm/5 + deg/5)/2 (πT 가 누르면 피펫이 9 mm 밀렸다)."""
    name: str = "P4R"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 0.5
    w_click_slip: float = 0.5


@configclass
class J20Rewards(RewardsCfg):
    """J20 = 20 관절 한 정책: P4 (자세 유지·딸깍 판정·성공·4지 토크) + 엄지 접근 0.5 (3 cm) + 깊이 1.0 + 미리 누르기 −0.5 + 밀림 −0.25."""
    name: str = "J20"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 0.5
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 0.25


@configclass
class P4FRewards(RewardsCfg):
    """P4F = 4지 π4 버튼 외력 버티기 (2026-12-09 사용자): P4R 과 같은 자세·딸깍 판정·밀림·성공, 토크 제곱 대신 4지 전류 합 [A] 벌점 −0.5 x Σ|I|."""
    name: str = "P4F"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    w_cur4: float = 0.5
    w_click_ok: float = 0.5
    w_click_slip: float = 0.5
    fail_remaining_per_step: float = 0.0   # P4F_c 부터 3.0 (CLI)


@configclass
class P4GRewards(RewardsCfg):
    """P4G (2026-12-09 새 sprint): P4F (P4F_f 설정) + 라그랑주 열 제약 (heat4), 선형 전류 벌점 cur4 끔."""
    name: str = "P4G"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    w_heat4: float = 1.0
    w_click_ok: float = 0.5
    w_click_slip: float = 0.2
    click_slip_clamp: float = 15.0
    fail_remaining_per_step: float = 4.0


@configclass
class P4GcRewards(RewardsCfg):
    """P4G_c (2026-12-09 22:40, 사용자: 외력을 잘 견디는 것이 목표). P4G 에서 열 끔, 외력 동안 밀림 보상을 키움."""
    name: str = "P4Gc"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    w_click_ok: float = 1.0
    w_click_slip: float = 1.0
    w_click_hold6: float = 1.0
    click_slip_clamp: float = 15.0
    fail_remaining_per_step: float = 4.0


@configclass
class P4HRewards(RewardsCfg):
    """P4H (2026-12-10 초안, 사용자와 같이 다듬을 것): 엄지·검지 자유 + 3지 residual, 엄지가 실제로 버튼을 누른다 (외력 없음).
    J20 (자세 유지·딸깍 판정·성공·4지 토크 + 엄지 접근·깊이·미리 누르기·밀림) + 열 제약 대신 토크 제곱 + face_hold (누를 수 있는 자리 0.5, 5 mm)."""
    name: str = "P4H"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5
    w_pose_rot: float = 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 0.5
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 0.25
    w_face_hold: float = 0.5        # 12-10 밤 첫 학습: 0.5 (sim 에서도 P4G_a_S 가 첫 step 에 버튼을 엄지 쪽으로 6 mm 당김)
    face_hold_scale_m: float = 0.005


@configclass
class P4HbRewards(RewardsCfg):
    """P4H_b (2026-12-11): P4H_a 가 대기 구간에 피펫을 42 mm·17° 돌리고, 누르는 동안 밀림이 기준 (5 mm·5°) 에 걸림 -> 자세 유지·밀림 벌점 키움.
    (손 안 자세 25 mm·12° 실패는 env_cfg Grasp4PressP4HbEnvCfg). P4H 전부 복사 (RewardsCfg 직접 상속 규칙)"""
    name: str = "P4Hb"
    succ_reward: float = 20.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 1.0      # P4H 0.5
    w_pose_rot: float = 1.0      # P4H 0.5
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 0.5
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0    # P4H 0.25
    w_face_hold: float = 0.5        # 12-10 밤 첫 학습: 0.5 (sim 에서도 P4G_a_S 가 첫 step 에 버튼을 엄지 쪽으로 6 mm 당김)
    face_hold_scale_m: float = 0.005


@configclass
class P4HcRewards(RewardsCfg):
    """P4H_c (2026-12-11 저녁, 사용자와 같이 정함): P4H_b 에서 성공 관련 보상 (click_ok + success 에피소드당 약 +1) 이 자세 (+60)·깊이 (+62) 보다
    너무 작아 3지 접촉 조건 (31 %) 을 무시함 -> click_ok 0.5 -> 2.0, success 20 -> 30. 시작 쥐기를 단단히 (start_push3_deg) 했으니 자세 보상 1.0 -> 0.5
    (자세는 30 mm·15° 실패로 막음). 3지 접촉 >= 2 성공 조건 유지, 미리 누르기 벌점 0.5 유지. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hc"
    succ_reward: float = 30.0   # P4Hb 20
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.5      # P4Hb 1.0
    w_pose_rot: float = 0.5      # P4Hb 1.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 2.0      # P4Hb 0.5
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0    # P4H 0.25
    w_face_hold: float = 0.5        # 12-10 밤 첫 학습: 0.5 (sim 에서도 P4G_a_S 가 첫 step 에 버튼을 엄지 쪽으로 6 mm 당김)
    face_hold_scale_m: float = 0.005


@configclass
class P4HdRewards(RewardsCfg):
    """P4H_d (2026-12-12 09:40, 사용자: "피펫 위치는 크게 상관없다, 누를 때 피펫이 안 움직이는지가 중요"). P4Hc 에서 시작 대비 자세 보상만 끔.
    누를 때 밀림 (click_slip 1.0) 과 성공 (30) · click_ok (2.0) 은 P4Hc 그대로. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hd"
    succ_reward: float = 30.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.0      # P4Hc 0.5 -> 0: 누르기 전 손 안 위치는 상관없음
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4HhRewards(RewardsCfg):
    """P4H_h (2026-12-16 20:20, 사용자: "엄지·검지도 줄여야 한다, 엄지엔 상대적으로 덜, 피크 벌점은 빼고"): P4Hd 에서 발열 벌점만 바꿈.
    torque3 (중지·약지·소지 12 관절, λ 1) -> heat (20 관절 가중 평균 (τ/τ_ref)², 엄지 가중 0.3, λ 1). 실기 정책 검지 전류가 규칙의 3 배였는데 벌점에서 빠져 있었다.
    예측: 검지·3지 전류 확실히 줄고 엄지는 조금, 성공률은 크게 안 떨어짐 (떨어지면 엄지 가중을 더 낮춤).
    + 20:45 덜 누르기 구멍 막기: 끝까지 돌았는데 10 mm 못 누르면 -30 (unpressed). P4H_rr0z/rr0s 가 50 회 만에 10 mm 도달 95.7 -> 13 % 로 빠짐
      (덜 누르면 밀림 벌점이 작고, 실패로 끝나지 않으니 벌점 0). 성공 +30 과 합쳐 누르기 성공·실패 차이 60. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hh"
    succ_reward: float = 30.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0     # P4Hd 1.0 -> heat 로 옮김
    heat_lambda: float = 1.0
    heat_fingers: str = "all"
    heat_thumb_w: float = 0.3
    w_unpressed: float = 30.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4Hd3Rewards(RewardsCfg):
    """P4H_d3 (2026-12-12 저녁, 안 B): 대기 구간에 눌러도 됨 -> 미리 누르기 벌점 0. 나머지 P4Hd 그대로. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hd3"
    succ_reward: float = 30.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.0     # P4Hd 0.5 -> 0: 대기 구간 누르기 허용 (밀림은 누르기 시작 순간부터 잼)
    w_click_slip: float = 1.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4Hd4Rewards(RewardsCfg):
    """P4H_d4 (2026-12-13 사용자 동의): P4Hd3 + 미리 누르기 벌점 0.5 되살림 + 누르기 시작 순간부터 밀림 벌점 (onset_slip 1.0). RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hd4"
    succ_reward: float = 30.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 1.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0
    w_onset_slip: float = 1.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4HeRewards(RewardsCfg):
    """P4H_e (2026-12-14 저녁 사용자 "학습 해야 됨, 최선"): P4Hd 에서 토크 벌점 (torque3, 3지만) 을 빼고 라그랑주 전류 제약 (손 20 관절, w_heat4) 으로 바꿈.
    목표 = 실기 규칙 30 회 누르기 6 s 의 ∑I²dt x 0.8 (env_cfg heat4/hot4_target). 바꾼 것은 이것 하나. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4He"
    succ_reward: float = 30.0
    fail_penalty: float = 10.0
    fail_penalty_click: float | None = 10.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    w_heat4: float = 1.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 1.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4HrRewards(RewardsCfg):
    """P4H_r (2026-12-17 낮, 사용자: "5 mm·5° 는 하쉬, task 가 되는 만큼 완화. 떨어뜨림은 절대 안 됨. 전류·열 벌점은 강하게"):
    P4Hh 에서 바꾼 것 - 실패 10 -> 50, 덜 누름 30 -> 50 (판정이 느슨해져도 '안 됨' 은 강하게), 발열 λ 1 -> 3 (성공 +30 과 같은 크기),
    밀림 벌점 기준을 판정과 분리해 5 mm·5° 고정 + 가중 1 -> 0.5 (판정은 env cfg 에서 9 mm·8°). 계획 docs/plan_relax_heat_1217.md.
    예측: 새 판정 성공 89.5 % (7350) -> 95 % 이상, 4지 토크 합 5.6 -> 규칙 4.35 아래. RewardsCfg 직접 상속 규칙으로 전부 복사"""
    name: str = "P4Hr"
    succ_reward: float = 30.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 3.0
    heat_fingers: str = "all"
    heat_thumb_w: float = 0.3
    w_unpressed: float = 50.0
    w_click_ok: float = 2.0
    w_pre_dist: float = 0.5
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 1.0
    w_pre_press: float = 0.5
    w_click_slip: float = 0.5
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.5
    face_hold_scale_m: float = 0.005


@configclass
class P4HsRewards(RewardsCfg):
    """P4H_s (2026-12-17 오후, 사용자 승인): '성공이 보상의 주인' 으로. P4Hr 에서 바꾼 것 (설계 의도 하나에 묶인 세 가지, docs/plan_relax_heat_1217.md 8 절):
    1) 매 step 열 벌점 (λ 3) 끔 -> 성공했을 때만 효율 보너스 +B x max(0, 1 - H/H_rule), B 30. P4H_r 는 성공을 팔아 전류를 줄였다 (93.9 -> 80.7 %)
    2) H = 관절별 (τ/τ_ref)² 시간 평균의 p-노름 p 4 (가장 뜨거운 관절이 결정, 엄지 가중 0.3). 평균이면 검지·중지 쏠림이 묻힘
    3) 유도 항 1/3 (click_depth 1 -> 0.3, pre_dist 0.5 -> 0.15, click_ok 2 -> 0.7, face_hold 0.5 -> 0.15), 성공 +30 -> +100. 유도 항 합 +136 이 성공 신호를 덮고 있었다
    예측: 성공률이 출발점 (P4H_r 7350 약 94 %) 근처를 지키며 가장 뜨거운 관절 (중지) 전류부터 내려감. 성공과 전류가 같이 내려가면 안 됨"""
    name: str = "P4Hs"
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 0.0
    heat_fingers: str = "all"
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    w_eff_bonus: float = 30.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.5
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.15
    face_hold_scale_m: float = 0.005


@configclass
class P4Hs6Rewards(RewardsCfg):
    """P4H_s6 (2026-12-17 저녁, 사용자 승인 "다 추천대로"): P4Hs 에서 효율 보너스 B 30 -> 6 하나만 바꿈 (설계는 RewardsCfg 직접 상속 규칙이라 P4Hs 필드를 복사).
    P4H_s2 (B 30) 7350 -> 7450: 성공 93.6 -> 86.9 %, H 0.230 -> 0.197, 4지 토크 6.76 -> 5.10. 성공 조건부여도 기울기 B/H_rule = 230 /H 라
    H 0.07 을 줄여 얻는 +14 /에피소드 > 성공 6.7 %p 잃는 -10 (성공 +100 / 실패 -50). B 6 이면 +2.8 < 성공 2 %p 의 3 -> 거래가 손해.
    예측: 성공 ~93 % 유지, 전류는 성공을 안 깎는 만큼만 천천히 감소 (안 줄 수도 있음)."""
    name: str = "P4Hs6"
    w_eff_bonus: float = 6.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 0.0
    heat_fingers: str = "all"
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.5
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.15
    face_hold_scale_m: float = 0.005


@configclass
class P4Hs0Rewards(RewardsCfg):
    """P4H_s0 (2026-12-17 21:20, 사용자 승인 "추천대로"): 대조군. P4Hs6 에서 효율 보너스 6 -> 0 (열 유인 전혀 없음) 하나만 바꿈.
    P4Hr (λ3) / P4Hs (B 30) / P4Hs6 (B 6) 모두 7350 -> 7450 에서 성공 93.6 -> 약 87 %, 4지 토크 6.8 -> 약 5.15 로 똑같이 감.
    가설: 열 보상 탓이 아니라 7350 이 튄 점 (rr0c 별도 평가 100 회마다 ±15 %p 출렁임, 7350 은 lr 점프 1 회 갱신으로 세게 쥐게 된 점) -> 평균으로 돌아감.
    예측: 가설이 맞으면 B 0 이어도 약 87 % 로 떨어짐. 93 % 를 지키면 열 항이 원인 (가설 틀림)."""
    name: str = "P4Hs0"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 0.0
    heat_fingers: str = "all"
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.5
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.15
    face_hold_scale_m: float = 0.005


@configclass
class P4HtRewards(RewardsCfg):
    """P4H_t (2026-12-18 01:30, 사용자 승인): "평소엔 헐겁게, 엄지가 누를 때만 4지를 꽉". 설계 의도 하나에 묶인 변경 (P4Hs0 대비):
    1) 자세 유지 압력 끔: 밀림 벌점 click_slip 0.5 -> 0, 면 유지 face_hold 0.15 -> 0 (누르기 전부터 꽉 쥐게 만든 압력)
    2) 매 step 4지 (검지~소지, 엄지 뺌) 전류² 벌점 heat_lambda 2.8, heat_fingers four. 규칙 수준 4지 토크 (4.35 N·m·s) 면 에피소드 합 약 -15
       (성공·실패 차이 150 의 10 %). 근거: P4H_r (λ3, 20 관절 엄지 가중 0.3) 에피소드 열 항 약 -35 에서 환산 (추측 계산, smoke 로 확인)
    3) 판정 (env cfg): 누름 7 mm 0.1 s (사용자: 실기 팁 빠짐 6~6.5 mm 의 걸림을 넘김), 밀림 20 mm·15° (재파지가 되돌림)
    변화율·관절 상한 hinge 벌점은 넣지 않음 (사용자 질문 -> 전류 제한 위치 제어가 이미 순간 최대를 막음, 떨림은 지표 dt4 로 보고 필요하면 추가)
    예측: 4지 Σ|τ| 의 누름/나머지 비율이 커지고 (나머지가 줄고), 에피소드 4지 토크 합 < 7350 (6.8), 성공 (7 mm·20·15) 은 7350 수준 유지."""
    name: str = "P4Ht"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4Ht2Rewards(RewardsCfg):
    """P4H_t2 (2026-12-18 01:50, 사용자 승인): P4Ht + 4지 피크 벌점 (w_peak4 20). 판정 깊이는 10 mm 로 되돌림 (env cfg).
    사용자: 전류 총량 (제곱 벌점) 과 별개로 맥스 피크가 튀지 않게. 7350 4지 에피소드 최대 |τ| 중앙 0.346 N·m (τ/τref 1.02) vs 규칙 0.188 (0.55)
    -> w 20 이면 7350 -20, 규칙 수준 -11 (제곱 벌점 7350 -36 / 규칙 -15 와 비슷한 크기). 변화율·관절 hinge 는 안 넣음.
    예측: 4지 피크가 0.35 에서 규칙 쪽으로, 누르지 않는 구간 4지 토크가 줄고, 성공 (10 mm·20·15) 은 7350 수준 유지."""
    name: str = "P4Ht2"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4HtnRewards(RewardsCfg):
    """P4H_tn (2026-12-18 01:55, ablation): P4Ht2 에서 피크 벌점만 끔 (w_peak4 0). 나머지 (판정 10 mm·20·15, 전류² λ 2.8) 같음.
    P4Ht2 와 비교해 피크 항이 4지 피크를 실제로 낮추는지, 성공을 깎는지 가른다 (보상 항은 ablation 으로 정당화)."""
    name: str = "P4Htn"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 0.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4HtrRewards(RewardsCfg):
    """P4H_tr (2026-12-18 03:10, 사용자 위임 "밤에 알아서"): P4Ht2 에서 하나만 바꿈 - 전류² 벌점을 누르기 (딸깍) 구간 밖에서만.
    근거: P4Ht2 7350->7500 에서 줄어든 4지 토크는 주로 누르는 중 (1.40->0.96 N·m), 나머지는 0.74->0.65 로 조금. 누를 때 덜 쥐어 밀림 3.8->5.3 mm,
    못 누름 (<3 mm) 3.3->5.5 %, 성공 94.9->92.2 %. 누르기 구간에 전류 벌점이 없으면 그때는 쥐고, 나머지 구간만 헐겁게 (사용자 목표 "누를 때만 꽉").
    피크 벌점 (w 20) 은 에피소드 전체 그대로 -> 누를 때도 튀지 않게. (같이 바뀌는 것: 벌점이 걸리는 시간이 줄어 전류² 총 벌점 크기도 줄어듦)
    예측: 성공 7350 수준 (약 95 %) 회복, 나머지 구간 4지 토크 < 0.65, 누름/나머지 비율 > 1.9, 4지 피크 약 0.3 이하."""
    name: str = "P4Htr"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_rest_only: bool = True
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4Ht0Rewards(RewardsCfg):
    """P4H_t0 (2026-12-18 05:35, 대조군, 사용자 위임 "밤에 알아서"): P4Ht2 에서 전류 벌점 둘 다 끔 (heat 0, peak 0). 판정·나머지 같음.
    P4Ht2·P4Htn 이 7350 에서 이어 학습하며 같이 떨어짐 (94 -> 87~75 %). 전류 벌점이 없어도 떨어지면 원인은 보상이 아니라 이어 학습 자체."""
    name: str = "P4Ht0"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 0.0
    heat_fingers: str = "four"
    w_peak4: float = 0.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4HtpRewards(RewardsCfg):
    """P4H_tp (2026-12-18 14:20, 주말 계획 2): P4Htr 에서 하나만 바꿈 - 누르기 (딸깍) 구간의 밀림 벌점을 다시 켬 (P4Hs0 값 w 0.5, 기준 5 mm·5°).
    근거: P4Htr 7400·7450 에서 누르는 구간 전류 벌점을 꺼도 누름/나머지 4지 토크 비율 1.47 그대로 -> 누를 때 꽉 쥐지 않는 이유는 전류 벌점이 아니라
    누를 때 버틸 이유 (밀림 벌점) 가 없어서라고 봄 (추측). 7350 (밀림 벌점 있음) 의 비율은 1.89.
    예측: 누름/나머지 비율 >= 1.9, 나머지 구간 4지 토크 < 0.69 (P4Htr), 누르는 동안 밀림 중앙 < 5 mm, 성공 약 95 % 유지.
    (사용자 연구 아이디어 '힘 줄 타이밍을 아는데 왜 늘 꽉?' 의 첫 확인: 누를 때 요구 + 나머지 전류 비용)"""
    name: str = "P4Htp"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_rest_only: bool = True
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.5
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005


@configclass
class P4Ht4iRewards(RewardsCfg):
    """P4H_t4i (2026-12-21 10:50, 사용자 "진행"): P4Ht2 (= P4Ht3c 보상) 에서 하나만 더함 - 누르기 구간 검지 받침 보상 w_index_press 0.25 (2 N 에서 포화).
    근거: 검지는 12-10 부터 자유 관절인데 1 순위 (t3cs2 S600s2) 는 누르는 동안 검지 0.9 N (중지 3.5·소지 4 N). 판정에 넣어도 0.1 s 만 맞으면 돼서
    검지 1 N 조건을 넣어도 지금 정책의 91.7 % 가 통과 -> 판정으로는 거의 안 바뀜, 보상으로 함. 크기: 80 step x 0.25 = 최대 +20 (지금 약 +9), 열 -10.7·피크 -10.1 과 비슷.
    가설: 엄지 누르는 반력을 검지가 가까이서 받치면 중지·소지 힘과 가장 뜨거운 4지 관절 전류가 준다.
    예측 (맞으면): 검지 힘 0.9 -> 1.5 N 이상, 중지+소지 힘 감소, 4지 최고 관절 전류 85 mA 아래, 밀림 7.8 mm 아래, 성공 95 % 유지.
    틀리면: 검지 힘만 오르고 4지 전류 합이 오름 (검지는 비용일 뿐)."""
    name: str = "P4Ht4i"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005
    w_index_press: float = 0.25
    index_press_ref_n: float = 2.0


@configclass
class P4HtRRewards(RewardsCfg):
    """P4H_tR (2026-12-21 15:40, 사용자: 누른 뒤 다음 규칙 모션 (거치대 걸기) 이 이어받을 상태로 돌려놓기, 동료의 모듈화 방식).
    P4Ht2 보상 그대로 + 복귀 구간 (누르기 끝 뒤 4 s) 두 항. 성공 +100 은 env 에서 '누르기 성공 그리고 끝 1 s 복귀 유지' 로 바뀜 (env_cfg ret_*).
      ret_pose  +0.3 x exp(-mm/5) x exp(-deg/5)  손 안 피펫 자세 -> 에피소드 시작 자세 (80 step 최대 +24)
      ret_joint +0.2 x exp(-최대 관절 차 deg/5)   손 목표 -> 시작 목표 rdy_push_tip (최대 +16)
    근거: 1 순위 student 의 손 안 자세 오차 (에피소드 평균) 8.6 mm·6.4° vs 규칙 4.0 mm·3.0°, 대기 중 이동 11.9 vs 0.7 mm -> 다음 규칙 모듈이 받는 상태가 규칙과 다름.
    예측: 복귀 통과율이 출발점 (t3cs2 7999 를 이 판정으로) 보다 오르고, 손 안 자세 오차가 규칙 수준 (~4 mm) 쪽으로, 대기 중 이동도 줄어듦 (안 옮기는 것이 되돌리기보다 쉬움).
    누르기 성공은 ~95 % 유지 기대. 빗나가면: 3지 접촉 (약지를 붙이려 피펫을 옮김) 과 '안 옮기기' 가 부딪히는지부터 본다."""
    name: str = "P4HtR"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005
    w_ret_pose: float = 0.3
    ret_pose_scale_mm: float = 5.0
    ret_pose_scale_deg: float = 5.0
    w_ret_joint: float = 0.2
    ret_joint_scale_deg: float = 5.0



@configclass
class P4HtR2Rewards(RewardsCfg):
    """P4H_tR2 (2026-12-21 17:50): P4HtR 에서 복귀 두 항의 세기·폭만 바꿈 (한 가지: 복귀 길잡이 세기).
    P4H_t3cR 결과 (8000 -> 8250): 복귀 통과 0 % 그대로, 관절 차 26.4° 그대로, 끝 피펫 자세 중앙 13.8 -> 36 mm 로 오히려 나빠짐, heat -20.9 -> -25.4.
    원인 (추측): 출발점 13 mm·10°·26° 에서 exp(-x/5) 가 0.01 아래라 기울기가 없고 (ret_pose 0.21/에피소드, 최대 24),
    복귀 80 step 동안의 전류 벌점이 이겨서 손을 풀어 피펫이 미끄러짐.
    바꿈: 폭 5 -> 15 (mm·°·관절°), 세기 0.3 -> 1.0, 0.2 -> 0.5 (80 step 최대 80 + 40, heat ~ -25 보다 큼).
    예측: 끝 자세 중앙이 13.8 mm 에서 줄어 8 mm 아래, 관절 차 26° 가 5° 쪽으로, 복귀 통과 > 0 %. 누르기 성공 ~95 % 유지."""
    name: str = "P4HtR2"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005
    w_ret_pose: float = 1.0
    ret_pose_scale_mm: float = 15.0
    ret_pose_scale_deg: float = 15.0
    w_ret_joint: float = 0.5
    ret_joint_scale_deg: float = 15.0


@configclass
class P4HtR2hRewards(RewardsCfg):
    """P4H_tR2h (2026-12-21 19:00, 사용자 승인 + "전류는 제일 후순위"): P4HtR2 에서 하나만 바꿈 - 복귀 구간 (k > k_ret) 에는 heat · peak4 벌점 없음.
    근거: R2f (7999 이어서, std 0.2) 85 회 동안 전류 H 0.168 -> 0.075, 끝 피펫 오차 12 -> 49 mm 가 같이 움직임 (누른 뒤 손을 풀어 아끼는 거래).
    복귀 4 s 는 실기에서 규칙이 300 mA 로 쥐는 구간이라 이 구간 전류를 아끼는 것은 목표가 아님. 누르는 동안의 전류 벌점은 그대로.
    예측: 끝 피펫 오차가 커지지 않음 (12 mm 근처 또는 줄어듦). 손 목표 26° (자유 검지) 는 이것으로 안 풀릴 수 있음 -> 그때 R3 (복귀 구간 규칙)."""
    name: str = "P4HtR2h"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005
    w_ret_pose: float = 1.0
    ret_pose_scale_mm: float = 15.0
    ret_pose_scale_deg: float = 15.0
    w_ret_joint: float = 0.5
    ret_joint_scale_deg: float = 15.0
    heat_ret_off: bool = True

@configclass
class P4Ht4hRewards(RewardsCfg):
    """P4H_t4h (2026-12-21 12:00, 사용자 정의 "검지를 catch 점에 걸어 두기"): P4Ht2 (= P4Ht3c 보상) 에서 하나만 더함 - 검지 걸이 보상
    + 0.15 x exp(-d / 2 cm) x (0.3 + 0.7 x 검지 접촉), 정책 에피소드 전 구간 (대기·누르기). d = 검지 Link03~05 ~ 피펫 catch 점 (쥘 때 검지를 거는 헤드 아랫면). 최대 약 +18.
    배경: 쥐기 규칙은 검지를 헤드 아랫면에 걸어 피펫을 들지만 rdy_push_tip 에서 뗀다 (12-07 skill 분리). 1 순위는 누르는 동안 검지 0.9 N (위치 무관).
    가설: 검지가 헤드 밑을 받치면 엄지 누르기 반력·피펫 무게를 가까이서 받아 중지·소지 힘과 손 안 이동이 준다 (사람이 피펫 쥐는 방식).
    예측 (맞으면): 검지-catch 거리 감소·접촉 증가, 대기 중 손 안 이동 11.9 mm 아래, 누를 때 밀림 7.8 mm 아래, 4지 최고 관절 85 mA 아래, 성공 95 % 유지.
    틀리면: 검지만 걸리고 4지 전류 합이 오름 (걸이는 비용일 뿐) 또는 엄지 누르기를 방해해 성공이 떨어짐."""
    name: str = "P4Ht4h"
    w_eff_bonus: float = 0.0
    succ_reward: float = 100.0
    fail_penalty: float = 50.0
    fail_penalty_click: float | None = 50.0
    w_pose_pos: float = 0.0
    w_pose_rot: float = 0.0
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 4.0
    w_inhand_vel: float = 0.05
    torque3_lambda: float = 0.0
    heat_lambda: float = 2.8
    heat_fingers: str = "four"
    w_peak4: float = 20.0
    heat_thumb_w: float = 0.3
    heat_p: float = 4.0
    heat_H_rule: float = 0.13       # 규칙 (rr0s05 model_7148) 을 P4Hs 판정으로 512 env 평가한 성공 에피소드 H 평균 0.1286 (12-17, logs/p4/evalHs2_model_7148.log). P4H_r 7350 은 0.223 -> 출발 보너스 약 -21
    w_unpressed: float = 50.0
    w_click_ok: float = 0.7
    w_pre_dist: float = 0.15
    pre_dist_scale_m: float = 0.03
    w_click_depth: float = 0.3
    w_pre_press: float = 0.5
    w_click_slip: float = 0.0
    slip_ref_mm: float | None = 5.0
    slip_ref_deg: float | None = 5.0
    w_face_hold: float = 0.0
    face_hold_scale_m: float = 0.005
    w_index_hook: float = 0.15
    index_hook_scale_m: float = 0.02
