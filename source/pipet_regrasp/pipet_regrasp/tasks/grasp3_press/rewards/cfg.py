"""보상 설계의 틀: 항마다의 가중치·매개변수 (기본은 모두 0 = 그 항을 쓰지 않음).

설계 하나 = 이 class 를 **직접** 물려받아 쓰는 항을 모두 적은 class 하나 (press5.py, hold3.py). 설계끼리는 물려받지 않는다 —
한 설계의 값을 보려고 다른 설계를 거슬러 올라갈 일이 없게. 항의 계산은 terms.py, 어느 환경이 어느 설계를 쓰는지는 env_cfg 의 `rewards = …` 한 줄.
"""
from isaaclab.utils.configclass import configclass


@configclass
class RewardsCfg:
    name: str = ""                  # 설계 이름 (R11, O2 …). 학습 로그·env.yaml·실기 묶음에 남는다

    # ---------- 끝날 때 ----------
    succ_reward: float = 0.0        # 성공한 step 에 +
    w_fast: float = 0.0             # 성공했을 때 + w x (기준 에피소드 길이에서 아낀 정책 step 수)
    fail_penalty: float = 0.0       # 실패로 끝난 step 에 −
    fail_penalty_click: float | None = None   # 딸깍 구간에서 실패했을 때의 벌점. None = fail_penalty 와 같음
    click_slip_clamp: float = 4.0   # click_slip 벌점의 밀림 상한 (기준 배수, 4 = 20 mm/20°). 크게 밀려도 기울기가 남게 키울 수 있음 (P4F_d 12-09)
    fail_remaining_per_step: float = 0.0   # 실패로 끝나면 남은 step x 이 값을 한 번에 뺀다 (일찍 떨어뜨려 벌점 피하기 막기, P4F 12-09)
    fail_heat_remaining: bool = False   # 실패로 끝나면 남은 step 만큼 지금 step 의 발열 (+ 분산) 벌점이 계속된 것으로 한 번에 뺀다

    # ---------- 전력 ----------
    heat_lambda: float = 0.0        # 매 step − λ x mean_j (τ_j / τ_ref)²   (τ_ref = env_cfg tau_ref_nm)
    heat_fingers: str = "all"       # 위 평균에 넣는 관절: "all" = 손 20 관절 / "three" = 중지·약지·소지 12 관절 / "four" = 검지~소지 16 관절
    heat_rest_only: bool = False    # 12-18 P4Htr: True 면 heat 벌점을 누르기 (딸깍) 구간 밖에서만 (누를 때는 마음껏 쥐게)
    heat_ret_off: bool = False      # 12-21 P4HtR2h: True 면 복귀 구간 (k > k_ret) 에는 heat · peak4 벌점 없음 (누른 뒤 손을 풀어 전류를 아끼는 거래를 없앰)
    w_peak4: float = 0.0            # 12-18 P4Ht2: 4지 에피소드 최대 |τ|/τ_ref (정책 step 평균) 가 새로 커진 만큼 − w x 증가분. 에피소드 합 = − w x 에피소드 최대 (terms.peak4)
    w_unpressed: float = 0.0       # 끝까지 돌았는데 기준 깊이만큼 못 누른 에피소드 벌점 (terms.unpressed, 12-16)
    w_eff_bonus: float = 0.0       # 12-17 P4Hs: 성공으로 끝난 step 에 + B x max(0, 1 - H / heat_H_rule) (terms.eff_bonus). 실패면 0 -> 전류를 아끼려 성공을 팔 수 없음
    heat_H_rule: float = 1.0        # 규칙 모션의 H (같은 sim 에서 잰 값, scripts/rsl_rl/eval_policy.py 'heat_H')
    heat_p: float = 1.0             # H 의 관절 p-노름 지수 (env.heat_H)
    slip_ref_mm: float | None = None   # click_slip 벌점 정규화 기준 (12-17 P4Hr). None = 성공 판정 max_slip_mm
    slip_ref_deg: float | None = None
    heat_thumb_w: float = 1.0       # heat 가중 평균에서 엄지 4 관절 (0-3) 가중치 (12-16 P4Hh: 엄지는 누르기에 힘이 필요해 덜 건다). 1.0 = 예전과 같음
    spread_mu: float = 0.0          # 매 step − μ x Var_f( Σ_j∈f (τ_j / τ_ref)² ): 손가락 간 토크 분산
    spread_fingers: str = "all"     # 위 분산을 낼 손가락: "all" = 5 손가락 / "three" = 중지·약지·소지 (H1b, 2026-11-27 사용자: 약지를 안 쓰고 중지가 다 문다)
    torque3_lambda: float = 0.0     # 매 step − λ x mean_j∈3지 (τ_j / τ_ref)²: 중지·약지·소지 12 관절 토크 제곱 벌점 (H3T, 2026-12-03 사용자: 이름은 발열이 아니라 토크, 제곱 유지). env.heat3_acc 를 쓴다

    # ---------- 쥐기 (매 step) ----------
    w_contact3: float = 0.0         # + w x (중지·약지·소지 중 피펫에 닿은 수 / 3)
    w_support3: float = 0.0         # + w x min_f∈{중지,약지,소지} min(접촉력_f / support3_ref_n, 1), pose 구간만 (2026-11-29 H1j: 가장 약한 손가락도 받치게)
    support3_mode: str = "min"      # "min" = 가장 약한 손가락만 (H1j: 약지가 안 닿으면 늘 0 이라 신호가 없었다) / "mean" = 세 손가락 각각 (H1k)
    support3_ref_n: float = 1.0     # 위 항에서 '충분히 받친다' 고 보는 손가락 접촉력 [N] (assumed)
    w_ring: float = 0.0             # + w x min(약지 피펫 접촉력 / ring_ref_n, 1), pose 구간만 (H1l, 2026-11-29: 약지만 따로 — 평균 받침 H1k 는 중지·소지로 채워 약지를 안 씀)
    ring_ref_n: float = 0.5         # [N] (assumed)
    w_index_press: float = 0.0      # 12-21 P4Ht4i: + w x min(검지 피펫 접촉력 / index_press_ref_n, 1), 누르기 (딸깍) 구간만. 엄지 반력을 검지가 받치는지
    index_press_ref_n: float = 2.0  # [N] 1 순위 student 누르는 동안 중지 ~3.5 N, 소지 ~4 N, 검지 0.9 N (12-21 1024 평가)
    w_index_hook: float = 0.0       # 12-21 P4Ht4h: + w x exp(-d / index_hook_scale_m) x (0.3 + 0.7 x 검지 접촉), 정책 에피소드 전 구간. d = 검지 ~ catch 점 (env.index_hook_dist)
    index_hook_scale_m: float = 0.02
    w_ret_pose: float = 0.0          # 12-21 P4HtR 복귀 구간 손 안 자세 (exp(-mm/scale) x exp(-deg/scale))
    ret_pose_scale_mm: float = 5.0
    ret_pose_scale_deg: float = 5.0
    w_ret_joint: float = 0.0         # 12-21 P4HtR 복귀 구간 손 목표 - 시작 목표 최대 관절 차
    ret_joint_scale_deg: float = 5.0
    w_tilt: float = 0.0             # − w x 피펫 기울기 [rad]
    w_inhand_vel: float = 0.0       # 들기 뒤 − w x min(손바닥 기준 피펫 각속도 [rad/s] + 10 x 속도 [m/s], 5): 손 안에서 돌거나 흔들리지 않게
    w_pre_dist: float = 0.0         # + w x exp(− 엄지 끝 ↔ 누르는 점 거리 / pre_dist_scale_m)
    pre_dist_scale_m: float = 0.01  # 위 거리 보상의 길이 눈금
    pre_dist_last_s: float = 0.0    # > 0 이면 위 보상을 딸깍 전 이 시간 [s] 과 딸깍 구간에만 준다 (0 = 모든 step)

    # ---------- 손 안 6DoF 를 정답값에 (H 계열, 2026-11-26) ----------
    w_pose_pos: float = 0.0         # pose 구간 매 step + w x exp(− 손바닥 기준 피펫 위치 오차 / pose_pos_scale_m)  (정답 = env_cfg pose_target_p)
    w_pose_rot: float = 0.0         # pose 구간 매 step + w x exp(− 자세 오차 [deg] / pose_rot_scale_deg)        (정답 = env_cfg pose_target_q)
    pose_pos_scale_m: float = 0.01
    pose_rot_scale_deg: float = 5.0
    pose_coarse: float = 0.0        # > 0 이면 위 두 항을 (exp(−x/눈금) + exp(−x/(pose_coarse x 눈금))) / 2 로: 멀리서도 기울기가 있게 (exp(−3) = 0.05 라 30 mm 에서는 신호가 거의 없다)

    w_rg_pose_ok: float = 0.0       # RG (12-22 재파지 residual) 2 단계: 정책 끝에서 자세 성공이면 한 번 +
    w_rg_noz: float = 0.0           # RG 2 단계: 다음 규칙 동작 끝에서 한 번 + w x exp(- 노즐 거리 / rg_noz_mm)
    rg_noz_mm: float = 5.0
    # ---------- 노즐을 목표 원 중심에 (G 계열 = 재파지, 2026-12-04). e = 노즐-목표 xy 거리 [mm], th = 수직에서 벗어난 각 [deg], env_regrasp 가 잰다 ----------
    w_noz_xy: float = 0.0           # + w x (exp(−e / noz_fine_mm) + exp(−e / noz_coarse_mm)) / 2
    noz_fine_mm: float = 3.0
    noz_coarse_mm: float = 12.0
    w_noz_tilt: float = 0.0         # + w x exp(−max(th − noz_tilt_free_deg, 0) / noz_tilt_scale_deg)
    noz_tilt_free_deg: float = 4.0  # 10 mm 옮기려면 약 3.8° 기울어야 해서 여기까지는 깎지 않는다
    noz_tilt_scale_deg: float = 3.0
    w_noz_in: float = 0.0           # + w x [e < g_tol_mm 이고 th < g_tol_deg]
    w_tact_center: float = 0.0      # + w x min(켜진 촉각 채널 수, 3) / 3 (2026-12-07 D1: 보수적 촉각에서 센서 중앙으로 쥐게. 채널 끊김 랜덤화 전 값)
    w_ti_contact: float = 0.0       # − w x [엄지·검지 피펫 접촉력 > h_ti_contact_n] (skill 2: 규칙으로 뗐는데 다시 닿음)
    w_pose_dead: float = 0.0        # − w x 평균 max(|손 목표 − 시작 목표| − pose_dead_rad, 0) / pose_dead_rad (중지·약지·소지)
    pose_dead_rad: float = 0.1
    w_noz_z: float = 0.0            # − w x min(|시작 때 대비 노즐 높이 변화| / 5 mm, 1)

    # ---------- 누르기 ----------
    w_pre_press: float = 0.0        # 딸깍 구간 전 매 step − w x min(버튼 눌림 / pressed_m, 1): 미리 누르지 않게
    w_click_depth: float = 0.0      # 딸깍 구간 매 step + w x min(버튼 눌림 / pressed_m, 1)
    w_click_ok: float = 0.0         # 딸깍 구간 매 step + w x [성공 조건이 지금 모두 맞음]
    w_cur4: float = 0.0             # 매 step − w x 4지 (검지~소지 16 관절) 전류 합 [A] = Σ|τ| / 1.125 (P4F, 2026-12-09 사용자: 전류 합을 줄인다). env.cur4_a
    w_heat4: float = 0.0            # P4G (2026-12-09): 라그랑주 열 제약 항 배율 (λ 는 env_p4f.py 가 갱신). env.i2_step, env.lam
    w_face_hold: float = 0.0        # P4H (2026-12-10 실기: 버튼을 엄지에 너무 가깝게 끌어와 못 누름): 매 step + w x exp(− 버튼 누르는 점이 손바닥 기준 시작 자리에서 옮겨진 거리 / face_hold_scale_m). env.face_err_mm
    face_hold_scale_m: float = 0.005
    w_click_slip: float = 0.0       # 딸깍 구간 매 step − w x min((밀림 mm / 기준 + 회전 deg / 기준) / 2, 4)
    w_onset_slip: float = 0.0       # P4H_d4: 대기 구간에 버튼이 눌리기 시작한 뒤 매 step − w x 그 순간 대비 밀림 (click_slip 과 같은 식). cfg.press_onset_mm 필요
    w_index_cap: float = 0.0        # 딸깍 구간 매 step − w x [검지가 버튼 (이젝터) 에 닿음] (H2t, 2026-12-01: 엄지로 누르기)
    w_ti_ready: float = 0.0
    w_hand_ready: float = 0.0       # H1q2: 끝 hand_ready_last_s 초 동안 + w x 램프 x exp(−손 20 관절의 π3 시작 손 자세 대비 평균 |오차| / 0.15 rad)
    hand_ready_last_s: float = 2.0
    w_rot_progress: float = 0.0     # H1q2r: step 마다 + w x (직전 자세 오차 − 지금 자세 오차) / 30° (퍼텐셜 shaping)         # H1q: 매 step + w x 진행 비율 x exp(−엄지·검지 8 관절의 누르기 준비 자세 대비 평균 |오차| / 0.15 rad)
    w_index_ref: float = 0.0        # 딸깍 구간 매 step − w x 검지 4 관절의 규칙 기반 참조 대비 평균 |오차| rad (검지는 받침 자세로)
    w_click_hold6: float = 0.0      # 딸깍 구간 매 step + w x exp(−밀림) (H2f, 2026-11-29): 벌점이 아니라 점수라 일찍 끝내면 손해 (H2d·H2e 의 힘 초과 꼼수 방지)

    # ---------- 부드러움 ----------
    w_action_rate: float = 0.0      # 매 step − w x mean (a_t − a_{t−1})²
    w_action_acc: float = 0.0       # 매 step − w x mean (a_t − 2 a_{t−1} + a_{t−2})²: 왔다 갔다 하는 떨림만
    w_hold_speed: float = 0.0       # 유지 구간 (들기 끝 ~ 딸깍 시작) 매 step − w x mean |손 관절 속도| [rad/s]
