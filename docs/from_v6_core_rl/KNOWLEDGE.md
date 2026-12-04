# v6_core_rl 에서 넘겨받은 것 — 손 안 재파지 (팁 위치 맞추기) 과제용

작성 2026-12-04, 원본 레포 `/home/wr/rl_project/v6_core_rl` (브랜치 `3rd_sprint_eddie`, 커밋 `fdc9046`).
같은 손 (Allegro V6 F, V6_Force_R) · 같은 스캔 피펫 · 같은 Isaac Lab 환경에서 3 주 (11-17 → 12-04) 동안 배운 것을 새 과제에 맞춰 정리했다.

같이 둔 보고서 (영상·그림이 안에 든 html 한 파일):
- `3rd_sprint_final_1204.html` — 최종 보고서. 맨 위 3 주 요약·얻은 것·다음 할 일, π1/π3/π2 영상, 실기 결과, latent 분석
- `3rd_sprint_halfway_1201.html` — 반환점 보고서 (12-01)
- `mdp_design.html` — 옛 R11 MDP (관측·행동·보상·랜덤화 설계 문서의 모양 참고용)

---

## 1. 새 과제와 옛 과제의 관계

새 과제: 규칙 기반 모션으로 피펫을 집은 뒤, 오케스트레이터가 비전으로 준 목표 좌표에 **피펫 팁이 오도록 손 안에서 피펫을 조금 옮긴다** (3 지 파지 상태에서 3 지 ~ 5 지를 꿈질거려 손 안 자세를 바꿈, 큰 변화는 아님).

**옛 과제의 π1 (H1q 계열) 이 거의 같은 문제다.** π1 = 들기 끝 상태에서 시작해 10 초 동안 손 20 관절을 움직여 손 안 피펫 6DoF 를 **고정된 정답 하나** 로 가져다 두는 정책. sim 성공 89 % (H1q4s800, 범위 10 mm / 10°), 실기에서 11 번 중 10 번 놓치지 않았다.

다른 점 = **목표가 하나가 아니라 매번 다르다 (goal-conditioned)**, 그리고 맞춰야 하는 것이 피펫 6DoF 전체가 아니라 **팁 점 (3D 위치, 필요하면 축 방향)**.

| | 옛 π1 (H1q4) | 새 과제 |
|---|---|---|
| 시작 | 규칙 기반 들기 끝 저장본 (`h2_snapshots.py --zero --k <k0>`) | 같음 — 규칙 기반 집기 끝 저장본 |
| 목표 | 손바닥 기준 피펫 자세 하나 (`H1S_TARGET_P/Q`, `PI3_START`) | 매 에피소드 뽑는 목표 (팁 위치 Δ) — **관측에 넣어야 한다** |
| 성공 | 끝 1 초 동안 6DoF 오차 < 10 mm / 10° | 팁 오차 < x mm 유지 (x 는 구멍 공차로 정함) |
| 행동 | 손 20 관절 목표 변화량 (`action_mode delta`) | 같은 것으로 시작 추천 |
| 끝 처리 | 마지막 5 초 3 지 목표를 넘겨받을 범위로 조임 (squeeze) | 다음 동작 (끼우기) 을 누가 하느냐에 따라 |

---

## 2. 가져다 쓸 코드 (원본 레포 경로)

- 환경: `source/pipet_lab/pipet_lab/tasks/grasp3_press/`
  - `env.py` — 기본 env (팔 경로 = 규칙 기반, 손 = 정책, 촉각·접촉 센서, 도메인 랜덤화, 전류 상한)
  - `env_h3.py` — **저장본에서 에피소드 시작** (상태 복원·첫 관측), 피펫 외란
  - `env_h1q.py` — π1: 짧은 에피소드, 6DoF 정답, 끝 조임. **새 과제의 출발점으로 가장 가깝다**
  - `env_cfg.py` — `Grasp3PressH1q*EnvCfg` (h1q_s, h1q_hold_s, pose_tol, squeeze), `H1S_TARGET_*`
  - `rewards/hold3.py` — `H1qRewards`, `H1q2Rewards` (6DoF 자세 커널 + 손 준비 + 성공·실패), `H3Rewards` (+ 토크 벌점 `torque3`)
  - `rewards/terms.py`, `rewards/cfg.py` — 보상 항을 설계 class 로 관리 (설계끼리 물려받지 않기, 학습에 쓴 설계 값은 안 바꾸고 새 class)
- `source/pipet_lab/pipet_lab/click.py pipette_in_palm` — 손바닥 기준 피펫 자세 (팁 위치 계산도 여기서 피펫 좌표의 팁 오프셋을 곱하면 됨)
- `source/pipet_lab/pipet_lab/rl/rma.py`, `agents/rsl_rl_rma_cfg.py`, `agents/rsl_rl_distill_cfg.py` — RMA teacher (특권 관측) → student (관절 이력 30 x 40 → ẑ)
- `source/pipet_lab/pipet_lab/rl/train_eval.py` — 학습 중 결정적 평가·영상·wandb (`--eval_interval N --eval_video`), `_stagger_restart` (평가 뒤 다시 시작 버그 고친 것)
- `source/pipet_lab/pipet_lab/video_overlay.py OverlayVideo` — 촉각·깊이 패널 영상
- `scripts/h2_snapshots.py` — 상태 저장본 만들기, `scripts/h1q_pool_snapshots.py` — 시작 상태 풀
- `scripts/rsl_rl/eval_policy.py` (`RECORD_POSE=1` 손 안 자세 궤적), `play.py --video`
- 실기: `pipet_rl_deploy/` (`policy_core/policy_runner.py`, `run_policy_core.py`, 묶음 `bundles/`), `scripts/export_deploy_bundle.py --check` (sim 대조), `pipet_rl_deploy/tools/run_experiment.py` · `analyze_experiment.py` (실기 반복 시험·분석)
- 에셋: 스캔 피펫 `assets/parts/pipet_1130.stl` (변형 `scan`, `PIPET_MODEL=scan`), 손 `configs/sim_lab.yaml hand_model v6_f_r`

## 3. 환경·물리 값 (조심할 것)

- Isaac Sim 6.0.1.0 (pip) + Isaac Lab `~/IsaacLab_3.0.0` (`51b4fb54184f`), venv `~/env_isaaclab` (Python 3.12), torch 2.10.0+cu128, rsl-rl-lib 5.0.1. 원본 `docs/ENVIRONMENT.md`, `scripts/check_env.py`
- 쿼터니언은 **(x, y, z, w)** (Lab 3.0). 단독 스크립트의 `sim.reset()` 은 init_state 관절각을 안 쓴다
- 물리 120 Hz, 정책 20 Hz, 마찰 1.0
- **손 actuator**: yaml 기본 (11-30 동료 실측) armature 0.00016, 토크 한계 0.23 N·m, Kp 2.4, Kd 0.068. 3rd sprint 의 H 계열 정책은 `HAND_ACT_SET="armature=0.01,effort_limit=0.92"` 로 학습·평가한 것이 있다 → **새 과제는 시작 전에 어느 쪽인지 정하고 고정**
- 손 actuator 는 implicit (explicit PD 는 발산). 토크 = `data.applied_torque`
- 손가락 자기 충돌 켜고 `filter_hand_self_pairs()` 로 안 닿는 쌍 끄기
- 촉각: 실기와 같은 18 채널 (`p18`), 0/1 문턱 + EMA 0.05 s. **실기 압력 상승은 sim 가정보다 훨씬 작다** (쥐는 동안 대부분 문턱 아래) → 촉각을 관측에 쓸 거면 실기 로그로 문턱을 다시 잡거나 빼고 시작
- play·평가는 학습 때 hydra 인자를 다시 읽지 않는다 — 같은 `env.…` 인자를 붙인다
- GPU 32 GB: 3072 env teacher ≈ 16.6 GB, 2048 ≈ 12 GB. 학습 2 개 동시도 합 30 GB 안이면 가능 (각 1.3–1.5 배 느림)
- 실기 토크 = |전류| x 1.125 N·m/A

## 4. 배운 것 (새 과제에 바로 해당)

1. **잘게 쪼개고, 규칙 기반 위에서 시작한다.** 집기는 규칙 기반 그대로, 손 안 옮기기만 학습 (옛 π1 과 같은 분할). 들기 끝 저장본에서 시작하는 짧은 에피소드 (10 초) 가 긴 시퀀스 위 잔차 (24 초) 보다 빨리, 잘 배웠다.
2. **Residual / 기준 모션은 성공하지 못한 모션이어도 출발점으로 충분했다** (옛 기준 모션은 sim 누르기 0 mm). 다만 π1 은 결국 잔차 없이 목표 변화량 (delta) 행동이 더 잘 됐다.
3. **목표를 관측에 넣는 goal-conditioned 정책으로**: 옛 π1 은 정답 하나에 맞춰졌기 때문에 다른 목표로 못 간다. 새 과제는 목표 (팁 위치 Δ, 손바닥 기준) 를 관측에 넣고, 에피소드마다 작은 범위에서 뽑고, **범위를 커리큘럼으로 넓힌다** (옛 HoldVar 에서 ± 12° 다양화를 한 번에 줬다가 실패 → 폭 반 + 커리큘럼이 교훈).
4. **넘겨주는 지점이 가장 위험하다.** 다음 동작 (끼우기, 다른 정책 또는 규칙 기반) 이 받을 손 상태가 학습 때 본 분포 안이어야 한다. 옛 학습 π2 는 sim 94 % 였지만, 실기에서 넘겨받은 3 지 전류·자세·ẑ 가 sim 밖이라 0 / 5 (적분 행동 폭주). 끝 상태를 일정하게 만드는 '조임' (squeeze) 이 도움이 됐다.
5. **실기에서 보이는 신호만 관측에 쓴다.** 실기에는 엄지 막힘 신호가 없었다 (촉각·토크 ≈ 0). 새 과제는 **팁 위치를 실기에서 무엇으로 아는가** (비전? 관절 + 기구학 추정?) 를 먼저 정해야 한다 — sim 에서 특권 정보 (피펫 실제 자세) 로만 되는 정책은 실기에서 못 쓴다 → RMA teacher (특권) → student (관절 이력 + 비전 추정 팁) 구조.
6. **sim 토크·전류는 실기와 크게 다를 수 있다** (실기 π1 3 지 토크 = sim 의 3.7 배, 조임 구간에 전류 상한까지 밂). 토크 벌점을 넣는다면 실기 전류로 확인한 것만 믿는다. π3 토크 벌점 (`torque3`, λ 1) 은 sim 에서 성공 유지하며 3 지 토크 −44 % 였지만 그걸 받는 π2 가 무너졌다 (짝 문제).
7. **비교는 평가 지표로**: 마지막 checkpoint, 결정적 정책, 1000 에피소드 이상 (성공률·실패 원인·오차·전류). 학습 보상·학습 중 성공률은 계속 착각을 만들었다.
8. **이어 학습 (`--resume`) 은 처음 100 회 안에 무너지는 일이 반복됐다** (5 번, lr 3e-4 에서도; rsl_rl 이 lr 을 cfg 값으로 되돌리는 것 의심, 미확정). 새 과제에서 파인튜닝을 계획한다면 먼저 원인부터 확인.
9. **영상으로 눈 확인 후 채택.** 수치만 좋은 정책이 이상한 자세 (피펫 통째로 감싸 쥐기, 55° 눕히기) 를 배운 적이 여러 번 있다.
10. 실험 로그·실기 결과는 시각·묶음 이름과 함께 남기고, 실기 시험은 묶음 여러 개를 번갈아 5 회씩 (`run_experiment.py`).

## 5. 새 과제 설계 제안 (출발점)

- **시작 상태**: 규칙 기반 집기 끝 저장본 풀 (위치 랜덤화 포함) — `h2_snapshots.py` + `h1q_pool_snapshots.py` 방식
- **목표**: 손바닥 기준 팁 위치 Δ (예: ± 3 mm 에서 시작 → ± 10 mm 커리큘럼), 필요하면 축 기울기 Δ (± 3°)
  - 오케스트레이터 좌표 (월드) → 팔 자세로 손바닥 기준으로 바꿔 정책에 준다. 팔이 일부를 보정할 수 있으면 손은 남은 작은 오차만
- **관측**: 손 20 관절·직전 행동·목표 Δ·현재 추정 팁 오차 (실기에서 얻을 수 있는 것만), 특권 = 실제 피펫 자세·접촉력·질량·마찰
- **행동**: 손 20 관절 목표 변화량 (또는 3 지만 + 엄지·검지 고정부터 시작해 넓히기)
- **보상**: 팁 위치 커널 (거친 + 고운 2 단) + 성공 유지 보상 + 떨어뜨림 실패 벌점 + 손 안 속도 (흔들림) 작은 벌점, 토크 벌점은 성공 뒤에 넣기
- **성공**: 팁 오차 < 공차 를 1 초 유지, 놓치지 않음
- **지표**: 성공률, 팁 오차 중앙·p90, 놓침 비율, 3 지 토크 합·관절 피크 토크, 걸린 시간
- **먼저 확인**: 규칙 기반 집기 뒤 행동 0 일 때 팁 위치의 퍼짐 (= 맞춰야 할 오차의 크기), 손가락만으로 팁을 몇 mm 움직일 수 있는지 (도달 범위)
