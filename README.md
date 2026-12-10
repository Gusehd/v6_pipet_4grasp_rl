# v6_pipet_regrasp_rl

피펫 손 안 재파지 강화학습 (FR5 + Allegro V6 F, Isaac Lab). 규칙 기반 모션으로 피펫을 쥔 뒤,
노즐 끝이 목표 위치에 오도록 **손가락만으로** 피펫을 조금 옮긴다 (팔 미세 보정 없음, 2026-12-04 결정).

배경·교훈: `docs/from_v6_core_rl/KNOWLEDGE.md`. 설치: `docs/ENVIRONMENT.md`.

## 목표 (2026-12-04 사용자)

팁 랙 위에서 노즐이 팁에 안 들어가면, 오케스트레이터가 비전으로 **평면에서 x, y 로 몇 mm 어긋났는지** 알려 준다.
정책은 그 값을 받아 **손가락만으로** 피펫을 고쳐 쥐어 노즐을 팁 중앙에 맞추고, 팔은 위치를 바꾸지 않고 그대로 내려가 끼운다.

- 먼저: 피펫의 방향을 바꿔 노즐을 옮긴다. 길게는 6DoF 재파지

### 두 skill 로 나눈다 (2026-12-07 결정)

```
규칙: 3지로 집어 팁 위로 이동 -> [RL skill 1: 재파지, 5지] -> 규칙: 엄지·검지 떼기 -> [RL skill 2: 파지 유지, 3지] -> 규칙: 내려가 꽂기·돌리기
```

- **skill 1 재파지 (5지, 20관절)**: (dx, dy) 를 받아 피펫을 움직여 노즐을 목표로 옮긴다. 1차 teacher B (`G1Allrs_teacher`) 가 이것이다
- **엄지·검지 떼기는 규칙 동작**: 연결 동작일 뿐이라 RL 로 풀지 않는다. 떼는 동안 노즐이 얼마나 밀리는지 먼저 잰다
- **skill 2 파지 유지 (3지 = 중지·약지·소지, 12관절)**: 엄지·검지를 뗀 상태에서 꽂기·돌리기 외력을 받아도 피펫 6DoF 가 바뀌지 않게 쥔다. 시작 = skill 1 끝 상태 + 규칙 떼기. 앞 과제 H3 (누르는 동안 3지로 자세 유지) 와 가깝다
- 1차 teacher A (3지로 위치까지 맞춤, 엄지·검지 고정) 는 참고 결과로 남긴다
- 정해지지 않은 것: 정책 입력의 자세한 모양, 실기에서 노즐 위치를 재는 방법 (모션캡처 없음)

### 예상 목표 (2026-12-07 상사 제안)

- **촉각 기반 (국소) 탐색**: 팁에 꽂아 볼 때 (시도할 때) 압력 센서 결과로 어긋난 방향을 추론해 보정한다. 비전 (dx, dy) 없이, 또는 비전이 틀렸을 때도 맞출 수 있게 한다
  - 방법 1: 촉각으로 추론한 값으로 **팔이** 보정한다
  - 방법 2: 같은 탐색을 **RL 로 손에서** 풀어 손 안 재파지로 맞춘다 (지금 과제의 연장)
- 이 기술은 향후 **선 꽂기** (케이블·커넥터 삽입) 의 기초가 된다
- 필요한 것: 팁과 부딪히는 sim (지금 팁은 그림), 접촉 때 촉각 패턴과 어긋남의 관계 데이터

## 상태 (2026-12-04)

계획서: `docs/plan_regrasp_1204.html`. 1차 teacher 두 개 (3지 / 손 전체) 를 12-04 저녁에 학습 시작했다. 결과는 아직 없다.

- 규칙 동작 (집기 -> 고쳐 잡기 -> 팁 위 -> 내려가 원 그리기 -> 들어올리기) 을 sim 에서 재생: 팁 위까지 잘 쥐고 간 비율 약 50 - 58 %
- 손목 보정: CES 자세 그대로면 sim 의 피펫이 12° 기울어 (실기 사진은 거의 수직) 끼우기 자세의 손목만 되돌렸다 (`insert_path.py wrist_fix`) -> 중앙 3.5°
- 기준 (행동 0, 목표 반경 5 mm, 512 에피소드): 성공 8.2 %, 끝 거리 중앙 5.4 mm. 성공 = 끝 1 초 동안 2 mm, 5° 안 (가정한 기준)
- 팁은 아직 부딪히지 않는다 (목표는 점). 팔 속도는 추정값

## 실행

```bash
source ~/env_isaaclab/bin/activate && export OMNI_KIT_ACCEPT_EULA=YES
uv pip install -e source/pipet_regrasp --no-deps      # 처음 한 번

# 규칙 기반 들기 끝 상태 저장 (--k -1 = 들기 끝)
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/h2_snapshots.py --headless \
  --task Pipet-Grasp3Press-H1sHold-Direct-v0 --zero --k -1 --num_envs 1024 --rounds 1 --out logs/h1q/snap_lift.pt \
  --set dr_pos_xy_m=0.005 dr_pos_z_m=0.003 dr_yaw_deg=5 "dr_btn_k=(0.7,1.4)" "dr_hand_kp=(0.9,1.1)" "dr_current=(0.9,1.1)"
```

- 손 토크 한계는 0.92 N·m (2026-12-04 결정, `configs/sim_lab.yaml hand_actuator`). 환경변수를 따로 줄 필요 없다
- 저장본 (`logs/`) 은 git 에 없다. `env_h1q`, `env_h3`, `env_h2` 는 저장본이 있어야 돈다

```bash
# 재파지 학습 (순서대로)
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_snapshots.py --headless --num_envs 2048 --rounds 2     # 시작 상태 logs/regrasp/snap_ready.pt
TASK=Pipet-Regrasp-G1-Direct-v0 RUN=G1_teacher nohup setsid bash scripts/regrasp_train.sh > logs/regrasp/run_G1_teacher.log 2>&1 &
python scripts/wandb_follow.py logs/rsl_rl/regrasp/<run 폴더>      # 기록을 wandb (프로젝트 pipet_regrasp) 로
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_eval.py --headless --num_envs 1024 --rounds 2 --checkpoint <model.pt> --r 5 0 10   # checkpoint 없으면 행동 0

# 규칙 동작 재생 영상
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/insert_rollout.py --headless --num_envs 512
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/insert_render.py --headless --enable_cameras --out logs/insert/insert_rule.mp4
```

task: `Pipet-Regrasp-G1-Direct-v0` (3지 12 관절), `Pipet-Regrasp-G1All-Direct-v0` (20 관절), `Pipet-Insert-Rule-Direct-v0` (규칙 동작, 정책 없음).
코드: `tasks/grasp3_press/` 의 `regrasp_cfg.py`, `env_regrasp.py`, `env_insert.py`, `insert_path.py`, `rewards/regrasp.py`.
설정 파일에서 env 코드를 import 하지 말 것: Kit 이 켜질 때 죽는다 (`regrasp_cfg.py` 머리말).

## 폴더

| 경로 | 내용 |
|---|---|
| `source/pipet_regrasp/` | Isaac Lab 확장 패키지. task 는 `tasks/grasp3_press/` (출발점 `env_h1q.py`) |
| `configs/` | 물리·피펫·거치대 값. 거치대는 파일이 아니라 `layout.py` 가 이 값으로 만든다 |
| `assets/` | 팔 + 손 (`fr5_v6_f_r`), 스캔 피펫 (`pipette_scan`), 손 원본 USD (`V6_F_R`) |
| `upstream/pipet_rl/` | 팀원 레포에서 코드가 읽는 파일만 (설정 yaml, `demo_1.yaml`, 팔·센서 메시) |
| `scripts/` | 학습·평가·재생, 상태 저장본, 에셋 변환, 확인 |

## 출처

모두 `/home/wr/rl_project/v6_core_rl` (브랜치 `3rd_sprint_eddie`, 커밋 `fdc9046`) 에서 2026-12-04 에 가져왔다.
그 레포 안에서의 원출처 (팀원 `pipet_rl`, Isaac Lab 템플릿) 는 그쪽 README 의 출처 표를 본다.

바꾼 것:
- 패키지 이름 `pipet_lab` -> `pipet_regrasp` (같은 venv 에 옛 패키지가 설치되어 있어 섞이지 않게)
- `configs/sim_lab.yaml` 의 기본 피펫 `real` -> `scan`, 손 토크 한계 0.23 -> 0.92 N·m
- `scripts/check_env.py`, `docs/ENVIRONMENT.md` 의 레포 주소와 피펫 이름

가져오지 않은 것: 옛 피펫 변형 (`real`, `big`, `long` 등) 과 옛 손 (`v6_force_r`) 의 USD, xArm, 실기 실행 코드 (`pipet_rl_deploy`), 학습 로그·체크포인트·저장본

옮긴 뒤 확인 (1024 env, 들기 끝, 같은 조건): 엄지 접촉 옛 75.2 % / 새 73.2 %, 검지 75.0 % / 73.5 %, 자세 오차 중앙 44.1 / 44.1 mm.
