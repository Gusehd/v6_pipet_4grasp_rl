# v6_pipet_regrasp_rl

피펫 손 안 재파지 강화학습 (FR5 + Allegro V6 F, Isaac Lab). 규칙 기반 모션으로 피펫을 쥔 뒤,
노즐 끝이 목표 위치에 오도록 **손가락만으로** 피펫을 조금 옮긴다 (팔 미세 보정 없음, 2026-12-04 결정).

배경·교훈: `docs/from_v6_core_rl/KNOWLEDGE.md`. 설치: `docs/ENVIRONMENT.md`.

## 목표 (2026-12-04 사용자)

팁 랙 위에서 노즐이 팁에 안 들어가면, 오케스트레이터가 비전으로 **평면에서 x, y 로 몇 mm 어긋났는지** 알려 준다.
정책은 그 값을 받아 **손가락만으로** 피펫을 고쳐 쥐어 노즐을 팁 중앙에 맞추고, 팔은 위치를 바꾸지 않고 그대로 내려가 끼운다.

- 먼저: 피펫의 방향을 바꿔 노즐을 옮긴다. 길게는 6DoF 재파지
- 정해지지 않은 것: 정책 입력의 자세한 모양, 실기에서 노즐 위치를 재는 방법 (모션캡처 없음)

## 상태 (2026-12-04)

앞 과제의 코드와 에셋을 옮겨 온 단계다. 이 과제용 환경 (목표를 매번 뽑는 goal-conditioned env) 은 아직 없다.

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
