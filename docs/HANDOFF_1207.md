# 인수인계 (2026-12-07)

12-04 ~ 12-05 세션에서 한 일과 다음 할 일. 새 세션은 `CLAUDE.md` → 이 문서 → `docs/from_v6_core_rl/KNOWLEDGE.md` 순서로 읽는다.

## 1. 지금 상태 한 줄

재파지 teacher 두 개 (3 지 / 손 전체) 가 1,500 회까지 학습을 마쳤고, 학습 중 평가 성공률은 94.8 % / 97.1 % 다.
**최종 평가 (1000 에피소드 이상) 와 영상 확인은 아직 안 했다.** 12-05 새벽에 NVIDIA 드라이버가 자동 업데이트되어 (580.178 → 580.196) 재부팅 전에는 새 프로세스가 GPU 를 못 썼기 때문이다 (CUDA 오류 804).

## 2. 과제 (사용자가 정한 것)

- 규칙 동작 (CES_2027) 으로 피펫을 집고 팁 위까지 간다. 비전 오케스트레이터가 평면 어긋남 (dx, dy) 을 준다.
- RL 은 그 값을 받아 **팔은 그대로 두고 손만으로** 피펫을 다시 쥐어 노즐 (피펫 끝) 을 팁 중심에 맞춘다. 그다음 팔은 원래대로 내려 꽂는다.
- 먼저 방향 (기울기) 만 바꾸는 것이 목표다. 길게 보면 6 DoF.
- 팔 미세 보정은 하지 않는다. 손 토크 한계는 0.92 N·m.
- 촉각은 앞 과제와 같은 문턱의 0/1 로 관측과 이력에 넣는다.
- 지표: 노즐과 목표 원 중심의 거리 (끝, 궤적 중 최소) 와 수직도.
- 학습 방식: 팔 끝을 고정하고 목표 원을 x, y 로 무작위로 옮긴 뒤 손만으로 맞춘다.
- 실기에서는 정답 (노즐의 실제 위치) 을 잴 수단이 없다. 모션캡처나 카메라가 없어서 평가 방법이 고민이다.
- **두 skill 로 나눔 (12-07 결정)**: skill 1 재파지 5지 (= B) -> 규칙 엄지·검지 떼기 -> skill 2 파지 유지 3지 (외력 버티기). README 목표 절.
- **예상 목표 (12-07 상사 제안)**: 촉각 기반 (국소) 탐색. 꽂아 볼 때 압력 센서 결과로 어긋남을 추론해 팔이 보정하거나, 같은 탐색을 RL 로 손에서 푼다. 향후 선 꽂기의 기초. 자세한 내용은 README 목표 절.

## 3. 학습 결과

| run | 폴더 (`logs/rsl_rl/regrasp/`) | 행동 | 100 회 | 1,500 회 (학습 중 평가, 반경 5 mm) |
|---|---|---|---|---|
| A `G1rs_teacher` | `2026-12-04_21-12-26_G1rs_teacher` | 3 지 12 관절 | 78.8 % | 성공 94.8 %, 1 mm 안 82.5 %, 끝 0.45 mm, 기울기 1.9° |
| B `G1Allrs_teacher` | `2026-12-04_21-16-17_G1Allrs_teacher` | 손 전체 20 관절 | 23.1 % | 성공 97.1 %, 1 mm 안 83.5 %, 끝 0.50 mm, 기울기 1.8° |
| 행동 0 (기준) | — | — | — | 성공 8.2 %, 끝 5.4 mm, 기울기 2.0° |

- 성공 = 2 mm, 5° 안에 1 초 머묾. 둘 다 학습 난이도 10 mm (가장 어려운 단계) 까지 올라갔다.
- 200 회 이후로는 A 93 ~ 97 %, B 95 ~ 98 % 에서 오르내리고 뚜렷하게 나아지지 않았다. 같은 teacher 를 다시 학습하면 500 회 정도로 충분할 것 같다.
- 두 run 모두 마지막 checkpoint `model_1499.pt` 가 있다. wandb 업로드도 끝났다 (프로젝트 `pipet_regrasp`).
- 학습 인자: 3072 env, 32 step, `env.delta_max_rad=0.02`, 보상 전체 1/10 (hydra 인자). 실제 값은 각 run 의 `params/env.yaml` 에 있다 (succ 2.0, fail 1.0, w_noz_xy 0.1, w_noz_tilt 0.04, w_noz_in 0.05, w_noz_z 0.01, w_inhand_vel 0.005, w_action_rate 0.001).
- 실패한 첫 시도 3 개 (`G1_teacher`, `G1All_teacher`, `G1d02_teacher`) 는 보상이 너무 커서 가치 손실이 약 100 이었고 배우지 못했다. 폴더에 `STOPPED.txt` 가 있다. 보상을 1/10 로 줄이자 해결됐다 (가치 손실 약 0.8). `RmaActor` 는 정책과 가치가 몸통을 공유해서 가치 기울기가 정책을 덮기 때문이다.

## 4. 다음 할 일 (순서대로)

1. **GPU 확인**: `nvidia-smi` 가 나오는지, `python -c "import torch;print(torch.cuda.is_available())"` 가 True 인지.
2. **최종 평가** (각 1024 env × 2 회 = 2,048 에피소드, 반경 5 / 0 / 10 mm, 한 번에 하나씩):
   ```bash
   cd ~/rl_project/v6_pipet_regrasp_rl && source ~/env_isaaclab/bin/activate
   export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
   D=logs/rsl_rl/regrasp/2026-12-04_21-12-26_G1rs_teacher
   ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_eval.py --headless --task Pipet-Regrasp-G1-Direct-v0 \
     --num_envs 1024 --rounds 2 --checkpoint $D/model_1499.pt --r 5 0 10 --traj $D/traj_r5.npz > logs/regrasp/eval_G1rs_teacher.log 2>&1
   # B 는 D=...G1Allrs_teacher, --task Pipet-Regrasp-G1All-Direct-v0, 로그 eval_G1Allrs_teacher.log
   ```
   로그에 `[eval] 학습 때 값: delta_max_rad = 0.02` 줄이 있는지 꼭 본다. 이 값을 run 의 `env.yaml` 에서 읽는 코드는 커밋 전이고, 실제 평가로는 처음 돌린다.
3. **영상**: `traj_r5.npz` (키: q, noz, nozq, pipj, tgt, e, th, tact, dt, center; 모양은 step × env × …) 로 정책 동작 영상을 만든다. `scripts/insert_render.py` 는 규칙 동작용 (`rollout.npz`, `t_app`, `mark_*` 필요) 이라 그대로는 안 된다. 복사해 `regrasp_render.py` 를 만든다. 패널: 장면, 노즐 근접, 위에서 본 (노즐 − 목표) xy 와 목표 원, **촉각 0/1 패널** (CLAUDE.md 규칙). 성공·실패·중간 사례를 몇 개씩 만든다.
4. 영상을 눈으로 확인하고 사용자에게 보낸다 (A, B 비교). 그 뒤 **정리 문서를 만들지 묻는다.**
5. 성공률 80 % 이상이면 계획상 다음은 **student** 다. 실기에서 얻을 수 있는 정보만 쓰고 (dx, dy) 는 한 번만 받는다. 촉각 있음 / 없음을 비교한다.

## 5. 아직 정리 안 된 것 (커밋은 사용자가 요청할 때만)

- `scripts/regrasp_eval.py` 수정 (위 2 번의 env.yaml 읽기) 이 커밋 안 됐다.
- `G1Rewards` 기본값이 아직 10 배 큰 값이다. 기본값을 1/10 로, `delta_max_rad` 기본을 0.02 로 바꾸자고 제안할 것. README 18 줄 ("결과는 아직 없다") 과 계획서도 갱신해야 한다.
- 계획서 아티팩트: https://claude.ai/artifact/2Gv762erQNiGJwXNAfnnrD (로컬 `docs/plan_regrasp_1204.html`). 보상 1/10, delta 0.02, 실제 종료 시각은 아직 반영 안 됐다.
- GitHub `Gusehd/v6_pipet_regrasping_rl` (비공개) `main` 은 `19df98f` 까지. RL 코드만 올린다 (오케스트레이터·CES 는 올리지 않음).
- 드라이버 자동 업데이트를 막을지 사용자에게 물을 것 (추천: NVIDIA 패키지만 unattended-upgrade 에서 빼기). 관리자 권한이 필요하고 같은 PC 의 다른 사용자에게도 영향이 있다.

## 6. 코드 위치

- 패키지 `source/pipet_regrasp/pipet_regrasp/` (editable 설치). task 폴더 `tasks/grasp3_press/`
  - `insert_path.py` 팔 경로·손 시각표, 손목 보정 `wrist_fix()`
  - `env_insert.py` 규칙 동작 전체, 이력 58 = 관절 40 + 촉각 18
  - `regrasp_cfg.py` 설정만. **설정 파일에서 env 코드를 import 하면 Kit 이 시작할 때 죽는다** (free(): invalid pointer)
  - `env_regrasp.py` `RegraspEnv`. 저장본 (`logs/regrasp/snap_ready.pt`, 2008 개, 85 / 15 % 학습 / 평가 분리) 에서 시작한다. 커리큘럼은 0 → 2 → 5 → 10 mm (성공률 > 0.7 이면 올림). 평가 반경은 5 mm 고정.
  - `rewards/regrasp.py` `G1Rewards`, `agents/rsl_rl_rma_cfg.py` `RegraspRmaPPORunnerCfg`
- task id: `Pipet-Regrasp-G1-Direct-v0` (3 지), `Pipet-Regrasp-G1All-Direct-v0` (손 전체), `Pipet-Insert-Rule-Direct-v0` (규칙 동작)
- 스크립트: `regrasp_train.sh` (학습 + 끝나면 평가), `regrasp_eval.py`, `regrasp_snapshots.py`, `wandb_follow.py`, `insert_rollout.py` / `insert_stats.py` / `insert_render.py` (규칙 동작)
- 로그: `logs/regrasp/{train,run,eval,wandb}_<RUN>.log`

## 7. 알아 둘 것

- 스캔 피펫의 root 는 노즐 끝이다. 노즐 어긋남의 약 90 % 는 기울기로 설명된다 (축이 약 150 mm 위). 5 mm ≈ 1.9°, 10 mm ≈ 3.8°.
- 규칙 동작만으로는 손목 보정 뒤 기울기 중앙 3.5°, 노즐 어긋남 중앙 6.8 mm 다. 잘 쥔 비율은 49 %.
- 속도 (RTX 5090 32 GB): 3072 env 14 GB, 13 s/회. 3072 짜리 두 개를 동시에 돌리면 각각 2 배 느려진다 (약 26 s/회, 합 30 GB). 6144 env 23 GB, 21 s/회.
- **프로세스 끄기**: `pkill -f` / `pgrep -f` 는 명령을 실행한 셸 자신도 잡는다 (셸이 두 번 죽었다). Kit 은 SIGTERM 을 무시한다. `ps -eo pid,args | grep "[i]saaclab/bin/python scripts/rsl_rl/train.py.*run_name X "` 로 pid 를 찾아 `kill -9` 한다. wrapper (`bash scripts/regrasp_train.sh`) 는 `/proc/PID/environ` 의 RUN 으로 구분해 먼저 끈다.
- GPU 를 쓰는 학습이 돌 때는 다른 GPU 작업 (렌더, 평가) 을 같이 돌리지 않는다. 학습이 끝난 뒤 자동 평가가 같은 소스를 다시 import 하므로 학습 중에는 환경 코드를 고치지 않는다.
- 아직 모르는 것: 팁이 실제로 꽂히는 한계 (2 mm·5° 는 가정), 실기에서 두 번째 축을 잴 방법, 꽂을 때 밀림 (sim 팁은 충돌이 없다), 팔 속도 (추정값).
- 이 정책은 피펫의 실제 자세를 아는 teacher 이고, 팁과 부딪히지 않는 sim 에서 잰 결과다. 실기에 바로 쓸 정책이 아니다.
