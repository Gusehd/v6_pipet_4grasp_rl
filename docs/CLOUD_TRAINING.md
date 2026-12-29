# 코드 리뷰·클라우드 학습 안내 (2026-12-29)

브랜치는 **`real-test-1215`** 를 본다 (`main` 은 12-10 에 멈춰 있다). 로봇 손 (FR5 + Allegro V6) 이 피펫을 다루는 정책 두 개를 Isaac Lab 에서 학습한다.

| 정책 | 하는 일 | 학습 task |
|---|---|---|
| 재파지 (RG) | 집은 피펫을 손 안에서 고쳐 쥔다. 규칙 동작 11.6 초를 5 초로 줄인 기준 동작에 보정을 더한다 | `Pipet-RG1-Direct-v0`, `Pipet-RG2-Direct-v0` |
| 엄지 누르기 (P4H) | 네 손가락으로 쥐고 엄지로 팁 버리기 버튼을 누른다 | `Pipet-Grasp4Press-P4Ht3c-Direct-v0` |

둘 다 선생 (sim 안에서만 알 수 있는 값까지 봄) 을 먼저 배우고, 학생 (실제 로봇에서 얻는 값만 봄) 이 따라 배운다. 로봇에는 학생을 올린다.

## 1. 리뷰는 여기부터
`source/pipet_regrasp/pipet_regrasp/` 아래:
1. `tasks/grasp3_press/rg_cfg.py`, `env_rg.py`: 재파지 설정과 환경
2. `tasks/grasp3_press/rewards/regrasp.py` 의 `RG1Rewards`, `RG2Rewards`: 보상
3. `tasks/grasp3_press/env.py`: 공통 환경 (행동, 전류 상한, 관측). `env_h3.py`: 저장된 시작 상태에서 시작
4. `rl/rma.py`: 선생·학생 구조. `scripts/rsl_rl/train.py`: 학습 시작점
5. `deploy/run_push_tip.py`, `deploy/policy_runner.py`: 실제 로봇 실행

`env_cfg.py` 에는 실험마다 만든 설정이 쌓여 있다. 지금 쓰는 것은 `Grasp4PressP4Ht3cEnvCfg` 와 그 부모들이다.

## 2. 설치
`docs/ENVIRONMENT.md` 2 절 그대로 (Isaac Sim 6.0.1, Isaac Lab 커밋 `51b4fb54184f`, rsl-rl-lib 5.0.1). 단, 받는 주소와 브랜치는:
```bash
git clone -b real-test-1215 https://github.com/Gusehd/v6_pipet_4grasp_rl.git && cd v6_pipet_4grasp_rl
```
6) 의 USD 만들기까지 꼭 한다. 아래는 모두 이 폴더에서:
```bash
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; mkdir -p logs/rg logs/p4
```

## 3. 시작 상태 (git 의 `logs/` 는 비어 있다)
- 재파지: 만든다 (몇 분). `$IS -p scripts/rg_snap.py --headless --num_envs 2048 --rounds 2 --out logs/rg/snap_rg.pt`
- 엄지 누르기: 실기 자세에 맞춘 파일이라 따로 받는다. `cp assets/start_states/snap_r2s_1215.pt logs/p4/`

## 4. 되는지 먼저 확인 (몇 분)
```bash
$IS -p scripts/rsl_rl/train.py --headless --task Pipet-RG2-Direct-v0 --agent rsl_rl_rma_cfg_entry_point --num_envs 64 --max_iterations 2 --run_name smoke --logger tensorboard
```
끝에 `Training time` 이 나오면 된다.

## 5. 재파지 학습 (실기에 쓰는 RGSd 를 만든 순서)
```bash
T="$IS -p scripts/rsl_rl/train.py --headless --num_envs 4096 --logger tensorboard agent.save_interval=50"
S="--agent rsl_rl_rma_cfg_entry_point"
# 1) 선생 1 단계 (200 회째 저장본을 씀)  2) 선생 2 단계: 다음 규칙 동작까지  3) 관측 지연 넣기  4) 학생
$T --task Pipet-RG1-Direct-v0 $S --max_iterations 201 --run_name RG1a
$T --task Pipet-RG2-Direct-v0 $S --max_iterations 500 --run_name RG2a --resume --load_run <RG1a 폴더 이름> --checkpoint model_200.pt
$T --task Pipet-RG2-Direct-v0 $S --max_iterations 300 --run_name RG2d --resume --load_run <RG2a 폴더 이름> --checkpoint <마지막 model_*.pt> env.dr_obs_delay=2
$T --task Pipet-RG1-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --max_iterations 400 --run_name RGSd --load_run <RG2d 폴더 이름> --checkpoint <마지막 model_*.pt> env.dr_obs_delay=2
# 평가 (1024 회)
$IS -p scripts/rg_eval.py --headless --num_envs 1024 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint <RGSd 의 마지막 model_*.pt> --out logs/rg/eval_RGSd.npz
```
폴더 이름은 `logs/rsl_rl/regrasp/` 아래에 있다. 새로 배우면 숫자가 조금 다를 수 있다.

## 6. 자원과 시간 (RTX 5090 32 GB, RAM 30 GB, env 4096 에서 잰 값)
| | GPU 메모리 | RAM | 시간 |
|---|---|---|---|
| 학습 하나 | 약 14.5 GB | 약 23 GB | RG2a 3 시간, RG2d 1 시간 50 분, RGSd 2 시간 10 분 |

GPU 메모리보다 **RAM 이 먼저 모자랄 수 있다.** 다른 GPU 종류에서는 돌려 본 적이 없다.

## 7. 파이프라인을 만들 때 꼭
- **시작하다가 멈추는 일이 있다** (12-29 에 2 시간 반을 잃었다). 오류도 종료도 없이 로그만 멈춘다. 8-10 분 안에 `Learning iteration` 이 안 나오면 끄고 다시 시작하게 한다. 예: `scripts/guard_1229.sh`
- 결과는 보상이 아니라 `rg_eval.py` 의 "연결 성공" (1024 회) 으로 비교하고, 채택 전에 영상을 본다
- 저장본은 `logs/rsl_rl/` 에만 남는다. 클라우드 기계를 끄기 전에 따로 옮긴다
- `scripts/chain_*.sh` 는 이 PC 의 앞 학습 결과를 전제로 한 실험 기록이라 그대로는 안 돈다. 순서를 볼 때만 쓴다

## 확인한 것 (2026-12-29)
GitHub 에서 새로 받은 사본으로 USD 만들기 -> 시작 상태 -> 두 task 의 선생 학습 2 회 (env 64) 가 도는 것까지 확인했다. 설치 (2 절) 는 이미 깔린 PC 라 처음부터 해 보지는 않았고, 5 절 전체를 사본에서 다시 돌려 보지도 않았다.
