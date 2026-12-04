# 실행 환경 (기준)

다른 PC 에서 같은 결과가 나오게 하려고 적어 둔 기준이다. **기준 = ai5090 PC, 2026-11-21 실제 설치 상태.**
새 PC 에서는 아래 순서로 설치하고 `python scripts/check_env.py` 로 맞는지 확인한다.

원래 5090 PC 는 Isaac Sim 6.0.1 (pip) 과 Isaac Lab 커밋이 아래와 같다는 것만 확인했다 (2026-11-20).
나머지 패키지 버전은 그 PC 에서 `check_env.py` 를 돌려 확인해야 한다 (미확인).

## 1. 기준 버전

| 항목 | 값 | 비고 |
|---|---|---|
| OS | Ubuntu 24.04.4 LTS, 커널 7.0.0-38 | |
| GPU | NVIDIA GeForce RTX 5090 (32 GB) | 드라이버 595.91.07 |
| CPU / RAM | Intel i9-14900K / 30 GB | RAM 이 env 수의 한계 (아래 4 절) |
| Python | 3.12.9 (uv 로 만든 venv `~/env_isaaclab`) | uv 0.11.19 |
| Isaac Sim | **6.0.1.0** (pip, `isaacsim[all,extscache]`) | 바이너리 설치 (6.0.1 rc) 와 baseline 결과 같음 |
| Isaac Lab | **커밋 `51b4fb54184f`** (`v3.0.0-beta2.patch1` 뒤 4 번째, 2026-07-14) | `~/IsaacLab_3.0.0`, isaaclab 6.1.16 |
| isaaclab-physx / isaaclab-rl | 1.1.3 / 0.5.7 | Isaac Lab 커밋에 딸려 옴 |
| torch | **2.10.0+cu128** (CUDA 12.8), torchvision 0.25.0+cu128 | |
| rsl-rl-lib | **5.0.1** | `pipet_regrasp/rl/rma.py`, `wandb_core.py` 가 이 버전 내부에 맞춰져 있음 |
| wandb | **0.27.2** (고정) | 0.31 은 rsl_rl 5.0.1 과 안 맞는다 (`Settings(start_method=...)` 오류) |
| 그 밖 | numpy 2.5.5, scipy 1.17.0, gymnasium 1.2.1, warp-lang 1.13.0, tensordict 0.15.6, imageio 2.37.2 + imageio-ffmpeg 0.8.1 | 전체 목록: `docs/env/requirements_lock.txt` |
| 물리 엔진 | PhysX (GPU), 120 Hz, 정책 20 Hz | `configs/sim_lab.yaml` |

`docs/env/requirements_lock.txt` 는 `uv pip freeze` 결과 (로컬 편집 설치인 isaaclab*, pipet_regrasp 은 뺌) 이다.

## 2. 처음 설치 (새 PC)

```bash
# 1) venv
uv venv --python 3.12 ~/env_isaaclab && source ~/env_isaaclab/bin/activate

# 2) Isaac Sim 6.0.1 (pypi.nvidia.com 이 느려 timeout 이 나면 다시 실행)
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=10
uv pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

# 3) Isaac Lab: 커밋 고정
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab_3.0.0
cd ~/IsaacLab_3.0.0 && git checkout 51b4fb54184f
export OMNI_KIT_ACCEPT_EULA=YES
./isaaclab.sh --install rl          # 'rsl_rl' 이 아니라 'rl'

# 4) 버전 고정
uv pip install rsl-rl-lib==5.0.1 wandb==0.27.2

# 5) 이 레포
git clone https://github.com/Gusehd/v6_pipet_regrasping_rl.git && cd v6_pipet_regrasping_rl
uv pip install -e source/pipet_regrasp

# 6) USD 만들기 (생성물이라 git 에 없다)
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/convert_assets.py --only robot_v6fr --headless
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/convert_assets.py --only pipette_scan --headless

# 7) 확인
python scripts/check_env.py                                             # 버전 (수 초)
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/check_scene.py --headless       # 장면
```

2) 의 정확한 인자는 설치 당시 기록이 남아 있지 않아 표준 명령으로 적었다. 결과 버전은 1 절과 `check_env.py` 로 확인한다.

## 3. 실행

```bash
source ~/env_isaaclab/bin/activate && export OMNI_KIT_ACCEPT_EULA=YES
~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --task Pipet-Grasp3Press-R2-Direct-v0 --headless ...
```

- 경로가 다른 PC: 스크립트 (`scripts/run_T3.sh`, `night_T2.sh`, `run_paddle_search.sh`) 는 환경변수 `ISAACLAB` 을 먼저 보고, 없으면 `~/IsaacLab_3.0.0` 을 쓴다. 레포 위치는 스크립트 위치에서 찾으므로 어디에 두어도 된다.
- wandb: entity `curieuxjy`, 프로젝트 `pipet_rl`, online. `WANDB_USERNAME=curieuxjy bash scripts/run_T3.sh`. 처음에는 `wandb login`.
- 피펫 모양을 바꿔 돌릴 때: `PIPET_MODEL=<변형>` (`configs/sim_lab.yaml pipette_variants`). 학습·평가·재생에 같은 값을 준다.

## 4. PC 마다 달라지는 것 (알려진 것)

- **env 수는 RAM 이 정한다.** 4096 env 에서 프로세스가 약 16 GB 를 쓴다. RAM 30 GB PC 에서 8192 env 는 메모리 부족으로 죽는다. GPU 메모리는 4096 env 에서 9.5 GB.
- **Kit 이 시작 직후 가끔 죽는다** (segfault, 종료 코드 139, 원인 모름). 실행 스크립트는 3 번까지 다시 시도한다.
- **같은 코드라도 결과가 실행마다 조금 다르다.** GPU PhysX 접촉 계산은 env 수와 실행에 따라 달라진다. 행동 0 인 baseline 에서 버튼 깊이가 env 수에 따라 0 ~ 8 mm 로 달랐다 (2026-11-21). 비교는 env 1000 개 이상의 평균으로 한다.
- **T1 (`direct_v6fr`) 재현 차이**: 원래 PC 에서 성공 99 % 였던 설정이 ai5090 에서 다시 학습하면 0 % 였다. Isaac 버전 차이는 아니다 (두 설치에서 baseline 6.0 % 로 같음). 원래 PC 에서 지금 코드로 baseline 을 다시 재 보는 확인이 남아 있다.

## 5. 같은지 확인하는 기준 값

`isaaclab.sh -p scripts/test_env.py --headless --num_envs 1024 --mode baseline --episodes 1` (행동 0, 팀원 원본 피펫):
성공 0 %, 토크 합 약 7.2 N·m·s, 관절 피크 토크 약 0.45 N·m, 버튼 최대 평균 약 4.7 mm (ai5090, 2026-11-20, 성공 기준 10 mm 1 초).
크게 다르면 버전이나 USD 변환 결과를 먼저 의심한다.
