#!/bin/bash
# 12-28: 실기에서 본 시작 차이를 관측에만 더했을 때 정책이 힘을 더 쓰는 명령을 내는가
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1; C=$(ls -v logs/rsl_rl/regrasp/*_RGSd/model_*.pt | tail -1)
r() { timeout 400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --agent rsl_rl_rma_adapt_cfg_entry_point --traj 64 --obs_shift logs/rg/shift_$1.npz --out logs/rg/gap_sh_$1.npz > logs/rg/gap_sh_$1.log 2>&1 < /dev/null
  echo "$(date +%H:%M) 관측 이동 $1 | $(grep -a 'rgeval. 연결 성공' logs/rg/gap_sh_$1.log | cut -c10-60) | $(grep -a '정책 끝 자세' logs/rg/gap_sh_$1.log | sed 's/.*열 H/열 H/')"; }
r all; r two
