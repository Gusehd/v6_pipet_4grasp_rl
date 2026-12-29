#!/bin/bash
# 12-28: 손 모터 안쪽 마찰을 더 촘촘히 (0.03, 0.04, 0.10) — RGSd (전) / RGSh (후) 같은 방법으로 비교
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
R() { local r=$1 f=$2; local C=$(ls -v $(ls -d logs/rsl_rl/regrasp/*_$r | tail -1)/model_*.pt | tail -1)
  timeout 600 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --agent rsl_rl_rma_adapt_cfg_entry_point --traj 64 --set "rg_hand_jf=($f,$f)" --out logs/rg/rb_${r}_jf$f.npz > logs/rg/rb_${r}_jf$f.log 2>&1 < /dev/null
  echo "$(date +%H:%M) $r jf$f $(grep -a 'rgeval. 연결 성공' logs/rg/rb_${r}_jf$f.log) $(grep -a '정책 끝 자세' logs/rg/rb_${r}_jf$f.log)"; }
R RGSd 0.10 & sleep 20; R RGSh 0.10 & sleep 20; R RGSh 0.03 & wait
R RGSd 0.03 & sleep 20; R RGSh 0.04 & sleep 20; R RGSd 0.04 & wait
