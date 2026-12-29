#!/bin/bash
# 12-28: 새끼 4 관절 전류 상한 300 -> 150 / 100 mA 로 낮춰도 sim 재파지 성공률이 유지되나 (학습 없이). RGSd (실기에 쓰는 것) / RGSh, 모터 마찰 0.05
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
R() { local r=$1 m=$2; local C=$(ls -v $(ls -d logs/rsl_rl/regrasp/*_$r | tail -1)/model_*.pt | tail -1) o=logs/rg/pk_${1}_$2
  timeout 600 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --agent rsl_rl_rma_adapt_cfg_entry_point --traj 64 --set "rg_hand_jf=(0.05,0.05)" rg_pinky_ma=$m --out $o.npz > $o.log 2>&1 < /dev/null
  echo "$(date +%H:%M) $r $m mA $(grep -a 'rgeval. 연결 성공' $o.log) $(grep -a '정책 끝 자세' $o.log | sed 's/.*열/열/') $(grep -ac '새끼 전류 상한' $o.log)"; }
R RGSd 150.0 & sleep 20; R RGSh 150.0 & sleep 20; R RGSd 100.0 & sleep 20; R RGSh 100.0 & wait
