#!/bin/bash
# 12-15 밤 판정 5: 피펫 자세 격자 108 개 (dx,dy,dz ±4 mm, 축 돌림 -10..40°) 를 한 번에 (env 당 ~20). sim 규칙 누르기가 실기처럼 (딸깍 + 안 밀림) 되는 자세를 찾는다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 2160 --secs 6 --rule_push --pip_grid $L/pip_grid_1215.npy --real $Q --out $L/r2s_judge_grid.npz > $L/r2s_judge_grid.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 격자 판정"; python scripts/r2s_grid_summary.py $L/r2s_judge_grid.npz $L/pip_grid_1215.npy; grep -a Traceback -A5 $L/r2s_judge_grid.log | head -8
echo "$(date +%H:%M) 격자 끝"
