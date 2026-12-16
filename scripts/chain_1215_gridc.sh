#!/bin/bash
# 12-15 밤 판정 7: 격자 c (위로 12-20 mm, +x·+y 0-8 mm, 축 0-30°). 격자 b 에서 dz +12 가 딸깍 최대 95 %
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 2160 --secs 6 --rule_push --pip_grid $L/pip_grid_1215c.npy --real $Q --out $L/r2s_judge_gridc.npz > $L/r2s_judge_gridc.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 격자 판정"; python scripts/r2s_grid_summary.py $L/r2s_judge_gridc.npz $L/pip_grid_1215c.npy; grep -a Traceback -A5 $L/r2s_judge_gridc.log | head -8
echo "$(date +%H:%M) 격자 끝"
