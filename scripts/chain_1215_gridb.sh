#!/bin/bash
# 12-15 밤 판정 6: 격자 b (위로 4-12 mm, y ±8 mm, 축 0-30°). 격자 a 에서 dz +4 가 위쪽에 몰림
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 2160 --secs 6 --rule_push --pip_grid $L/pip_grid_1215b.npy --real $Q --out $L/r2s_judge_gridb.npz > $L/r2s_judge_gridb.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 격자 판정"; python scripts/r2s_grid_summary.py $L/r2s_judge_gridb.npz $L/pip_grid_1215b.npy; grep -a Traceback -A5 $L/r2s_judge_gridb.log | head -8
echo "$(date +%H:%M) 격자 끝"
