#!/bin/bash
# 12-14 저녁: push3 sweep 결과 약지 0 N 그대로 -> 피펫 손 안 위치 (손바닥 좌표 ±2 mm) sweep. 손 가만히 4 s, 외란 끔/켬
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4/r2s_1214
REAL=/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz
for S in 2,0,0 -2,0,0 0,2,0 0,-2,0 0,0,2 0,0,-2; do for H in 0 0.7; do
  timeout 900 $IS -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 4 --h3 $H --real $REAL --pip_shift=$S \
    > $L/shift${S}_h${H}.log 2>&1 < /dev/null
  echo "$(date +%H:%M) shift $S h3 $H: $(grep -a '놓침' $L/shift${S}_h${H}.log | tail -1) | $(grep -a 't=2.0s' $L/shift${S}_h${H}.log | grep -o '손가락 힘.*N')"
done; done
echo "$(date +%H:%M) geo sweep 끝"
