#!/bin/bash
# 엄지 시험과 같은 2 s 창의 기준 (아무것도 안 바꿈), 외란 켬/끔
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4/r2s_1214
REAL=/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz
while pgrep -f chain_1215am_thumb.sh >/dev/null; do sleep 20; done
for H in 0.7; do
  timeout 900 $IS -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 2 --h3 $H --real $REAL > $L/base2s_h${H}.log 2>&1 < /dev/null
  echo "$(date +%H:%M) 기준 2 s h3 $H: $(grep -a '놓침' $L/base2s_h${H}.log | tail -1) | $(grep -a 't=2.0s' $L/base2s_h${H}.log | cut -c1-120)"
done
echo "$(date +%H:%M) 기준 끝"
