#!/bin/bash
# 12-14 저녁: start_push3 는 '막힌' 관절 (약지는 J01 벌림) 만 밀었다 -> 굽힘 관절 (J02~J04) 을 직접 미는 sweep. 실기 약지 J03 29 mA vs sim 3 mA
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4/r2s_1214
REAL=/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz
while pgrep -f chain_1214pm_geo.sh >/dev/null; do sleep 20; done
for D in 3 6 10; do
  for TAG in ring all3; do
    if [ $TAG = ring ]; then PU="F04_J02=$D,F04_J03=$D,F04_J04=$D"; else PU="F03_J02=$D,F03_J03=$D,F03_J04=$D,F04_J02=$D,F04_J03=$D,F04_J04=$D,F05_J02=$D,F05_J03=$D,F05_J04=$D"; fi
    for H in 0 0.7; do
      timeout 900 $IS -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 4 --h3 $H --real $REAL --push $PU > $L/flex_${TAG}${D}_h${H}.log 2>&1 < /dev/null
      echo "$(date +%H:%M) flex $TAG $D h3 $H: $(grep -a '놓침' $L/flex_${TAG}${D}_h${H}.log | tail -1) | $(grep -a 't=2.0s' $L/flex_${TAG}${D}_h${H}.log | grep -o '손가락 힘.*N') | 촉각 다름 $(grep -ac '접촉 다름' $L/flex_${TAG}${D}_h${H}.log)"
    done
  done
done
echo "$(date +%H:%M) flex sweep 끝"
