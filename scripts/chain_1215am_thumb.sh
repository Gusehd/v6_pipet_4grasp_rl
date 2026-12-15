#!/bin/bash
# 12-15 새벽: 엄지 맞잡기 가설 판정 시험 (측정, 설계 변경 아님). 엄지 J04 목표를 대기 2 s 동안 램프로 더 굽힘 (자유 관절: step 당 +a x 0.05 rad)
# 예측: 엄지 힘 > 0, J04 전류 실기 (270 mA) 쪽으로, 외란 놓침 크게 감소, 피펫 회전 작음
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4/r2s_1214
REAL=/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz
while pgrep -f chain_P4He.sh >/dev/null; do sleep 20; done
for D in 1 2 4; do for H in 0 0.7; do
  timeout 900 $IS -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 2 --h3 $H --real $REAL --push F01_J04=$D > $L/thumb${D}_h${H}.log 2>&1 < /dev/null
  echo "$(date +%H:%M) thumb J04 +$D h3 $H: $(grep -a '놓침' $L/thumb${D}_h${H}.log | tail -1) | $(grep -a 't=2.0s' $L/thumb${D}_h${H}.log | cut -c1-200) | J04 $(grep -a '^  F01_J04' $L/thumb${D}_h${H}.log)"
done; done
echo "$(date +%H:%M) thumb 시험 끝"
