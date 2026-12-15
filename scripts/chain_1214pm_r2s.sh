#!/bin/bash
# 12-14 오후 (사용자 "고고"): 실기 q 와 sim 시작 q 가 2° 안에서 같음 (엄지 J04 만 6°) -> 자세가 아니라 '얼마나 세게 닿나' 가 갭.
# 전류 (실기·sim 둘 다 재는 양) 를 맞추는 start_push3_deg sweep. 손 가만히 4 s, 외란 끔 / 켬.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4/r2s_1214; mkdir -p $L
REAL=/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz
while pgrep -f "eval_policy.py.*P4H_d2_S1k" >/dev/null; do sleep 20; done
echo "$(date +%H:%M) sweep 시작"
for P in 0 5 10 15 20; do for H in 0 0.7; do
  timeout 900 $IS -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 4 --h3 $H --real $REAL --set start_push3_deg=$P \
    > $L/push${P}_h${H}.log 2>&1 < /dev/null
  echo "$(date +%H:%M) push $P h3 $H: $(grep -a '놓침' $L/push${P}_h${H}.log | tail -1)"
done; done
echo "$(date +%H:%M) sweep 끝"
