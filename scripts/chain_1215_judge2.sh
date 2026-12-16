#!/bin/bash
# 12-15 밤 판정 2: S1 (회전 포함 맞춤) 은 sim 에서 쥐어지지 않음 (정착 중 40 mm 미끄러짐). 대신 피펫을 엄지 쪽 (손바닥 +x, 틈 9.9 mm 방향) 으로만 평행이동.
# 예측 (엄지 틈 가설): 이동이 커질수록 규칙 누르기 딸깍 ↑, 너무 크면 소지 접촉을 잃어 놓침 ↑.
while kill -0 1741053 2>/dev/null; do sleep 15; done
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
for DX in 3 6 9; do
  $IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 1024 --secs 6 --rule_push --pip_shift $DX,0,0 --real $Q --out $L/r2s_judge_S0x$DX.npz > $L/r2s_judge_S0x$DX.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 판정 S0 + 엄지 쪽 $DX mm"; grep -a "놓침\|규칙 누르기\|엄지 J03\|  t=6" $L/r2s_judge_S0x$DX.log
done
echo "$(date +%H:%M) 판정 2 끝"
