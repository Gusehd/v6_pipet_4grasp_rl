#!/bin/bash
# 12-15 밤 판정 3: 실기 딸깍 엄지 자세 (J03 57.5°) 를 sim 에 넣으면 엄지 끝이 이젝터에서 9.4 mm, 손바닥 -y 쪽으로 비껴 있음.
# -> 피펫을 손바닥 +y 로 4/8/12 mm 옮겨 sim 규칙 누르기 (실기 정답: 딸깍 4/4, 피펫 거의 안 움직임).
# 예측 (엄지-이젝터 어긋남 가설): 8–12 mm 근처에서 버튼 10 mm 이상 ↑, 누르는 동안 밀림 ↓.
while kill -0 1741053 2>/dev/null; do sleep 15; done
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
python scripts/r2s_judge_summary.py $L/r2s_judge_S0.npz $L/r2s_judge_S2.npz 2>/dev/null
for DY in 4 8 12; do
  $IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 1024 --secs 6 --rule_push --pip_shift 0,$DY,0 --real $Q --out $L/r2s_judge_S0y$DY.npz > $L/r2s_judge_S0y$DY.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 판정 S0 + 피펫 +y $DY mm"; python scripts/r2s_judge_summary.py $L/r2s_judge_S0y$DY.npz; grep -a Traceback -A3 $L/r2s_judge_S0y$DY.log | head -5
done
echo "$(date +%H:%M) 판정 3 끝"
