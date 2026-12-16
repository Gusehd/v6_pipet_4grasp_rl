#!/bin/bash
# 12-15 밤 판정 4: 피펫 자기 축 둘레 돌림. 기하 계산 = 실기 딸깍 엄지 자세 (J03 57.5°) 의 끝이 이젝터에 닿으려면 +30~40°.
# sim 정책은 엄지를 옆으로 76° 돌려 이젝터를 누름 (실기 규칙 9°) -> sim 이젝터가 실기와 다른 쪽에 있다는 증거.
# 예측: +30/40° 에서 규칙 누르기 버튼 10 mm ↑ (실기 4/4), 누르는 동안 밀림 ↓ (실기 ~0).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
for RO in 30 40 20 -20; do
  $IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 1024 --secs 6 --rule_push --pip_roll $RO --real $Q --out $L/r2s_judge_roll$RO.npz > $L/r2s_judge_roll$RO.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 판정 피펫 축 돌림 $RO°"; python scripts/r2s_judge_summary.py $L/r2s_judge_roll$RO.npz; grep -a Traceback -A3 $L/r2s_judge_roll$RO.log | head -5
done
echo "$(date +%H:%M) 판정 4 끝"
