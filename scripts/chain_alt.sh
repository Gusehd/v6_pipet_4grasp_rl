#!/bin/bash
# 번갈아 학습 이어 돌리기 (2026-12-08 낮). 돌고 있는 동안 이 파일은 고치지 않는다.
# 0) P4R_ft 체인 (chain_run2.sh) 이 끝날 때까지 기다림 -> 그 평가에서 export 된 π4 를 logs/p4/pi4_P4R.pt 로
# 1) πT2 = 새 π4 위에서 πT 재학습 (PT_S1 model_300 에서 이어, 600 회) -> 평가·영상
# 2) J20 (20 관절 한 정책, 대조) 처음부터 800 회 -> 평가·영상. 한 번에 하나씩 (같이 돌리면 처리량이 준다)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4
while pgrep -f "chain_run""2.sh" >/dev/null; do sleep 60; done
D=$(ls -d logs/rsl_rl/grasp3_press/*_P4R_ft | tail -1)
cp $D/exported/policy.pt $L/pi4_P4R.pt || { echo "$(date +%H:%M) P4R export 없음"; exit 1; }
echo "$(date +%H:%M) π4 = $D ($(ls -v $D/model_*.pt | tail -1))"
PT=$(basename $(ls -d logs/rsl_rl/grasp3_press/*_PT_S1 | tail -1))
NE=2048 ITERS=600 TASK=Pipet-Grasp4Press-PT-Direct-v0 RUN=PT2 EXTRA="env.pt_pi4=$PWD/$L/pi4_P4R.pt" CLI="--resume --load_run $PT --checkpoint model_300.pt" \
  bash scripts/chain_run2.sh > $L/chain_PT2.log 2>&1
cat $L/chain_PT2.log
NE=2048 ITERS=800 TASK=Pipet-Grasp4Press-J20-Direct-v0 RUN=J20 bash scripts/chain_run2.sh > $L/chain_J20.log 2>&1
cat $L/chain_J20.log
echo "$(date +%H:%M) 체인 모두 끝 (alt)"
