#!/bin/bash
# 2026-12-08 22:00 사용자 합의 밤 학습. 돌고 있는 동안 고치지 않는다.
# 1) πT3 = 엄지를 처음부터 (이어 학습 무너짐 피하기), 4지 = P4R3 고정 (logs/p4/pi4_P4R3.pt), 900 회 -> 평가 (짝 경로 포함)·영상
# 2) πT3 성공률이 기준 72.1 % (P4R3 + πT_300) 보다 높으면: πT3 고정, 4지를 P4R3 에서 이어 600 회 (P4R4) -> 평가·영상. 아니면 끝.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4; export DEADLINE=09:30 NE=2048
ITERS=900 TASK=Pipet-Grasp4Press-PT-Direct-v0 RUN=PT3 EXTRA="env.pt_pi4=$PWD/$L/pi4_P4R3.pt" bash scripts/chain_run3.sh > $L/chain_PT3.log 2>&1
cat $L/chain_PT3.log
S=$(grep -aoE "^== 지표: 성공률 [0-9.]+" $L/eval_PT3.log | grep -oE "[0-9.]+$")
echo "$(date +%H:%M) πT3 성공률 ${S:-없음} % (기준 72.1 %)"
if [ -n "$S" ] && awk "BEGIN{exit !($S > 72.1)}"; then
  D=$(ls -d logs/rsl_rl/grasp3_press/*_PT3 | tail -1)
  cp $D/exported/policy.pt $L/piT3.pt || { echo "πT3 export 없음"; exit 1; }
  P4=$(ls -d logs/rsl_rl/grasp3_press/*_P4R3 | tail -1); CK=$(basename $(ls -v $P4/model_*.pt | tail -1))
  ITERS=600 TASK=Pipet-Grasp4Press-P4R-Direct-v0 RUN=P4R4 EXTRA="env.pt_pit=$PWD/$L/piT3.pt" CLI="--resume --load_run $(basename $P4) --checkpoint $CK" \
    bash scripts/chain_run3.sh > $L/chain_P4R4.log 2>&1
  cat $L/chain_P4R4.log
else
  echo "πT3 가 기준보다 낮아 P4R4 는 건너뜀"
fi
echo "$(date +%H:%M) 체인 모두 끝 (night1208)"
