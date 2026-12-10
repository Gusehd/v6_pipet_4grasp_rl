#!/bin/bash
# 2026-12-08 17:00 사용자 합의: chain_alt.sh 의 J20 순서를 π4 2차 재학습으로 바꾼 복사본. 돌고 있는 동안 고치지 않는다.
# 0) πT2 체인 (chain_run2.sh, chain_alt.sh 가 띄운 것) 이 끝날 때까지 기다림 -> 그 평가에서 export 된 πT 를 logs/p4/piT2.pt 로
# 1) P4R2 = πT2 고정 + π4 재학습 (P4R_ft 마지막 model 에서 이어, 800 회) -> 평가·영상
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4
while pgrep -f "chain_run""2.sh" >/dev/null; do sleep 60; done
D=$(ls -d logs/rsl_rl/grasp3_press/*_PT2 | tail -1)
cp $D/exported/policy.pt $L/piT2.pt || { echo "$(date +%H:%M) PT2 export 없음"; exit 1; }
echo "$(date +%H:%M) πT = $D ($(ls -v $D/model_*.pt | tail -1))"
P4=$(ls -d logs/rsl_rl/grasp3_press/*_P4R_ft | tail -1)
CK=$(basename $(ls -v $P4/model_*.pt | tail -1))
NE=2048 ITERS=800 TASK=Pipet-Grasp4Press-P4R-Direct-v0 RUN=P4R2 EXTRA="env.pt_pit=$PWD/$L/piT2.pt" CLI="--resume --load_run $(basename $P4) --checkpoint $CK" \
  bash scripts/chain_run2.sh > $L/chain_P4R2.log 2>&1
cat $L/chain_P4R2.log
echo "$(date +%H:%M) 체인 모두 끝 (alt2)"
