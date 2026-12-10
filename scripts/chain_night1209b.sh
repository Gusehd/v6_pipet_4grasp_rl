#!/bin/bash
# 2026-12-09 01:50 사용자 설계 P4F (4지 버튼 외력 버티기 + 4지 전류 합 벌점). 돌고 있는 동안 고치지 않는다. 평가·영상은 chain_run3.sh.
# A) P4F_a: w_cur4 0.5, P4_S1 model_450 에서 이어 1200 회 (마감 06:10)
# B) P4F_b: w_cur4 1.0 (전류 더 세게), 같은 시작, 마감 09:20
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4; export NE=2048
S1=$(basename $(ls -d logs/rsl_rl/grasp3_press/*_P4_S1 | tail -1))
DEADLINE=06:10 ITERS=1200 TASK=Pipet-Grasp4Press-P4F-Direct-v0 RUN=P4F_a EXTRA="env.rewards.w_cur4=0.5" CLI="--resume --load_run $S1 --checkpoint model_450.pt" \
  bash scripts/chain_run3.sh > $L/chain_P4F_a.log 2>&1
cat $L/chain_P4F_a.log
DEADLINE=09:20 ITERS=1200 TASK=Pipet-Grasp4Press-P4F-Direct-v0 RUN=P4F_b EXTRA="env.rewards.w_cur4=1.0" CLI="--resume --load_run $S1 --checkpoint model_450.pt" \
  bash scripts/chain_run3.sh > $L/chain_P4F_b.log 2>&1
cat $L/chain_P4F_b.log
echo "$(date +%H:%M) 체인 모두 끝 (night1209b)"
