#!/bin/bash
# 2026-12-09 01:10 밤 학습 (사용자: 10 시 전까지 계속). 돌고 있는 동안 고치지 않는다. 평가는 chain_run3.sh (짝 경로 포함).
# 1) J20: 20 관절 한 정책 (엄지·4지 같이), 처음부터, 누르는 동안 밀림 벌점 0.25 -> 0.5, 1500 회 (마감 06:50)
# 2) PT4: πT_300 에서 이어 (lr 3e-4, 앞 과제 H2tq5b 에서 이어 학습 무너짐 줄였던 값), 4지 = P4R3 고정, 밀림 벌점 0.25 -> 0.5, 600 회 (마감 09:15)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4; export NE=2048
DEADLINE=06:50 ITERS=1500 TASK=Pipet-Grasp4Press-J20-Direct-v0 RUN=J20s EXTRA="env.rewards.w_click_slip=0.5" bash scripts/chain_run3.sh > $L/chain_J20s.log 2>&1
cat $L/chain_J20s.log
PT=$(basename $(ls -d logs/rsl_rl/grasp3_press/*_PT_S1 | tail -1))
DEADLINE=09:15 ITERS=600 TASK=Pipet-Grasp4Press-PT-Direct-v0 RUN=PT4 EXTRA="env.pt_pi4=$PWD/$L/pi4_P4R3.pt env.rewards.w_click_slip=0.5 agent.algorithm.learning_rate=3e-4" \
  CLI="--resume --load_run $PT --checkpoint model_300.pt" bash scripts/chain_run3.sh > $L/chain_PT4.log 2>&1
cat $L/chain_PT4.log
echo "$(date +%H:%M) 체인 모두 끝 (night1209)"
