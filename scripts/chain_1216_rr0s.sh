#!/bin/bash
# 12-16 19:55: P4H_rr0t (std 0.2) 가 50 회 만에 결정적 평가 28.5 -> 4.9 % 로 떨어져 멈춤 (logs/p4/train_P4H_rr0t_std02.log).
# 바꾼 것 하나 = 시작 행동 std 0.2 -> 0.05 (P4H_rr0s05/model_7148). 나머지 (P4Hrr0T0: 5지 residual, 외력 0, 촉각 0, env 6144, 50 회마다 결정적 평가) 그대로.
# 예측: 결정적 평가가 출발점 (~28 %) 근처를 유지하다 오른다. 또 떨어지면 잡음이 아니라 보상·critic 쪽.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Hrr0T0-Direct-v0 RUN=P4H_rr0s NE=6144 ITERS=800 T_DEADLINE=01:30 S_DEADLINE=05:30 \
CLI="--resume --load_run 2026-12-16_19-55-00_P4H_rr0s05 --checkpoint model_7148.pt --eval_interval 50" bash scripts/chain_1215_r2s_train.sh
