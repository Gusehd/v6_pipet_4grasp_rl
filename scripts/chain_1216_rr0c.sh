#!/bin/bash
# 12-16 22:00 (사용자): P4H_rr0h 에서 성공 판정의 3지 접촉 2 개 이상 조건만 뺌 (P4Hrr0T0HC). rr0h 는 100 회에서 4.1 % 정체로 멈춤
# (누르기 99.5 %, 밀림 기준 안, 3지 접촉 2.99 -> 2.02). 보상 (P4Hh: 발열 20 관절 엄지 0.3, 덜 누르기 -30)·시작 (rr0s05/7148, std 0.05) 같음.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Hrr0T0HC-Direct-v0 RUN=P4H_rr0c NE=6144 ITERS=800 T_DEADLINE=02:30 S_DEADLINE=06:30 \
CLI="--resume --load_run 2026-12-16_19-55-00_P4H_rr0s05 --checkpoint model_7148.pt --eval_interval 50" bash scripts/chain_1215_r2s_train.sh
