#!/bin/bash
# 12-16 밤 (사용자 19:1x): 5지 residual, 외력 없음, 촉각 입력 0 (P4Hrr0T0). 시작 = P4H_rr0z0 model_7148 (residual 출력 0 = 규칙, std 0.2).
# 학습 중 50 회마다 결정적 평가 (같은 env 안, eval/success) -> 학습 로그 task/is_success 와 평가가 어긋나는 문제를 같은 프로세스 안에서 비교.
# 19:3x 사용자 "GPU 풀로": env 4096 -> 6144 (4096 에서 GPU 17.9/32.6 GB, 8192 는 넘칠 위험).
# 진단 (12-16): env 수 (4096 평가 4.7 %) 와 첫 에피소드만 세는 것 (2 번째 에피소드 3.7 %) 은 원인 아님.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Hrr0T0-Direct-v0 RUN=P4H_rr0t NE=6144 ITERS=800 T_DEADLINE=01:30 S_DEADLINE=05:30 \
CLI="--resume --load_run 2026-12-16_13-20-00_P4H_rr0z0 --checkpoint model_7148.pt --eval_interval 50" bash scripts/chain_1215_r2s_train.sh
