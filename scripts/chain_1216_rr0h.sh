#!/bin/bash
# 12-16 20:2x (사용자): P4H_rr0s (std 0.05, 50 회 결정적 평가 확인 뒤) 에서 보상만 바꿈 = 발열 벌점 3지 -> 20 관절 (엄지 가중 0.3), 피크·변화율 벌점 없음.
# + 20:45 덜 누르기 구멍 막기 (끝까지 돌았는데 10 mm 못 누르면 -30): rr0s (std 0.05) 도 50 회 만에 3.1 %, 10 mm 도달이 95.7 -> 13 % 로 빠지는 것을 확인 (std 가설 기각).
# 즉 rr0s 대비 바꾼 것 둘 (발열 20 관절 + 덜 누르기 벌점). 시작 = P4H_rr0s05/model_7148 (residual 0 = 규칙, std 0.05). 예측: 검지·3지 전류 확실히 줄고 엄지 조금, 성공률은 rr0s 대비 크게 안 떨어짐.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Hrr0T0H-Direct-v0 RUN=P4H_rr0h NE=6144 ITERS=800 T_DEADLINE=01:30 S_DEADLINE=05:30 \
CLI="--resume --load_run 2026-12-16_19-55-00_P4H_rr0s05 --checkpoint model_7148.pt --eval_interval 50" bash scripts/chain_1215_r2s_train.sh
