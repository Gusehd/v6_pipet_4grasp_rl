#!/bin/bash
# 12-28 밤 (qwen 뒤): 1) 피펫이 밀린 시작에서 규칙·정책 비교 (약 10 분) -> 2) 재파지 새끼 전류 상한 150 mA 학습 (약 4 시간 30 분)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
echo "$(date +%H:%M) 밀린 시작 비교"; bash scripts/up_eval_1228.sh > logs/p4/up_eval_1228.log 2>&1; cat logs/p4/up_eval_1228.log
bash scripts/chain_1228_RG_pinky.sh
echo "$(date +%H:%M) 밤 묶음 끝"
