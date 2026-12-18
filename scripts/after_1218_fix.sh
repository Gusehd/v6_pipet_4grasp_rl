#!/bin/bash
# 12-18 07:00 엄지 기준 리셋 버그 수정 뒤: P4Ht2f (사용자 설계) -> P4Ht0f (전류 벌점 없음 대조군)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
bash scripts/chain_1218_P4Ht2f.sh > logs/p4/chain_1218_P4Ht2f.log 2>&1
echo "$(date +%H:%M) P4Ht2f 체인 끝 -> P4Ht0f"
bash scripts/chain_1218_P4Ht0f.sh > logs/p4/chain_1218_P4Ht0f.log 2>&1
