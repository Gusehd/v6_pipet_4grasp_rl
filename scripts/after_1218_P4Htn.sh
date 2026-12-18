#!/bin/bash
# P4Htn 체인 (PID 3365064) 이 끝나면 P4Ht0 (전류 벌점 없음 대조군) -> P4Htr (누르기 구간 전류² 벌점 끔)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3365064 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) P4Htn 체인 끝 -> P4Ht0"
bash scripts/chain_1218_P4Ht0.sh > logs/p4/chain_1218_P4Ht0.log 2>&1
echo "$(date +%H:%M) P4Ht0 체인 끝 -> P4Htr"
bash scripts/chain_1218_P4Htr.sh > logs/p4/chain_1218_P4Htr.log 2>&1
