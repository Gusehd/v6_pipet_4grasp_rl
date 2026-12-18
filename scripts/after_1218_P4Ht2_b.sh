#!/bin/bash
# P4Ht2 체인 (PID 3299596) 이 끝나면 P4Htn (피크 벌점 끔) -> P4Htr (누르기 구간 전류 벌점 끔) 순서로
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3299596 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) P4Ht2 체인 끝 -> P4Htn"
bash scripts/chain_1218_P4Htn.sh
echo "$(date +%H:%M) P4Htn 체인 끝 -> P4Htr"
bash scripts/chain_1218_P4Htr.sh > logs/p4/chain_1218_P4Htr.log 2>&1
