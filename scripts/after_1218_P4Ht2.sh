#!/bin/bash
# P4Ht2 체인 (PID 3299596) 이 끝나면 P4Htn 체인을 띄운다
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3299596 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) P4Ht2 체인 끝 -> P4Htn"
bash scripts/chain_1218_P4Htn.sh
