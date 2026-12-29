#!/bin/bash
# 12-17 20:00 (사용자 승인 "다 추천대로"): P4H_s2 7550 별도 평가 성공이 7450 (86.9 %) 보다 낮으면 P4H_s2 를 멈추고 P4H_s6 를 띄운다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs/p4; F=$L/evalw_P4H_s2_7550.log
until grep -aq "^성공" $F 2>/dev/null; do sleep 30; done
s=$(grep -a "^성공" $F | head -1 | awk '{print $2}')
echo "$(date +%H:%M) P4H_s2 7550 성공 $s % (7450 86.9 %)"
if awk -v s="$s" 'BEGIN{exit !(s < 86.9)}'; then
  echo "$(date +%H:%M) 계속 내려감 -> P4H_s2 멈추고 P4H_s6 시작"
  kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill $1 2>/dev/null; }
  CH=$(cat $L/chain_P4Hs2.pid)
  TR=$(pgrep -f "python scripts/rsl_rl/train.py .*P4Hs-Direct" | head -1)
  [ -n "$TR" ] && kill -INT $TR; sleep 30
  kill_tree $CH; sleep 10
  [ -n "$TR" ] && kill -9 $TR 2>/dev/null
  setsid nohup bash scripts/chain_1217_P4Hs6.sh > $L/chain_1217_P4Hs6.log 2>&1 < /dev/null &
  echo "$(date +%H:%M) P4H_s6 체인 띄움"
else
  echo "$(date +%H:%M) 내려가지 않음 -> P4H_s2 유지 (P4H_s6 안 띄움)"
fi
