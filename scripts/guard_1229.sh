#!/bin/bash
# 12-29: 체인 ($1 = PID) 이 띄운 train.py 가 8 분 안에 학습 1 회도 못 하면 (Isaac 시작 멈춤) 그 프로세스만 끈다 -> 체인이 다시 시도한다. 그 체인의 자손만 건드린다
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
desc() { local p; for p in $(pgrep -P $1); do echo $p; desc $p; done; }
while kill -0 $1 2>/dev/null; do
  for p in $(desc $1); do
    a=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); case "$a" in *"/python scripts/rsl_rl/train.py"*) ;; *) continue;; esac
    r=$(sed 's/.*--run_name \([^ ]*\).*/\1/' <<< "$a"); s=$(ps -o etimes= -p $p 2>/dev/null); [ "${s:-0}" -gt 480 ] || continue
    grep -aq "Learning iteration" logs/rg/train_$r.log logs/p4/train_$r.log 2>/dev/null || { echo "$(date +%H:%M) $r 시작 멈춤 (${s} 초) -> $p 끔"; kill -9 $p; }
  done; sleep 30
done
