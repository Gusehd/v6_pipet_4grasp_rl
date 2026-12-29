#!/bin/bash
# 12-28: qwen 이 한 번 켜진 것을 본 뒤, 꺼지고 GPU 가 10 분 동안 비어 있으면 $1 (체인 스크립트) 을 돌린다. qwen 은 건드리지 않는다.
# 서버가 꺼져야 시작한다 (qwen-remote stop). 켜진 것을 한 번도 못 보면 계속 기다린다. 지금 바로 돌리기 = touch logs/go_now
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
on() { systemctl --user is-active -q qwen || pgrep -x llama-server > /dev/null; }
free_ok() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "${NEED:-28000}" ]; }
rm -f logs/go_now; echo "$(date '+%m-%d %H:%M') qwen 켜지기를 기다림"
until on || [ -e logs/go_now ]; do sleep 20; done
if [ ! -e logs/go_now ]; then echo "$(date '+%m-%d %H:%M') qwen 켜짐 -> 꺼지기를 기다림"; n=0
  while [ $n -lt ${QUIET:-20} ] && [ ! -e logs/go_now ]; do sleep 30; if on || ! free_ok; then n=0; else n=$((n + 1)); fi; done; fi
echo "$(date '+%m-%d %H:%M') GPU 비었음 -> $1 시작"; exec bash "$1"
