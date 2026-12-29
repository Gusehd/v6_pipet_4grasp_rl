#!/bin/bash
# CPU 가 풀릴 때까지 (1 분 load < 16) 기다렸다가 명령 실행.
# 12-16 밤: 다른 세션 (태그 프로젝트 cam_search.py 3 개) 이 24 코어를 다 써서 (load 59) Isaac 시작이 두 번 멈춤.
while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 16 ]; do
  echo "$(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg), 기다림"
  sleep 120
done
echo "$(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg) -> 시작: $*"
exec "$@"
