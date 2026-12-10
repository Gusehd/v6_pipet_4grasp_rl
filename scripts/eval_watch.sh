#!/bin/bash
# 학습 중간 평가 (2026-12-09 사용자: 100 회마다 평가해서 중간에 계획을 고칠 수 있게). 돌고 있는 동안 고치지 않는다.
#   RUN=P4G_a EVERY=100 nohup setsid bash scripts/eval_watch.sh > logs/p4/evalwatch_P4G_a.log 2>&1 &
# 시작 저장본 번호 START 부터 EVERY 회마다 저장본이 생기면 결정적 정책 1024 에피소드로 평가하고 한 줄 요약을 남긴다. 체인이 끝나면 멈춘다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
RUN=${RUN:?}; T=${TASK:-Pipet-Grasp4Press-P4G-Direct-v0}; EVERY=${EVERY:-100}; START=${START:-4749}; NE=${NE:-1024}
L=logs/p4/evalwatch_$RUN; mkdir -p $L
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -9 $1 2>/dev/null; }
k=$(( START + EVERY ))
while true; do
  D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN 2>/dev/null | tail -1)
  # save_interval 50 이라 저장본 번호는 4749 + 50 의 배수. k 와 같거나 넘는 첫 저장본을 쓴다
  C=""; for f in $(ls -v $D/model_*.pt 2>/dev/null); do n=${f##*model_}; n=${n%.pt}; [ "$n" -ge "$k" ] && { C=$f; break; }; done
  if [ -z "$C" ]; then
    grep -aq "^== teacher $RUN" logs/p4/chain_$RUN.log 2>/dev/null && { echo "$(date +%H:%M) teacher 끝 -> 멈춤"; exit 0; }
    sleep 60; continue
  fi
  n=${C##*model_}; n=${n%.pt}
  sleep 20                                                             # 저장 끝나기를 기다림
  E=$L/eval_$n.log
  for t in 1 2 3; do                                                   # Isaac Sim 시작 멈춤 (AppLauncher 전 futex 대기, 12-09 오후 여러 번): 3 분 안에 초기화가 안 끝나면 끄고 다시
    timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $C --num_envs $NE > $E 2>&1 < /dev/null &
    pid=$!
    for i in $(seq 18); do sleep 10; grep -aq "AppLauncher initialization complete" $E && break; kill -0 $pid 2>/dev/null || break; done
    if grep -aq "AppLauncher initialization complete" $E; then wait $pid; break; fi
    echo "$(date +%H:%M) model_$n 평가 시작 멈춤 -> 다시 ($t)"; kill_tree $pid; wait $pid 2>/dev/null
  done
  S=$(grep -a "^== 지표" $E | head -1 | sed 's/^== 지표: //' | cut -c1-90)
  F=$(grep -a "^성공 " $E | head -1 | cut -c1-80)
  P=$(grep -a "^== 6DoF" $E | head -1 | sed 's/^== 6DoF: //' | cut -c1-150)
  echo "[eval] $(date +%H:%M) model_$n | $S | $F | $P"
  k=$(( n + EVERY ))
done
