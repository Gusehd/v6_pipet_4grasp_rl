#!/bin/bash
# 12-21: chain_1220_teacher.sh 복사 + LOAD_RUN 이 비면 처음부터 (resume 없음). INIT_STD 는 환경 변수로 train.py 에 그대로 감
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
: ${T:?} ${RUN:?} ${ITERS:?}; NE=${NE:-6144}; TO_H=${TO_H:-6}
export RESUME_LR=1
CLI="${LOAD_RUN:+--resume --load_run $LOAD_RUN --checkpoint $CKPT} ${SEED:+--seed $SEED}"
L=logs/p4
echo "$(date +%H:%M) teacher $RUN 시작 ($ITERS 회, env $NE)"
until_s() { local e=$(date -d "$1" +%s); [ "$e" -lt "$(date +%s)" ] && e=$(date -d "tomorrow $1" +%s); echo $(( e - $(date +%s) )); }
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -9 $1 2>/dev/null; }
run_watch() {
  local log=$1 to=$2; shift 2
  timeout -s INT $to "$@" > $log 2>&1 < /dev/null &
  local pid=$! i
  for i in $(seq 60); do sleep 10; grep -aq "Learning iteration" $log && break; kill -0 $pid 2>/dev/null || break; done
  grep -aq "Learning iteration" $log || { echo "$(date +%H:%M) 시작 멈춤 -> 끄고 다시"; kill_tree $pid; }
  wait $pid
}
dir_of() { ls -d logs/rsl_rl/grasp3_press/*_$1 2>/dev/null | tail -1; }
RUN=$RUN T=${EVAL_T:-$T} STEP=${EW_STEP:-50} UNTIL=$(date -d "+${TO_H} hours" +%H:%M) bash scripts/eval_watch_1216.sh > $L/evalw_$RUN.log 2>&1 &
W=$!
LOG=$L/train_$RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $RUN)
  run_watch $LOG $(( TO_H * 3600 )) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
    --max_iterations $ITERS --run_name $RUN --logger tensorboard agent.save_interval=50 $CLI
  grep -aq "Learning iteration" $LOG && break
  sleep 20
done
grep -aq "Training time" $LOG && echo "$(date +%H:%M) $RUN 학습 끝" || echo "$(date +%H:%M) $RUN 마감"
sleep 600; kill $W 2>/dev/null
D=$(dir_of $RUN); CL=$(ls -v $D/model_*.pt | tail -1); itl=$(basename $CL .pt | sed 's/model_//')
[ -f $L/evalw_${RUN}_$itl.log ] || EVAL_TAG=${RUN}_w$itl timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task ${EVAL_T:-$T} \
  --agent rsl_rl_rma_cfg_entry_point --checkpoint $CL --num_envs 512 > $L/evalw_${RUN}_$itl.log 2>&1 < /dev/null
echo "$(date +%H:%M) teacher 별도 평가:"; for f in $(ls -v $L/evalw_${RUN}_*.log); do echo "  $(basename $f .log): $(grep -a '^성공' $f | cut -c1-12) | $(grep -a '열 H' $f | cut -c1-40) | $(grep -a '손가락별' $f | sed 's/.*4지 (검지~소지) 토크 합/4지/' | cut -c1-16)"; done
echo "$(date +%H:%M) 체인 끝 (student 는 사용자와 골라서)"
