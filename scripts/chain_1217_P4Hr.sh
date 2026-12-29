#!/bin/bash
# 12-17 낮 (사용자 승인): P4Hr teacher -> student, residual. docs/plan_relax_heat_1217.md 7 절 단계 1 (a).
# 판정 밀림 9 mm·8°, 깊이 10 mm, 보상 P4Hr (실패·덜 누름 -50, 발열 λ 3, 밀림 벌점 5 mm·5° 기준 가중 0.5). P4H_rr0c model_7350 에서 이어서.
# 바뀐 점 (어젯밤 체인 대비): 별도 평가 감시 (100 회마다 512 env) 로 '가장 좋은' teacher 를 골라 student 를 만든다 (어젯밤은 마지막 = 무너진 7750).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=Pipet-Grasp4Press-P4Hr-Direct-v0; RUN=P4H_r; S_RUN=P4H_r_S; NE=6144; ITERS=600; T_DEADLINE=${T_DEADLINE:-17:30}
CLI="--resume --load_run 2026-12-16_22-03-13_P4H_rr0c --checkpoint model_7350.pt"
L=logs/p4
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
echo "$(date +%H:%M) teacher $RUN 시작 ($ITERS 회, env $NE, 마감 $T_DEADLINE)"
RUN=$RUN T=$T STEP=100 UNTIL=$T_DEADLINE bash scripts/eval_watch_1216.sh > $L/evalw_$RUN.log 2>&1 &
W=$!
LOG=$L/train_$RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $RUN)
  run_watch $LOG $(until_s $T_DEADLINE) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
    --max_iterations $ITERS --run_name $RUN --logger tensorboard agent.save_interval=50 $CLI
  grep -aq "Learning iteration" $LOG && break
  sleep 20
done
grep -aq "Training time" $LOG && echo "$(date +%H:%M) $RUN 학습 끝" || echo "$(date +%H:%M) $RUN 마감"
kill $W 2>/dev/null; wait $W 2>/dev/null
D=$(dir_of $RUN)
# 감시가 못 본 마지막 체크포인트도 평가
CL=$(ls -v $D/model_*.pt | tail -1); itl=$(basename $CL .pt | sed 's/model_//')
[ -f $L/evalw_${RUN}_$itl.log ] || EVAL_TAG=${RUN}_w$itl timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T \
  --agent rsl_rl_rma_cfg_entry_point --checkpoint $CL --num_envs 512 > $L/evalw_${RUN}_$itl.log 2>&1 < /dev/null
best=$(for f in $L/evalw_${RUN}_*.log; do s=$(grep -a '^성공' $f | head -1 | awk '{print $2}'); [ -n "$s" ] && echo "$s $(basename $f .log | sed "s/evalw_${RUN}_//")"; done | sort -g | tail -1)
echo "$(date +%H:%M) teacher 별도 평가 (512):"; for f in $(ls -v $L/evalw_${RUN}_*.log); do echo "  $(basename $f .log): $(grep -a '^성공' $f | cut -c1-12)"; done
C=$D/model_$(echo $best | awk '{print $2}').pt
echo "$(date +%H:%M) 최고 teacher: $C ($best)"
T=$T RUN=$RUN S_RUN=$S_RUN NE=$NE D=$D C=$C S_DEADLINE=${S_DEADLINE:-23:30} bash scripts/student_stage_1217.sh
