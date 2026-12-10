#!/bin/bash
# chain_P4Gb.sh 복사본 (P4G_c 용, 12-09 22:40): teacher 는 TASK, 평가·student 는 E_TASK (외력 전부). P4G 밤 체인 (2026-12-09 새 sprint 첫 학습, docs/plan_sprint4_1209). 돌고 있는 동안 고치지 않는다.
#   nohup setsid bash scripts/chain_P4G.sh > logs/p4/chain_P4G.log 2>&1 &
# 1) teacher: Pipet-Grasp4Press-P4G-Direct-v0, P4F_f model_4749 에서 이어서 (관측·행동 같음), T_DEADLINE 까지
# 2) teacher 평가 (결정적, 1024 env) + 영상 성공·실패
# 3) student (RMA adapt: 관절·촉각 이력 -> latent, 실기에 올릴 것) S_ITERS 회, S_DEADLINE 까지
# 4) student 평가
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=${TASK:-Pipet-Grasp4Press-P4Gc-Direct-v0}; E_T=${E_TASK:-Pipet-Grasp4Press-P4G-Direct-v0}; RUN=${RUN:-P4G_a}; S_RUN=${RUN}_S
ITERS=${ITERS:-3000}; NE=${NE:-2048}; T_DEADLINE=${T_DEADLINE:-03:30}; S_ITERS=${S_ITERS:-300}; S_DEADLINE=${S_DEADLINE:-06:45}
CLI=${CLI:---resume --load_run 2026-12-09_08-26-03_P4F_f --checkpoint model_4749.pt}
L=logs/p4
until_s() { local e=$(date -d "$1" +%s); [ "$e" -lt "$(date +%s)" ] && e=$(date -d "tomorrow $1" +%s); echo $(( e - $(date +%s) )); }
# Isaac Sim 이 시작하다 멈추는 일 (12-09 오후 두 번, futex 대기): 10 분 안에 첫 반복이 안 나오면 끄고 다시 (최대 3 번)
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -9 $1 2>/dev/null; }
run_watch() {   # $1 로그, $2 제한 초, 나머지 = 명령
  local log=$1 to=$2; shift 2
  timeout -s INT $to "$@" > $log 2>&1 < /dev/null &
  local pid=$! i
  for i in $(seq 60); do sleep 10; grep -aq "Learning iteration" $log && break; kill -0 $pid 2>/dev/null || break; done
  grep -aq "Learning iteration" $log || { echo "$(date +%H:%M) 시작 멈춤 -> 끄고 다시"; kill_tree $pid; }
  wait $pid
}
dir_of() { ls -d logs/rsl_rl/grasp3_press/*_$1 2>/dev/null | tail -1; }

echo "$(date +%H:%M) 체인 시작: teacher $RUN ($ITERS 회, env $NE, 마감 $T_DEADLINE), student $S_RUN ($S_ITERS 회, 마감 $S_DEADLINE)"
LOG=$L/train_$RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $RUN)
  run_watch $LOG $(until_s $T_DEADLINE) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
    --max_iterations $ITERS --run_name $RUN --logger tensorboard agent.save_interval=50 $CLI
  grep -aq "Learning iteration" $LOG && break
  sleep 20
done
grep -aq "Training time" $LOG && echo "$(date +%H:%M) $RUN 학습 끝" || echo "$(date +%H:%M) $RUN 마감 (마지막 저장본으로)"
D=$(dir_of $RUN); C=$(ls -v $D/model_*.pt | tail -1)
for t in 1 2 3; do
  EVAL_TAG=$RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $E_T --agent rsl_rl_rma_cfg_entry_point \
    --checkpoint $C --num_envs 1024 > $L/eval_$RUN.log 2>&1 < /dev/null
  grep -aq "==== 평가" $L/eval_$RUN.log && break
  sleep 10
done
echo "== teacher $RUN ($C)"; grep -a "^== \|^성공\|^딸깍 진단" $L/eval_$RUN.log
NPZ=$(ls $D/p4_traj_*_$RUN.npz 2>/dev/null | tail -1)
mkdir -p $D/video
for K in succ fail; do
  [ -n "$NPZ" ] || break
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $RUN --out $D/video/${RUN}_$K.mp4 > $L/render_${RUN}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_${RUN}_$K.log
done

SL=$L/train_$S_RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $S_RUN)
  run_watch $SL $(until_s $S_DEADLINE) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $E_T --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs $NE \
    --max_iterations $S_ITERS --run_name $S_RUN --logger tensorboard --load_run $(basename $D) --checkpoint $(basename $C)
  grep -aq "Learning iteration" $SL && break
  sleep 20
done
grep -aq "Training time" $SL && echo "$(date +%H:%M) $S_RUN 학습 끝" || echo "$(date +%H:%M) $S_RUN 마감 (마지막 저장본으로)"
SD=$(dir_of $S_RUN); SC=$(ls -v $SD/model_*.pt 2>/dev/null | tail -1)
if [ -n "$SC" ]; then
  for t in 1 2 3; do
    EVAL_TAG=$S_RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $E_T --agent rsl_rl_rma_adapt_cfg_entry_point \
      --checkpoint $SC --num_envs 1024 > $L/eval_$S_RUN.log 2>&1 < /dev/null
    grep -aq "==== 평가" $L/eval_$S_RUN.log && break
    sleep 10
  done
  echo "== student $S_RUN ($SC)"; grep -a "^== \|^성공\|^딸깍 진단" $L/eval_$S_RUN.log
fi
echo "$(date +%H:%M) 체인 모두 끝"
