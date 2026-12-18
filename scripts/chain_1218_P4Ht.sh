#!/bin/bash
# 12-18 01:40 P4H_t (사용자 승인): 누를 때만 꽉 (rewards/hold3.py P4HtRewards, env_cfg Grasp4PressP4HtEnvCfg). 7350 에서 600 회, 50 회마다 별도 평가.
# 먼저 7350 (15·12) 영상 2 개 (GPU 혼자 쓸 때).
# 시작 = 새 run P4H_r model_7350 (P4Hs 판정 성공 93.9 %, H 0.223, 규칙 H 0.13). 600 회, 6144 env, 100 회마다 별도 평가 (512 env).
# student 는 teacher 결과를 사용자와 같이 보고 고른다 (성공·전류 둘 다 봐야 해서 자동으로 고르지 않음).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=Pipet-Grasp4Press-P4Ht-Direct-v0; RUN=P4H_t; NE=6144; ITERS=600; T_DEADLINE=${T_DEADLINE:-08:30}
export RESUME_LR=1
CLI="--resume --load_run 2026-12-17_12-11-19_P4H_r --checkpoint model_7350.pt"
L=logs/p4
G=logs/rsl_rl/grasp3_press/2026-12-17_12-11-19_P4H_r
for K in succ fail; do
  timeout 1200 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $G/p4_traj_1024_P4H_r7350_R15.npz --kind $K --title "P4H_r 7350 (15mm 12deg)" \
    --out $G/video/P4H_r7350_R15_$K.mp4 > $L/render_7350_R15_$K.log 2>&1 < /dev/null
done
echo "$(date +%H:%M) 7350 영상: $(ls $G/video/ 2>/dev/null | tr '\n' ' ')"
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
RUN=$RUN T=$T STEP=50 UNTIL=$T_DEADLINE bash scripts/eval_watch_1216.sh > $L/evalw_$RUN.log 2>&1 &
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
sleep 600; kill $W 2>/dev/null
D=$(dir_of $RUN); CL=$(ls -v $D/model_*.pt | tail -1); itl=$(basename $CL .pt | sed 's/model_//')
[ -f $L/evalw_${RUN}_$itl.log ] || EVAL_TAG=${RUN}_w$itl timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T \
  --agent rsl_rl_rma_cfg_entry_point --checkpoint $CL --num_envs 512 > $L/evalw_${RUN}_$itl.log 2>&1 < /dev/null
echo "$(date +%H:%M) teacher 별도 평가:"; for f in $(ls -v $L/evalw_${RUN}_*.log); do echo "  $(basename $f .log): $(grep -a '^성공' $f | cut -c1-12) | $(grep -a '열 H' $f | cut -c1-40) | $(grep -a '손가락별' $f | sed 's/.*4지 (검지~소지) 토크 합/4지/' | cut -c1-16)"; done
echo "$(date +%H:%M) 체인 끝 (student 는 사용자와 골라서)"
