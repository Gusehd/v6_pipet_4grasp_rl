#!/bin/bash
# 2nd sprint 밤 체인 (2026-12-07, docs/plan_sprint2_1207.md 5 절). 돌고 있는 동안 이 파일은 고치지 않는다 (고칠 때는 복사본).
#   nohup setsid bash scripts/chain_sprint2.sh > logs/regrasp/chain_sprint2.log 2>&1 &
# 1) B′ teacher (skill 1, 보수적 촉각 + 떼기) ∥ skill 2 teacher (3지 버티기) — 각 3072 env, ITERS 회, 끝나면 각자 평가
# 2) B′ 가 끝나면 student S1 (보수적 촉각) ∥ S0 (촉각 없음, 대조군) — RMA 2 단계, 끝나면 평가
# 3) 영상 (B′, S1: 성공·보통·실패)
# 앞 단계가 학습을 끝내지 못하면 STOPPED.txt 를 남기고 멈춘다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
ITERS=${ITERS:-500}; S_ITERS=${S_ITERS:-300}; NE=${NE:-3072}
TB=Pipet-Regrasp-G2All-Direct-v0; TH=Pipet-Hold3-S1-Direct-v0
RB=${RB:-G2All_teacher}; RH=${RH:-Hold3_teacher}; RS1=${RS1:-G2All_S1}; RS0=${RS0:-G2All_S0}
stop() { echo "$(date +%H:%M) 멈춤: $1" | tee -a logs/regrasp/STOPPED.txt; exit 1; }
dir_of() { ls -d logs/rsl_rl/regrasp/*_$1 2>/dev/null | tail -1; }

echo "$(date +%H:%M) 체인 시작: $RB ∥ $RH ($ITERS 회), 다음 $RS1 ∥ $RS0 ($S_ITERS 회)"
TASK=$TB RUN=$RB ITERS=$ITERS NUM_ENVS=$NE bash scripts/regrasp_train.sh > logs/regrasp/run_$RB.log 2>&1 &
PB=$!
sleep 60
TASK=$TH RUN=$RH ITERS=$ITERS NUM_ENVS=$NE bash scripts/regrasp_train.sh > logs/regrasp/run_$RH.log 2>&1 &
PH=$!
wait $PB
grep -q "학습 끝" logs/regrasp/run_$RB.log || stop "$RB 학습이 끝까지 못 감 (logs/regrasp/run_$RB.log)"
DB=$(dir_of $RB); CB=$(ls -v $DB/model_*.pt | tail -1)
echo "$(date +%H:%M) $RB 끝: $CB"

student() {   # $1 run 이름, $2 hydra 덧붙임
  local L=logs/regrasp/train_$1.log
  for t in 1 2 3; do
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $TB --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs $NE \
      --max_iterations $S_ITERS --run_name $1 --logger tensorboard --load_run $(basename $DB) --checkpoint $(basename $CB) $2 > $L 2>&1 < /dev/null
    grep -aq "Learning iteration" $L && break
    sleep 20
  done
  grep -aq "Training time" $L || { echo "$(date +%H:%M) $1 학습이 끝까지 못 감"; return 1; }
  local D=$(dir_of $1); local C=$(ls -v $D/model_*.pt | tail -1)
  local SET=""; [ -n "$3" ] && SET="--set $3"
  for t in 1 2 3; do
    timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_eval.py --headless --task $TB --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 1024 --rounds 2 \
      --checkpoint $C --r 5 0 10 --traj $D/traj_r5.npz $SET > logs/regrasp/eval_$1.log 2>&1 < /dev/null
    grep -aq "반경 10" logs/regrasp/eval_$1.log && break
    sleep 10
  done
  grep -a "^\[eval\]" logs/regrasp/eval_$1.log
  echo "$(date +%H:%M) $1 모두 끝"
}
student $RS1 "" "" > logs/regrasp/run_$RS1.log 2>&1 &
P1=$!
sleep 60
student $RS0 "env.dr_tact_drop=1.0" "dr_tact_drop=1.0" > logs/regrasp/run_$RS0.log 2>&1 &
P0=$!
wait $PH; echo "$(date +%H:%M) $RH: $(tail -1 logs/regrasp/run_$RH.log)"
wait $P1; wait $P0
grep -q "모두 끝" logs/regrasp/run_$RS1.log || echo "$(date +%H:%M) $RS1 이 끝까지 못 감" | tee -a logs/regrasp/STOPPED.txt

# 영상
for R in $RB $RS1; do
  D=$(dir_of $R); [ -f $D/traj_r5.npz ] || continue
  mkdir -p $D/video
  for K in succ mid fail; do
    timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_render.py --headless --npz $D/traj_r5.npz --kind $K --hold_s 1.0 --out $D/video/$K.mp4 > logs/regrasp/render_${R}_$K.log 2>&1 < /dev/null
    grep -a "\[render\] env" logs/regrasp/render_${R}_$K.log
  done
done
echo "$(date +%H:%M) 체인 모두 끝"
