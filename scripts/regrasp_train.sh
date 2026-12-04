#!/bin/bash
# 재파지 teacher 학습 + 끝나면 1000 에피소드 넘게 평가 (2026-12-04). 로그는 이 PC 에만 (tensorboard).
#   TASK=Pipet-Regrasp-G1-Direct-v0 RUN=G1_teacher ITERS=1500 NUM_ENVS=3072 nohup setsid bash scripts/regrasp_train.sh > logs/regrasp/run_G1_teacher.log 2>&1 &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
: "${TASK:?}" "${RUN:?}"; L=logs/regrasp/train_$RUN.log
for t in 1 2 3 4; do                                             # Kit 이 시작 직후 가끔 죽는다
  echo "$(date +%H:%M) $RUN 학습 시작 (시도 $t)"
  ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $TASK --agent rsl_rl_rma_cfg_entry_point --num_envs ${NUM_ENVS:-3072} \
    --max_iterations ${ITERS:-1500} --run_name $RUN --logger tensorboard --eval_interval ${EVERY:-100} $EXTRA > $L 2>&1 < /dev/null
  grep -aq "Learning iteration" $L && break
  sleep 20
done
grep -aq "Training time" $L && echo "$(date +%H:%M) $RUN 학습 끝" || { echo "$(date +%H:%M) $RUN 학습이 끝까지 못 감"; tail -c 1500 $L; }
D=$(ls -d logs/rsl_rl/regrasp/*_$RUN | tail -1); C=$(ls -v $D/model_*.pt | tail -1)
for t in 1 2 3; do
  timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_eval.py --headless --task $TASK --num_envs 1024 --rounds 2 --checkpoint $C --r 5 0 10 --traj $D/traj_r5.npz > logs/regrasp/eval_$RUN.log 2>&1 < /dev/null
  grep -aq "반경 10" logs/regrasp/eval_$RUN.log && break
  sleep 10
done
grep -a "^\[eval\]" logs/regrasp/eval_$RUN.log
echo "$(date +%H:%M) $RUN 모두 끝"
