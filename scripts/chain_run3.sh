#!/bin/bash
# 범용 학습 체인 (2026-12-08 22:00 chain_run2.sh 복사 + 평가에도 EXTRA 를 넘김 = 고정 짝 정책 경로 버그 고침): TASK, RUN, EXTRA (hydra 덧붙임) 를 환경 변수로. 돌고 있는 동안 고치지 않는다.
#   nohup setsid bash scripts/chain_pt.sh > logs/p4/chain_pt.log 2>&1 &
# 1) πT teacher (Pipet-Grasp4Press-PT-Direct-v0: 엄지 4 관절, 4지 = 고정 π4 P4_S1 model_450) 학습 (DEADLINE 까지 못 끝나면 마지막 저장본)
# 2) 평가 (결정적, 1024 env, RECORD_POSE) -> 3) 영상 성공·실패 (촉각 패널 + 버튼 깊이·자세 오차, 가까이 = 이젝터)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
ITERS=${ITERS:-1500}; NE=${NE:-4096}; DEADLINE=${DEADLINE:-23:30}; RUN=${RUN:?}; T=${TASK:?}; EXTRA=${EXTRA:-}; CLI=${CLI:-}
L=logs/p4
END=$(date -d "$DEADLINE" +%s); [ "$END" -lt "$(date +%s)" ] && END=$(date -d "tomorrow $DEADLINE" +%s)
echo "$(date +%H:%M) 체인 시작: $RUN ($ITERS 회, env $NE, 마감 $DEADLINE)"
LOG=$L/train_$RUN.log
for t in 1 2 3; do
  LEFT=$(( END - $(date +%s) ))
  timeout -s INT $LEFT ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
    --max_iterations $ITERS --run_name $RUN --logger tensorboard agent.save_interval=50 $EXTRA $CLI > $LOG 2>&1 < /dev/null
  grep -aq "Learning iteration" $LOG && break
  sleep 20
done
grep -aq "Training time" $LOG && echo "$(date +%H:%M) $RUN 학습 끝" || echo "$(date +%H:%M) $RUN 학습이 마감 전에 못 끝남 (마지막 저장본으로 평가)"
D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN | tail -1); C=$(ls -v $D/model_*.pt | tail -1)
for t in 1 2 3; do
  EVAL_TAG=$RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
    --checkpoint $C --num_envs 1024 $EXTRA > $L/eval_$RUN.log 2>&1 < /dev/null
  grep -aq "==== 평가" $L/eval_$RUN.log && break
  sleep 10
done
echo "== $RUN ($C)"; grep -a "^== \|^성공\|^눌림 기준\|^딸깍 진단" $L/eval_$RUN.log
NPZ=$(ls $D/p4_traj_*_$RUN.npz 2>/dev/null | tail -1)
mkdir -p $D/video
for K in succ fail; do
  [ -n "$NPZ" ] || break
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $RUN --out $D/video/${RUN}_$K.mp4 > $L/render_${RUN}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_${RUN}_$K.log
done
echo "$(date +%H:%M) 체인 모두 끝"
