#!/bin/bash
# 2026-12-08 18:50: chain_run2.sh 평가가 EXTRA (고정 짝 정책 경로) 를 안 넘긴 버그 -> 평가·영상만 다시 (EXTRA 포함). 사용: RUN=PT2 TASK=... EXTRA="env.pt_pi4=..." TAG=PT2fix bash scripts/eval_run.sh
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
RUN=${RUN:?}; T=${TASK:?}; EXTRA=${EXTRA:-}; TAG=${TAG:-${RUN}fix}; L=logs/p4
D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN | tail -1); C=$(ls -v $D/model_*.pt | tail -1)
for t in 1 2 3; do
  EVAL_TAG=$TAG RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent ${AGENT:-rsl_rl_rma_cfg_entry_point} \
    --checkpoint $C --num_envs 1024 $EXTRA > $L/eval_$TAG.log 2>&1 < /dev/null
  grep -aq "==== 평가" $L/eval_$TAG.log && break
  sleep 10
done
echo "== $TAG ($C)"; grep -a "^== \|^성공\|^눌림 기준\|^딸깍 진단\|고정" $L/eval_$TAG.log | cut -c1-300
NPZ=$(ls $D/p4_traj_*_$TAG.npz 2>/dev/null | tail -1)
for K in succ fail; do
  [ -n "$NPZ" ] || break
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $TAG --out $D/video/${TAG}_$K.mp4 > $L/render_${TAG}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_${TAG}_$K.log
done
echo "$(date +%H:%M) 평가 끝 ($TAG)"
