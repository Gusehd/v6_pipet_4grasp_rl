#!/bin/bash
# 12-16 18:4x: 학습 로그 (28-43 %) 와 결정적 평가 (512/1024 env: 5-6 %) 가 어긋나는 원인 가르기.
# 가설: env 수에 따라 물리가 달라짐 (학습 4096). 예측: 맞다면 4096 env 평가가 학습 로그 쪽 (~30 %) 으로 올라간다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
C=logs/rsl_rl/grasp3_press/2026-12-16_13-40-50_P4H_rr0z/model_7500.pt
for N in 4096; do
  EVAL_TAG=P4H_rr0z_n$N timeout 3000 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hrr0-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
    --checkpoint $C --num_envs $N > logs/p4/eval_P4H_rr0z_n$N.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) env $N"; grep -a "^== 지표\|^성공\|^버튼 실제\|Traceback" logs/p4/eval_P4H_rr0z_n$N.log
done
