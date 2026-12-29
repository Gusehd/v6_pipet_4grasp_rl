#!/bin/bash
# 12-16 밤 진단: 평가가 첫 에피소드만 세는 것이 학습 로그와 어긋나는 원인인가. 같은 체크포인트를 1 번째, 2 번째 에피소드로 평가.
# 예측 (가설이 맞다면): 7148 (residual 0 = 규칙) 1 번째 ~28 %, 2 번째 ~0 % (학습 로그 시작값). 7500: 2 번째가 학습 로그 쪽 (30-50 %).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
for C in logs/rsl_rl/grasp3_press/2026-12-16_13-20-00_P4H_rr0z0/model_7148.pt logs/rsl_rl/grasp3_press/2026-12-16_13-40-50_P4H_rr0z/model_7500.pt; do
  for E in 2; do
    T=$(basename $(dirname $C))_$(basename $C .pt)_ep$E
    EVAL_EPISODE=$E EVAL_TAG=$T timeout 3000 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hrr0-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $C --num_envs 512 > logs/p4/eval_$T.log 2>&1 < /dev/null
    echo "== $(date +%H:%M) $T"; grep -a "^== 지표\|^성공\|Traceback\|Error" logs/p4/eval_$T.log | head -4
  done
done
echo "== 끝"
