#!/bin/bash
# 12-28: 팁 버리기 정책을 그대로 두고 누르기 전 대기 2.0 / 1.0 / 0.5 초 (시각 건너뛰기). 검지 고정, 1024 env, 셋을 동시에
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 3; done
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1
C=logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/model_599.pt
run() { WAIT_SKIP=$2 EVAL_TAG=wait_$1 timeout 900 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $C --num_envs 1024 > logs/p4/eval_wait_$1.log 2>&1 < /dev/null
  echo "대기 $1 | $(grep -a '대기 건너뛰기' logs/p4/eval_wait_$1.log) | $(grep -a '^성공' logs/p4/eval_wait_$1.log) | $(grep -aE '^(click_slip_mm|btn_mm|pose_click_max_mm) ' logs/p4/eval_wait_$1.log | cut -c1-70 | tr '\n' ' ')"; }
run 2.0 40,0 & run 1.0 20,20 & run 0.5 10,30 & wait
