#!/bin/bash
# 12-16 09:30: P4H_rr = P4H_r2s + 엄지만 규칙 push_tip + 보정 ±0.15 rad (env_cfg Grasp4PressP4HrrEnvCfg). P4H_r2s model_6649 에서 teacher 500 -> student 300 -> 묶음.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
while pgrep -f "scripts/rsl_rl/eval_policy.py" > /dev/null; do sleep 10; done
T=Pipet-Grasp4Press-P4Hrr-Direct-v0 RUN=P4H_rr ITERS=500 T_DEADLINE=13:00 S_DEADLINE=15:15 \
CLI="--resume --load_run 2026-12-15_22-35-35_P4H_r2s --checkpoint model_6649.pt" bash scripts/chain_1215_r2s_train.sh
