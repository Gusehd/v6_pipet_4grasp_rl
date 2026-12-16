#!/bin/bash
# 12-16 01:50: P4H_r2s_h = P4H_r2s + 외란 절반 (env_cfg Grasp4PressP4Hd2R2SHEnvCfg). P4H_r2s model_6649 에서 teacher 500 회 -> student 300 -> 묶음.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Hd2R2SH-Direct-v0 RUN=P4H_r2s_h ITERS=500 T_DEADLINE=04:30 S_DEADLINE=06:40 \
CLI="--resume --load_run 2026-12-15_22-35-35_P4H_r2s --checkpoint model_6649.pt" bash scripts/chain_1215_r2s_train.sh
