#!/bin/bash
# 12-16 10:15: P4H_rr0 = P4H_rr + 외란 0 (사용자). P4H_r2s model_6649 에서 teacher 500 -> student 300 -> 묶음. 영상 체인이 끝난 뒤 시작.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
while [ -n "$(pgrep -f 'scripts/chain_1216_video.sh')" ]; do sleep 15; done
T=Pipet-Grasp4Press-P4Hrr0-Direct-v0 RUN=P4H_rr0 ITERS=500 T_DEADLINE=14:30 S_DEADLINE=16:45 \
CLI="--resume --load_run 2026-12-15_22-35-35_P4H_r2s --checkpoint model_6649.pt" bash scripts/chain_1215_r2s_train.sh
