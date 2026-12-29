#!/bin/bash
# 12-18 15:25: P4Htr 마지막 (7649) 에서 누름/나머지 비율 1.43 -> 1.67, 검지 전류 33 -> 55 mA (한 점이라 잡음일 수 있음).
# 늦게 나타나는 효과인지 보려고 주말 체인 (weekend_1218.sh) 끝에 P4Htr 를 300 회 더 이어 붙임 (GPU 놀지 않게).
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3683834 2>/dev/null; do sleep 60; done
T=Pipet-Grasp4Press-P4Htr-Direct-v0 RUN=P4H_trx ITERS=300 LOAD_RUN=2026-12-18_13-14-29_P4H_tr CKPT=model_7649.pt TO_H=4 bash scripts/chain_1218_teacher.sh
echo "$(date '+%a %H:%M') weekend2 끝"
