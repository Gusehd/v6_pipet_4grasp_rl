#!/bin/bash
# 12-18 사용자 승인: P4Ht0f 끝나면 (1) student (teacher P4H_t2f 7600, 버그 수정 환경) -> (2) P4Htr (누르는 구간 전류² 벌점 끔, 7350 에서)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3451743 2>/dev/null; do sleep 60; done
D=$(ls -d logs/rsl_rl/grasp3_press/*_P4H_t2f | tail -1)
echo "$(date +%H:%M) student 시작 (teacher $D/model_7600.pt)"
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2f S_RUN=P4H_t2f7600_S NE=6144 S_ITERS=300 D=$D C=$D/model_7600.pt S_DEADLINE=16:30 bash scripts/student_stage_1217.sh
echo "$(date +%H:%M) student 체인 끝 -> P4Htr"
bash scripts/chain_1218_P4Htr.sh > logs/p4/chain_1218_P4Htr.log 2>&1
echo "$(date +%H:%M) P4Htr 체인 끝"
