#!/bin/bash
# 12-21 19:55 (사용자 승인): R2z 멈춤 (복귀 0 %, 손 목표 26.7° 고정) -> R3 (P4Ht3cR3 = R2 + 복귀 구간 손 목표 규칙) 처음부터.
#  smoke (512 env, 12 회, 결정적 256): 누르기 82.8 %, 복귀 57 %, 둘 다 52.7 %, 손 목표 차 0.0°, 끝 피펫 4.3 mm
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon14 시작"
T=Pipet-Grasp4Press-P4Ht3cR3-Direct-v0 RUN=P4H_t3cR3z ITERS=3000 TO_H=20 EW_STEP=250 bash scripts/chain_1221_teacher.sh
echo "$(date '+%a %H:%M') mon14 끝"
