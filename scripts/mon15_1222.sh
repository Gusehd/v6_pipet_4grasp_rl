#!/bin/bash
# 12-22 16:10 (사용자 승인 "1번만"): P4Ht3cI = P4Ht3c + 검지 고정 + 3지 판정 없음, 처음부터 teacher 1000 회 (250 회마다 별도 평가) -> student 600 회 -> 실기 묶음
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
T=Pipet-Grasp4Press-P4Ht3cI-Direct-v0 RUN=P4H_t3cI ITERS=1000 TO_H=9 EW_STEP=250 bash scripts/chain_1221_teacher.sh
D=$(ls -d logs/rsl_rl/grasp3_press/*_P4H_t3cI 2>/dev/null | tail -1); C=$(ls -v $D/model_*.pt | tail -1)
[ -n "$C" ] || { echo "teacher 저장본 없음"; exit 1; }
it=$(basename $C .pt | sed 's/model_//')
T=Pipet-Grasp4Press-P4Ht3cI-Direct-v0 RUN=P4H_t3cI S_RUN=P4H_t3cI${it}_S600 NE=6144 S_ITERS=600 D=$D C=$C S_DEADLINE=$(date -d "+6 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date +%H:%M) mon15 끝"
