#!/bin/bash
# 12-18 금 사용자 "월요일 오전 실기 목표, 주말은 실험만": P4Htr 체인이 끝나면 차례로
#  (1) P4Ht3c teacher (P4Ht2f 7600 에서 400 회, 3지 접촉 >= 3 판정) -> student -> 실기 묶음   [실기 대비 후보]
#  (2) P4Htp  teacher (7350 에서 300 회, P4Htr + 누르기 밀림 벌점) -> student -> 실기 묶음     [누를 때만 꽉]
#  (3) P4Ht2 seed 2 (7350 에서 300 회, P4Ht2f 와 seed 만 다름)                               [seed 잡음]
cd /home/wr/rl_project/v6_pipet_regrasp_rl
L=logs/p4
while kill -0 3653311 2>/dev/null; do sleep 60; done
echo "$(date '+%a %H:%M') P4Htr 체인 끝 -> 주말 시작"
dir_of() { ls -d logs/rsl_rl/grasp3_press/*_$1 2>/dev/null | tail -1; }
student() {   # $1 task, $2 run
  local D=$(dir_of $2); local C=$(ls -v $D/model_*.pt | tail -1); local it=$(basename $C .pt | sed 's/model_//')
  echo "$(date '+%a %H:%M') student ${2}${it}_S 시작"
  T=$1 RUN=$2 S_RUN=${2}${it}_S NE=6144 S_ITERS=300 D=$D C=$C S_DEADLINE=$(date -d "+4 hours" +%H:%M) bash scripts/student_stage_1217.sh
  echo "$(date '+%a %H:%M') student ${2}${it}_S 끝"
}
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3c ITERS=400 LOAD_RUN=2026-12-18_06-43-40_P4H_t2f CKPT=model_7600.pt TO_H=5 bash scripts/chain_1218_teacher.sh
student Pipet-Grasp4Press-P4Ht3c-Direct-v0 P4H_t3c
T=Pipet-Grasp4Press-P4Htp-Direct-v0 RUN=P4H_tp ITERS=300 LOAD_RUN=2026-12-17_12-11-19_P4H_r CKPT=model_7350.pt TO_H=4 bash scripts/chain_1218_teacher.sh
student Pipet-Grasp4Press-P4Htp-Direct-v0 P4H_tp
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2s2 ITERS=300 LOAD_RUN=2026-12-17_12-11-19_P4H_r CKPT=model_7350.pt SEED=2 TO_H=4 bash scripts/chain_1218_teacher.sh
echo "$(date '+%a %H:%M') 주말 체인 모두 끝"
