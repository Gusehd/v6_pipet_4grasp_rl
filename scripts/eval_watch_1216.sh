#!/bin/bash
# 12-16 밤: 학습 중 평가 (learn_with_eval) 와 학습 로그 성공률이 별도 평가와 다름 (rr0h 7247: 학습 중 4.1 % vs 별도 67.4 %).
# 진행 판단은 별도 프로세스 결정적 평가로: 학습 run 폴더의 새 체크포인트를 100 회마다 512 env 로 평가.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
RUN=${RUN:-P4H_rr0c}; T=${T:-Pipet-Grasp4Press-P4Hrr0T0HC-Direct-v0}; STEP=${STEP:-100}; UNTIL=${UNTIL:-02:40}
end=$(date -d "$UNTIL" +%s); [ $end -lt $(date +%s) ] && end=$(date -d "tomorrow $UNTIL" +%s)
last=0
while [ $(date +%s) -lt $end ]; do
  D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN 2>/dev/null | tail -1)
  C=$(ls -v $D/model_*.pt 2>/dev/null | tail -1); it=$(basename "$C" .pt | sed 's/model_//')
  if [ -n "$it" ] && [ $((it - last)) -ge $STEP ]; then
    last=$it
    EVAL_TAG=${RUN}_w$it timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $C --num_envs 512 > logs/p4/evalw_${RUN}_$it.log 2>&1 < /dev/null
    echo "== $(date +%H:%M) $RUN model_$it | $(grep -a '^성공' logs/p4/evalw_${RUN}_$it.log | cut -c1-40) | $(grep -a '딸깍 진단' logs/p4/evalw_${RUN}_$it.log | sed 's/.*밀림 최대 중앙/밀림 중앙/' | cut -c1-60) | $(grep -a '버튼 실제' logs/p4/evalw_${RUN}_$it.log | sed 's/.*기준 10 mm/10 mm/')"
  fi
  sleep 120
done
echo "== 감시 끝"
