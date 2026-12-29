#!/bin/bash
# 12-20 weekend6 용 (eval_retry_1219b 복사): eval_watch 가 Isaac 시작 실패 (빈 결과) 로 끝난 평가를 한 번 다시 돌린다. 결과는 logs/p4/evalw_retry.log
cd /home/wr/rl_project/v6_pipet_regrasp_rl
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
declare -A TASK=([P4H_t3cH]=P4Ht3c)
while true; do
  for RUN in "${!TASK[@]}"; do
    for f in $(ls logs/p4/evalw_${RUN}_[0-9]*.log 2>/dev/null); do
      grep -aq '^성공' $f && continue
      [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 300 ] && continue
      it=$(basename $f .log | sed "s/evalw_${RUN}_//"); D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN | tail -1)
      ps -eo args | grep -q "[e]val_watch_1216.sh" && continue      # 12-20: eval_watch 가 도는 동안은 안 함 (05:41 8200 재시도와 8250 이 겹쳐 메모리 부족)
      ps -eo args | grep -q "[e]val_policy.py" && continue           # 다른 평가가 돌면 기다림 (같이 돌면 GPU 메모리 부족, 12-18 16:38 7750)
      [ -f $f.crash1 ] && continue
      mv $f $f.crash1; touch $f.crash1
      EVAL_TAG=${RUN}_w$it timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-${TASK[$RUN]}-Direct-v0 \
        --agent rsl_rl_rma_cfg_entry_point --checkpoint $D/model_$it.pt --num_envs 512 > $f 2>&1 < /dev/null
      echo "== $(date +%H:%M) $RUN model_$it (다시) | $(grep -a '^성공' $f | cut -c1-40) | $(grep -a '딸깍 진단' $f | sed 's/.*밀림 최대 중앙/밀림 중앙/' | cut -c1-60)" >> logs/p4/evalw_retry.log
    done
  done
  ps -eo args | grep -q "[w]eekend7_1220.sh" || break
  sleep 120
done
