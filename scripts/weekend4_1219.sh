#!/bin/bash
# 12-19 05:55: weekend3 끝나면 teacher 들 1024 기록 평가 (미리 조이기 지표를 같은 학습량끼리 비교: P4Ht3c 7999 (총 650 회) vs P4Htr 연장 7948 (총 600 회))
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 4019419 2>/dev/null; do sleep 60; done
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
for spec in P4H_trx:P4Htr:7948 P4H_t3c:P4Ht3c:7999 P4H_tp:P4Htp:7649; do
  IFS=: read R TK it <<< "$spec"; RD=$(ls -d logs/rsl_rl/grasp3_press/*_$R | tail -1)
  EVAL_TAG=${R}${it}_rec RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$TK-Direct-v0 \
    --agent rsl_rl_rma_cfg_entry_point --checkpoint $RD/model_$it.pt --num_envs 1024 > logs/p4/eval1024_${R}${it}.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $R $it 1024 기록 평가: $(grep -a '^성공' logs/p4/eval1024_${R}${it}.log | cut -c1-14)"
done
echo "$(date '+%a %H:%M') weekend4 끝"
