#!/bin/bash
# 12-16 오후: 실기 9 회와 비교할 sim 궤적 (외란 0, RECORD_POSE). 학습과 GPU 를 나눠 쓰므로 512 env.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; ND="env.h3_force_n=0.0 env.h3_torque_nm=0.0 env.h3_on_prob=0.0"
for X in P4H_d2_S:Pipet-Grasp4Press-P4Hd2-Direct-v0:old P4H_d2_S:Pipet-Grasp4Press-P4Hd2R2S-Direct-v0:new P4H_r2s_S:Pipet-Grasp4Press-P4Hd2R2S-Direct-v0:new; do
  IFS=: read R T S <<< "$X"
  SC=$(ls -v logs/rsl_rl/grasp3_press/*_${R}/model_*.pt | tail -1)
  EVAL_TAG=${R}_${S}_noDist_cmp RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 512 $ND \
    > $L/eval_${R}_${S}_noDist_cmp.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) $R $S"; grep -a "^== 지표\|실패 원인" $L/eval_${R}_${S}_noDist_cmp.log; grep -a Traceback -A5 $L/eval_${R}_${S}_noDist_cmp.log | head -8
done
echo "== 끝"
