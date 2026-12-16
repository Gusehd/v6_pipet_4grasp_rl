#!/bin/bash
# 12-16 09:0x: (1) 외란 끈 평가 2 개 = 실기 (외란 없음) 에 가까운 조건에서 P4H_r2s_S 와 P4H_d2_S 비교 (새 시작 상태)
#              (2) 사용자 01:50 선택: P4H_r2s_h (외란 절반) model_6649 에서 teacher 500 -> student 300 -> 묶음
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; T=Pipet-Grasp4Press-P4Hd2R2S-Direct-v0
for R in P4H_r2s_S P4H_d2_S; do
  SC=$(ls -v logs/rsl_rl/grasp3_press/*_${R}/model_*.pt | tail -1)
  EVAL_TAG=${R}_noDist timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 \
    env.h3_force_n=0.0 env.h3_torque_nm=0.0 env.h3_on_prob=0.0 > $L/eval_${R}_noDist.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 외란 끔, 새 시작 상태: $R ($SC)"; grep -a "^== 지표\|실패 원인\|^딸깍 진단" $L/eval_${R}_noDist.log; grep -a Traceback -A5 $L/eval_${R}_noDist.log | head -8
done
T=Pipet-Grasp4Press-P4Hd2R2SH-Direct-v0 RUN=P4H_r2s_h ITERS=500 T_DEADLINE=12:45 S_DEADLINE=15:00 \
CLI="--resume --load_run 2026-12-15_22-35-35_P4H_r2s --checkpoint model_6649.pt" bash scripts/chain_1215_r2s_train.sh
