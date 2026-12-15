#!/bin/bash
# 12-15 저녁: teacher 회차별 student 옮김 성적 (설계 변경 없음). 6050 -> d2_S 54.2 %, 8049 -> d2c_S 31.0 %.
# 질문: student 성적이 가장 좋은 teacher 회차는? 예측: 6050~6550 사이 최고, 그 뒤 떨어짐
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; T=Pipet-Grasp4Press-P4Hd2-Direct-v0; D=2026-12-15_06-10-16_P4H_d2c
for CK in 6550 7050; do
  R=P4H_d2c${CK}_S
  timeout 10800 $IS -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 4096 --max_iterations 300 --run_name $R --logger tensorboard --load_run $D --checkpoint model_$CK.pt > $L/train_$R.log 2>&1 < /dev/null
  SD=$(ls -d logs/rsl_rl/grasp3_press/*_$R | tail -1); SC=$(ls -v $SD/model_*.pt | tail -1)
  EVAL_TAG=$R RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_$R.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) student $R (teacher $CK)"; grep -a "^== 지표\|^딸깍 진단" $L/eval_$R.log
done
echo "$(date +%H:%M) 체인 모두 끝"
