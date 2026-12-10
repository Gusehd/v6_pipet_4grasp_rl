#!/bin/bash
# P4G_a model_5500 -> student (12-10 05:10). 체인 student 부분과 같은 명령.
cd ~/rl_project/v6_pipet_regrasp_rl
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
L=logs/p4; S_RUN=P4G_a_S; SL=$L/train_$S_RUN.log
for t in 1 2 3; do
  rm -rf logs/rsl_rl/grasp3_press/*_$S_RUN
  timeout 7200 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task Pipet-Grasp4Press-P4G-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 4096 \
    --max_iterations 300 --run_name $S_RUN --logger tensorboard --load_run 2026-12-09_16-41-20_P4G_a --checkpoint model_5500.pt > $SL 2>&1 < /dev/null
  grep -aq "Learning iteration" $SL && break
  sleep 20
done
SC=$(ls -v logs/rsl_rl/grasp3_press/*_$S_RUN/model_*.pt | tail -1)
for t in 1 2 3; do
  EVAL_TAG=$S_RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4G-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point \
    --checkpoint $SC --num_envs 1024 > $L/eval_$S_RUN.log 2>&1 < /dev/null
  grep -aq "==== 평가" $L/eval_$S_RUN.log && break
  sleep 10
done
echo "== student $S_RUN ($SC)"; grep -a "^== \|^성공\|^딸깍 진단" $L/eval_$S_RUN.log
echo "$(date +%H:%M) 모두 끝"
