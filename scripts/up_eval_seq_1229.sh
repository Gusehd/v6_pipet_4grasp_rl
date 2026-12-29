#!/bin/bash
# 12-29: up_eval_1228 과 같은 평가를 한 번에 하나씩 (qwen 이 20 GB 를 잡고 있을 때, 남은 10 GB 안에서)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1
C=$PWD/logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/model_599.pt
for d in 0 10 6 3; do for z in 1 0; do n=$([ $z = 1 ] && echo rule || echo pol); t=up${d}_$n; s=$PWD/logs/p4/snap_up${d}_1228.pt; [ $d = 0 ] && s=$PWD/logs/p4/snap_r2s_1215.pt
  ZERO_ACTION=$z EVAL_TAG=$t timeout 900 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $C --num_envs 1024 env.h2_snapshot=$s > logs/p4/eval_$t.log 2>&1 < /dev/null
  echo "$(date +%H:%M) $t | $(grep -a '^성공' logs/p4/eval_$t.log) | $(grep -a '눌림 기준별' logs/p4/eval_$t.log) | $(grep -ao '끝까지 놓치지 않음 [0-9.]* %' logs/p4/eval_$t.log)"; done; done
