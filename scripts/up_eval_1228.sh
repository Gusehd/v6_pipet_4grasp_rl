#!/bin/bash
# 12-28: 피펫이 손 안에서 위로 0/3/6/10 mm 밀린 채 시작할 때 규칙 (행동 0) 과 정책의 버튼 성공률. 검지 = 규칙, 1024 env
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1
C=${C:-$PWD/logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/model_599.pt}; N=${N:-pol}; AG=${AG:-rsl_rl_rma_adapt_cfg_entry_point}
run() { local d=$1 z=$2 t=up$1_$3 s=$PWD/logs/p4/snap_up$1_1228.pt; [ $d = 0 ] && s=$PWD/logs/p4/snap_r2s_1215.pt
  ZERO_ACTION=$z EVAL_TAG=$t timeout 900 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent $AG --checkpoint $C --num_envs 1024 env.h2_snapshot=$s > logs/p4/eval_$t.log 2>&1 < /dev/null
  echo "$(date +%H:%M) $t | $(grep -a '^성공' logs/p4/eval_$t.log) | $(grep -a '눌림 기준별' logs/p4/eval_$t.log) | $(grep -ao '끝까지 놓치지 않음 [0-9.]* %' logs/p4/eval_$t.log)"; }
for d in ${DS:-0 3 6 10}; do [ "${RULE:-1}" = 1 ] && { run $d 1 rule & sleep 20; }; run $d 0 $N & sleep 20; [ $d = 3 ] && wait; done; wait
