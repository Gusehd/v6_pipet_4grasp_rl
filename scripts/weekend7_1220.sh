#!/bin/bash
# 12-20 06:10: weekend6 대체. P4Ht3cH (어려운 시작 가중) 이 예측과 달리 어려운 시작을 못 올림 (63 % 그대로, 정상 99.4 -> 98.3) -> 그 student 는 건너뜀.
#  (1) t3cH 마지막 teacher 고른 시작 1024 기록 평가 (판정용)
#  (2) tp7649 student 600 회 (2지 후보, 95 % 넘나)
#  (3) t3cs2 7999 student 600 회 seed 2 (같은 teacher, student seed 만 다르게: 94.8 % 가 재현되나 = 실기 1 순위의 믿음)
#  (4) t3cs2 7999 student 1200 회
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 602249 2>/dev/null; do sleep 60; done
echo "$(date '+%a %H:%M') weekend7 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
ev() { EVAL_TAG=$1 RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$2-Direct-v0 --agent $3 \
    --checkpoint $4 --num_envs 1024 > logs/p4/eval1024_$1.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $1 ($2 판정, 고른 시작) 1024: $(grep -a '^성공' logs/p4/eval1024_$1.log | cut -c1-14)"; }
D=$(ls -d $G/*_P4H_t3cH | tail -1); CK=$(ls -v $D/model_*.pt | tail -1); it=$(basename $CK .pt | sed 's/model_//')
ev P4H_t3cH${it}_rec P4Ht3c rsl_rl_rma_cfg_entry_point $CK
D=$(ls -d $G/*_P4H_tp | tail -1)
T=Pipet-Grasp4Press-P4Htp-Direct-v0 RUN=P4H_tp S_RUN=P4H_tp7649_S600 NE=6144 S_ITERS=600 D=$D C=$D/model_7649.pt S_DEADLINE=$(date -d "+5 hours" +%H:%M) bash scripts/student_stage_1220.sh
D=$(ls -d $G/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S600s2 SEED=2 NE=6144 S_ITERS=600 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+5 hours" +%H:%M) bash scripts/student_stage_1220.sh
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S1200 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') weekend7 끝"
