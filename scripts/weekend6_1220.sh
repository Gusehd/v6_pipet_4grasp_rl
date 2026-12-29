#!/bin/bash
# 12-20 04:00 (사용자 "공격적으로"): student >= 95 % 노리기, 전류 벌점 그대로. weekend5 끝나면
#  (0) t3c S600 을 P4Ht2 판정으로 1024 평가 (10 분)
#  (1) P4Ht3cH teacher (어려운 시작 가중, t3cs2 7999 에서 400 회) -> 고른 시작 1024 기록 평가 -> student 600 회 -> 고른 시작 1024 평가
#  (2) tp7649 student 600 회  (3) t3c 계열 student 1200 회
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 294388 2>/dev/null; do sleep 60; done
echo "$(date '+%a %H:%M') weekend6 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
ev() { # $1 태그 $2 task $3 agent $4 ckpt
  EVAL_TAG=$1 RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$2-Direct-v0 --agent $3 \
    --checkpoint $4 --num_envs 1024 > logs/p4/eval1024_$1.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $1 ($2 판정, 고른 시작) 1024: $(grep -a '^성공' logs/p4/eval1024_$1.log | cut -c1-14)"
}
ev t3cS600_t2crit P4Ht2 rsl_rl_rma_adapt_cfg_entry_point $(ls -v $G/*_P4H_t3c7999_S600/model_*.pt | tail -1)
T=Pipet-Grasp4Press-P4Ht3cH-Direct-v0 EVAL_T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cH ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=5 bash scripts/chain_1220_teacher.sh
D=$(ls -d $G/*_P4H_t3cH | tail -1); C=$(ls -v $D/model_*.pt | tail -1); it=$(basename $C .pt | sed 's/model_//')
ev P4H_t3cH${it}_rec P4Ht3c rsl_rl_rma_cfg_entry_point $C
T=Pipet-Grasp4Press-P4Ht3cH-Direct-v0 RUN=P4H_t3cH S_RUN=P4H_t3cH${it}_S600 NE=6144 S_ITERS=600 D=$D C=$C S_DEADLINE=$(date -d "+5 hours" +%H:%M) bash scripts/student_stage_1217.sh
ev P4H_t3cH${it}_S600_uni P4Ht3c rsl_rl_rma_adapt_cfg_entry_point $(ls -v $G/*_P4H_t3cH${it}_S600/model_*.pt | tail -1)
D=$(ls -d $G/*_P4H_tp | tail -1)
T=Pipet-Grasp4Press-P4Htp-Direct-v0 RUN=P4H_tp S_RUN=P4H_tp7649_S600 NE=6144 S_ITERS=600 D=$D C=$D/model_7649.pt S_DEADLINE=$(date -d "+5 hours" +%H:%M) bash scripts/student_stage_1217.sh
a=$(grep -a '^성공' logs/p4/eval_P4H_t3c7999_S600.log | awk '{print $2}'); b=$(grep -a '^성공' logs/p4/eval_P4H_t3cs27999_S600.log | awk '{print $2}')
if awk "BEGIN{exit !(${b:-0} > ${a:-0})}"; then R=P4H_t3cs2; else R=P4H_t3c; fi
D=$(ls -d $G/*_$R | tail -1); echo "$(date '+%a %H:%M') S1200 teacher $R (S600: seed1 $a, seed2 $b)"
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=$R S_RUN=${R}7999_S1200 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1217.sh
echo "$(date '+%a %H:%M') weekend6 끝"
