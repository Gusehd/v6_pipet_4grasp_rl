#!/bin/bash
# 12-21 월 10:55 (사용자 "진행"): 검지 받침 실험 P4Ht4i (P4Ht3c + 누르기 구간 검지 받침 보상 하나)
#  (1) teacher 400 회 (t3cs2 7999 에서) -> 1024 기록 평가  (2) student 600 회 -> 평가·영상·묶음
#  (3) 대기용: t3cs2 7999 student 1200 회 seed 2 (아침에 멈춘 것, GPU 쉬지 않게)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon9 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
T=Pipet-Grasp4Press-P4Ht4i-Direct-v0 RUN=P4H_t4i ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
D=$(ls -d $G/*_P4H_t4i | tail -1); CK=$(ls -v $D/model_*.pt | tail -1); it=$(basename $CK .pt | sed 's/model_//')
EVAL_TAG=P4H_t4i${it}_rec RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht4i-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
  --checkpoint $CK --num_envs 1024 > logs/p4/eval1024_P4H_t4i${it}_rec.log 2>&1 < /dev/null
echo "$(date '+%a %H:%M') teacher t4i $it 1024: $(grep -a '^성공' logs/p4/eval1024_P4H_t4i${it}_rec.log | cut -c1-14)"
T=Pipet-Grasp4Press-P4Ht4i-Direct-v0 RUN=P4H_t4i S_RUN=P4H_t4i${it}_S600 NE=6144 S_ITERS=600 D=$D C=$CK S_DEADLINE=$(date -d "+5 hours" +%H:%M) bash scripts/student_stage_1220.sh
D=$(ls -d $G/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S1200s2 SEED=2 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') mon9 끝"
