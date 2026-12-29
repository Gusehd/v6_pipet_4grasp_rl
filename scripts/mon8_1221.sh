#!/bin/bash
# 12-21 월 10:30: (1) 규칙 (rr0z0 model_7148 = residual 0) 을 지금 판정 P4Ht3c 로 1024 기록 평가 -> 1 순위와 같은 판정·지표로 비교
#  (2) t3cs2 7999 student 1200 회 seed 2 (S1200 95.4 % 재현 확인, GPU 쉬지 않기)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon8 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
EVAL_TAG=rule7148_t3c RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
  --checkpoint $G/2026-12-16_13-20-00_P4H_rr0z0/model_7148.pt --num_envs 1024 > logs/p4/eval1024_rule7148_t3c.log 2>&1 < /dev/null
echo "$(date '+%a %H:%M') 규칙 P4Ht3c 1024: $(grep -a '^성공' logs/p4/eval1024_rule7148_t3c.log | cut -c1-14)"
D=$(ls -d $G/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S1200s2 SEED=2 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') mon8 끝"
