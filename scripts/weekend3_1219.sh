#!/bin/bash
# 12-19 01:20 (사용자 위임 "주말은 실험만", GPU 쉬지 않기): weekend2 (P4Htr 연장) 끝나면
#  (1) t3c student 길게 (600 회): student 가 teacher 보다 7.5 %p 낮음 (86.8 vs 94.3) -> 월요일 1 순위 후보 보강
#  (2) P4Ht3c seed 2 (P4Ht2f 7600 에서 400 회): 미리 조이기 (+3.1 N) 가 seed 하나의 우연인지
#  (3) P4Ht3c0 ablation (전류 벌점 끔): '시점 요구 + 상시 비용 -> 미리 조이기' 가설 검사
#  (4) t2s2 vs t2f 등 1024 평가 (GPU 비었을 때 하나씩): t3c7999_S 를 P4Ht2 판정으로 1024
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 3723320 2>/dev/null; do sleep 60; done
echo "$(date '+%a %H:%M') weekend3 시작"
D=$(ls -d logs/rsl_rl/grasp3_press/*_P4H_t3c | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3c S_RUN=P4H_t3c7999_S600 NE=6144 S_ITERS=600 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+6 hours" +%H:%M) bash scripts/student_stage_1217.sh
echo "$(date '+%a %H:%M') student 600 끝"
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 ITERS=400 LOAD_RUN=2026-12-18_06-43-40_P4H_t2f CKPT=model_7600.pt SEED=2 TO_H=5 bash scripts/chain_1218_teacher.sh
T=Pipet-Grasp4Press-P4Ht3c0-Direct-v0 RUN=P4H_t3c0 ITERS=400 LOAD_RUN=2026-12-18_06-43-40_P4H_t2f CKPT=model_7600.pt TO_H=5 bash scripts/chain_1218_teacher.sh
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
for R in P4H_t3cs2 P4H_t3c0; do
  RD=$(ls -d logs/rsl_rl/grasp3_press/*_$R | tail -1); C=$(ls -v $RD/model_*.pt | tail -1); it=$(basename $C .pt | sed 's/model_//')
  TK=$([ $R = P4H_t3c0 ] && echo P4Ht3c0 || echo P4Ht3c)
  EVAL_TAG=${R}${it}_rec RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$TK-Direct-v0 \
    --agent rsl_rl_rma_cfg_entry_point --checkpoint $C --num_envs 1024 > logs/p4/eval1024_${R}${it}.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $R $it 1024 기록 평가: $(grep -a '^성공' logs/p4/eval1024_${R}${it}.log | cut -c1-14)"
done
SD=$(ls -d logs/rsl_rl/grasp3_press/*_P4H_t3c7999_S | tail -1)
EVAL_TAG=t3cS_on_t2_1024 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht2-Direct-v0 \
  --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SD/model_299.pt --num_envs 1024 > logs/p4/eval1024_t3cS_on_P4Ht2.log 2>&1 < /dev/null
echo "$(date '+%a %H:%M') t3c7999_S 를 P4Ht2 판정 1024: $(grep -a '^성공' logs/p4/eval1024_t3cS_on_P4Ht2.log | cut -c1-14)"
echo "$(date '+%a %H:%M') weekend3 끝"
