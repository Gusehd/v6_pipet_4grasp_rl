#!/bin/bash
# 12-19 17:20 (주말 위임, GPU 쉬지 않기): weekend4 끝나면
#  (1) P4Ht2 대조군을 P4Ht3c 와 같은 출발·같은 학습량으로 (P4Ht2f 7600 -> 8000, 400 회): 3지 판정만 다르게 해 '시점 요구 -> 미리 조이기' 를 학습량과 분리
#  (2) P4Ht3c0 seed 2 (비용 없음 미리 조임 +10 N 재현?)
#  (3) P4Ht3c seed 2 student 600 회 (실기 후보 둘째)
#  (4) 위 teacher 들 1024 기록 평가
cd /home/wr/rl_project/v6_pipet_regrasp_rl
while kill -0 4153405 2>/dev/null; do sleep 60; done
echo "$(date '+%a %H:%M') weekend5 시작"
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2L ITERS=400 LOAD_RUN=2026-12-18_06-43-40_P4H_t2f CKPT=model_7600.pt TO_H=5 bash scripts/chain_1218_teacher.sh
T=Pipet-Grasp4Press-P4Ht3c0-Direct-v0 RUN=P4H_t3c0s2 ITERS=400 LOAD_RUN=2026-12-18_06-43-40_P4H_t2f CKPT=model_7600.pt SEED=2 TO_H=5 bash scripts/chain_1218_teacher.sh
D=$(ls -d logs/rsl_rl/grasp3_press/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S600 NE=6144 S_ITERS=600 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+6 hours" +%H:%M) bash scripts/student_stage_1217.sh
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
for spec in P4H_t2L:P4Ht2 P4H_t3c0s2:P4Ht3c0; do
  IFS=: read R TK <<< "$spec"; RD=$(ls -d logs/rsl_rl/grasp3_press/*_$R | tail -1); C=$(ls -v $RD/model_*.pt | tail -1); it=$(basename $C .pt | sed 's/model_//')
  EVAL_TAG=${R}${it}_rec RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$TK-Direct-v0 \
    --agent rsl_rl_rma_cfg_entry_point --checkpoint $C --num_envs 1024 > logs/p4/eval1024_${R}${it}.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $R $it 1024 기록 평가: $(grep -a '^성공' logs/p4/eval1024_${R}${it}.log | cut -c1-14)"
done
echo "$(date '+%a %H:%M') weekend5 끝"
