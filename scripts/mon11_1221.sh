#!/bin/bash
# 12-21 12:20 사용자: 3 갈래 비교 (같은 출발 t3cs2 7999, 400 회, 차이 하나씩). C 정의 = 검지를 catch 점 (쥘 때 거는 헤드 아랫면) 에 걸어 두기.
#  (0) A0 = 출발점 t3cs2 7999 를 검지-catch 거리 기록과 함께 1024 평가 (기준값)
#  (C) P4Ht4h: + 검지 걸이 보상   (B) P4Ht2: 판정 손가락 수 조건 없음   (A+) P4Ht3c 그대로 400 회 (학습 길이 대조)
#  각 1024 기록 평가 (자기 판정). 마지막 대기용: S1200 seed 2. student 는 결과 보고 고름.
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon11 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
ev() { local CK=$2 tag=$1 task=$3
  for t in 1 2 3; do
    EVAL_TAG=$tag RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$task-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $CK --num_envs 1024 > logs/p4/eval1024_$tag.log 2>&1 < /dev/null
    grep -aq "^성공" logs/p4/eval1024_$tag.log && break; sleep 20
  done
  echo "$(date '+%a %H:%M') $tag ($task 판정) 1024: $(grep -a '^성공' logs/p4/eval1024_$tag.log | cut -c1-14)"; }
last() { local D=$(ls -d $G/*_$1 | tail -1); ls -v $D/model_*.pt | tail -1; }
A0=$G/2026-12-19_10-27-25_P4H_t3cs2/model_7999.pt
ev P4H_A0_7999_hd $A0 P4Ht3c
T=Pipet-Grasp4Press-P4Ht4h-Direct-v0 RUN=P4H_t4h ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t4h_rec $(last P4H_t4h) P4Ht4h
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2B ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t2B_rec $(last P4H_t2B) P4Ht2
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cA ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t3cA_rec $(last P4H_t3cA) P4Ht3c
D=$(ls -d $G/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S1200s2 SEED=2 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') mon11 끝"
