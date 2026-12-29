#!/bin/bash
# 12-21 11:45 사용자: 같은 학습 구조에서 차이 하나씩 - (A) 지금 3지 판정 (B) 원칙: 손가락 수 강제 없음 (C) 4지: 검지 받침/걸이. 출발 모두 t3cs2 7999, 400 회.
#  t4i (C-lite, 검지 힘 보상, 위치 무관) teacher 는 mon9 에서 이미 도는 중 -> 끝나기 기다림
#  (B) P4Ht2 (판정 접촉 0, 보상 같음)  (A+) P4Ht3c 그대로 400 회 더 (학습 길이 대조군: 길이만으로 열이 준다는 12-19 결과 때문)
#  각 1024 기록 평가. student 는 결과 보고 고름. 마지막 대기용: S1200 seed 2
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon10 시작 (t4i teacher 기다림)"
while kill -0 1498341 2>/dev/null; do sleep 60; done
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
ev() { local D=$(ls -d $G/*_$1 | tail -1); local CK=$(ls -v $D/model_*.pt | tail -1); local it=$(basename $CK .pt | sed 's/model_//')
  EVAL_TAG=$1${it}_rec RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
    --checkpoint $CK --num_envs 1024 > logs/p4/eval1024_$1${it}_rec.log 2>&1 < /dev/null
  echo "$(date '+%a %H:%M') $1 $it (P4Ht3c 판정) 1024: $(grep -a '^성공' logs/p4/eval1024_$1${it}_rec.log | cut -c1-14)"; }
ev P4H_t4i
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2B ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t2B
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cA ITERS=400 LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t3cA
D=$(ls -d $G/*_P4H_t3cs2 | tail -1)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cs2 S_RUN=P4H_t3cs27999_S1200s2 SEED=2 NE=6144 S_ITERS=1200 D=$D C=$D/model_7999.pt S_DEADLINE=$(date -d "+10 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') mon10 끝"
