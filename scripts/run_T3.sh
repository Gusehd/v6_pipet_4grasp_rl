#!/bin/bash
# RMA / HORA 1 단계 teacher (2026-11-20): R2 보상, 성공 10 mm 1 초, 작은 랜덤화, ${NUM_ENVS:-4096} env x 1000 회 (8192 는 RAM 30 GB 에서 OOM, 2026-11-20), wandb curieuxjy/pipet_rl (online).
#   nohup setsid bash scripts/run_T3.sh > logs/run_T3.log 2>&1 &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
# wandb: online, 프로젝트 pipet_rl (2026-11-20 사용자)
export OMNI_KIT_ACCEPT_EULA=YES WANDB_USERNAME=${WANDB_USERNAME:-curieuxjy} WANDB_MODE=online
set -f
# 추가 인자는 EXTRA 로 (예: EXTRA="env.use_current_limit=False"). 다른 task / 이름으로: TASK=Pipet-Grasp3Press-R2-PolicyClick-Direct-v0 RUN=T4_teacher_rma_policyclick bash scripts/run_T3.sh
TASK=${TASK:-Pipet-Grasp3Press-R2-Direct-v0}; RUN=${RUN:-T3_teacher_rma}; ITERS=${ITERS:-1000}
SMALL="env.dr_pos_xy_m=0.005 env.dr_pos_z_m=0.003 env.dr_yaw_deg=5 env.dr_btn_k=[0.7,1.4] env.dr_hand_kp=[0.9,1.1] env.dr_current=[0.9,1.1]"
# 넓은 랜덤화: DR 환경변수로 바꿔 넣는다 (DR="env.dr_pos_xy_m=0.015 env.dr_pos_z_m=0.005 env.dr_yaw_deg=10 env.dr_btn_k=[0.5,2.0] env.dr_hand_kp=[0.8,1.25] env.dr_current=[0.8,1.2]")
# Kit 시작 충돌 (omni.kit.telemetry 가 fork 하는 순간 openblas 스레드 종료와 겹침, 2026-11-21~22 여러 번) -> BLAS 스레드 1 개, 재시도 6 번
export OPENBLAS_NUM_THREADS=1
for t in 1 2 3 4 5 6; do                                       # Kit 이 기동 직후 가끔 죽는다 (원인 미상) -> 다시
  ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --task $TASK --headless \
    --agent ${AGENT:-rsl_rl_rma_cfg_entry_point} --num_envs ${NUM_ENVS:-4096} --max_iterations $ITERS --run_name $RUN \
    --logger wandb --log_project_name ${WANDB_PROJECT:-pipet_rl} ${DR:-$SMALL} $EXTRA > logs/train_$RUN.log 2>&1
  grep -q "Learning iteration" logs/train_$RUN.log && { echo "끝 (시도 $t)"; exit 0; }
  echo "시작 실패 (시도 $t)"; rm -rf logs/rsl_rl/grasp3_press/*_$RUN; sleep 20
done
exit 1
