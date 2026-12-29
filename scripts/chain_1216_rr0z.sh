#!/bin/bash
# 12-16 13:2x: P4H_rr0 (P4H_r2s model_6649 에서 이어 학습) 이 규칙보다 나빠서 (0.5 % vs 28.2 %) 다시.
# 바꾼 것 하나 = 시작점: P4H_rr0 model_7148 의 actor 마지막 층 0, std 0.2 (logs/.../P4H_rr0z0) -> 처음 행동 = 규칙.
# 0) 시작점 확인 평가 (예측: 규칙과 같게 ~28 %) 1) teacher 500 2) student 300 3) 묶음 P4H_rr0z_S
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=Pipet-Grasp4Press-P4Hrr0-Direct-v0
EVAL_TAG=P4H_rr0z0 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
  --checkpoint logs/rsl_rl/grasp3_press/2026-12-16_13-20-00_P4H_rr0z0/model_7148.pt --num_envs 512 > logs/p4/eval_P4H_rr0z0.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 시작점 (출력 0)"; grep -a "^== 지표\|^성공\|^버튼 실제" logs/p4/eval_P4H_rr0z0.log
T=$T RUN=P4H_rr0z ITERS=500 T_DEADLINE=15:45 S_DEADLINE=18:45 \
CLI="--resume --load_run 2026-12-16_13-20-00_P4H_rr0z0 --checkpoint model_7148.pt" bash scripts/chain_1215_r2s_train.sh
