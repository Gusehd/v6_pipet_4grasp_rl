#!/bin/bash
# 12-17 22:50 (사용자 "추천쪽으로"): P4H_s0 대조군 끝나면
#  1) P4H_r 7350 을 15 mm·12° 판정 (P4Hs0R15) 으로 1024 env 평가 + 궤적 (못 누름 깊이 분석용)
#  2) P4H_s0T3 teacher: 엄지 보정 ± 0.3 rad (시작 = P4H_T3_init, 엄지 출력 0.5 배) 400 회, 50 회마다 별도 평가 (9 mm·8°)
#  3) 마지막 checkpoint 를 15·12 로도 1024 env 평가
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
L=logs/p4; G=logs/rsl_rl/grasp3_press
until grep -aq "체인 끝" $L/chain_1217_P4Hs0.log; do sleep 30; done
echo "$(date +%H:%M) s0 체인 끝 확인 -> 7350 을 15·12 로 평가"
EVAL_TAG=P4H_r7350_R15 RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hs0R15-Direct-v0 \
  --agent rsl_rl_rma_cfg_entry_point --checkpoint $G/2026-12-17_12-11-19_P4H_r/model_7350.pt --num_envs 1024 > $L/eval_P4H_r7350_R15.log 2>&1 < /dev/null
echo "$(date +%H:%M) 7350 15·12: $(grep -a '^성공' $L/eval_P4H_r7350_R15.log | cut -c1-60) | $(grep -a '버튼 실제' $L/eval_P4H_r7350_R15.log | sed 's/.*도달/도달/')"
sed -e 's/^T=Pipet-Grasp4Press-P4Hs0-Direct-v0; RUN=P4H_s0; NE=6144; ITERS=200;/T=Pipet-Grasp4Press-P4Hs0T3-Direct-v0; RUN=P4H_s0T3; NE=6144; ITERS=400;/' \
    -e 's#^CLI=.*#CLI="--resume --load_run P4H_T3_init --checkpoint model_7350.pt"#' \
    -e '2,3c\# 자동 생성 (scripts/chain_1217_T3.sh): P4H_s0T3, 엄지 보정 ± 0.3 rad.' scripts/chain_1217_P4Hs0.sh > scripts/chain_1217_P4Hs0T3.sh
bash scripts/chain_1217_P4Hs0T3.sh
D=$(ls -d $G/*_P4H_s0T3 | tail -1); CL=$(ls -v $D/model_*.pt | tail -1)
EVAL_TAG=P4H_s0T3_R15 RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hs0T3R15-Direct-v0 \
  --agent rsl_rl_rma_cfg_entry_point --checkpoint $CL --num_envs 1024 > $L/eval_P4H_s0T3_R15.log 2>&1 < /dev/null
echo "$(date +%H:%M) T3 $(basename $CL) 15·12: $(grep -a '^성공' $L/eval_P4H_s0T3_R15.log | cut -c1-60) | $(grep -a '버튼 실제' $L/eval_P4H_s0T3_R15.log | sed 's/.*도달/도달/')"
echo "$(date +%H:%M) T3 체인 모두 끝"
