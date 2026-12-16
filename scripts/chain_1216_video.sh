#!/bin/bash
# 12-16 10:10 리포트용: 규칙 (P4Hrr task, 행동 0 = 엄지 규칙 push_tip, 나머지 규칙 쥐기) 을 같은 평가 지표로 + 실기 후보 영상
# (P4H_rr 학습과 GPU 를 같이 씀: 평가 1024 env 2 번 + 영상 렌더 몇 개, 사용자 요청)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; G=logs/rsl_rl/grasp3_press
RD=$G/2026-12-15_22-35-35_P4H_r2s; C=$RD/model_6649.pt
for TAG in rule_R2S rule_R2S_noDist; do
  X=""; [ $TAG = rule_R2S_noDist ] && X="env.h3_force_n=0.0 env.h3_torque_nm=0.0 env.h3_on_prob=0.0"
  EVAL_TAG=$TAG RECORD_POSE=1 ZERO_ACTION=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hrr-Direct-v0 --agent rsl_rl_rma_cfg_entry_point --checkpoint $C --num_envs 1024 $X > $L/eval_$TAG.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 규칙 $TAG"; grep -a "^== 지표\|실패 원인\|^딸깍 진단" $L/eval_$TAG.log; grep -a Traceback -A5 $L/eval_$TAG.log | head -8
done
mkdir -p $L/video_1216
r() { timeout 1800 $IS -p scripts/p4_render.py --headless --npz $1 --kind $2 --title "$3" --out $L/video_1216/$4.mp4 > $L/video_1216/$4.log 2>&1 < /dev/null; echo "$(date +%H:%M) 영상 $4: $(grep -a '^\[render\] env' $L/video_1216/$4.log | head -1)"; grep -a Traceback -A3 $L/video_1216/$4.log | head -4; }
r $RD/p4_traj_1024_rule_R2S.npz succ "규칙 (새 시작, 외란 2N)" rule_R2S_succ
r $RD/p4_traj_1024_rule_R2S.npz fail "규칙 (새 시작, 외란 2N)" rule_R2S_fail
r $G/2026-12-13_07-04-10_P4H_d2_S/p4_traj_1024_P4H_d2_S_onR2S.npz fail "P4H_d2_S (새 시작)" d2S_R2S_fail
r $G/2026-12-13_07-04-10_P4H_d2_S/p4_traj_1024_P4H_d2_S.npz fail "P4H_d2_S (옛 시작)" d2S_old_fail
echo "$(date +%H:%M) 끝"
