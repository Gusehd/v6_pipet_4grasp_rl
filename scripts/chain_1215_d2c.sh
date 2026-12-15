#!/bin/bash
# 12-15 (사용자: 17 시 실기 전까지 계속 학습). 대조군 P4H_d2c (P4H_d2 보상 그대로 +2000 회) 끝나면:
# 1) teacher 평가 (P4H_e teacher model_8049 70.1 % 와 같은 회차) 2) 영상 3) student 300 + 평가 + 묶음
#  질문: P4H_e 의 teacher 상승 (62.8->70.1) 과 student 붕괴 (25.7) 는 보상 변경 탓인가, teacher 를 오래 학습한 탓인가
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; T=Pipet-Grasp4Press-P4Hd2-Direct-v0; RUN=P4H_d2c; S_RUN=P4H_d2c_S
while pgrep -f "run_name P4H_d2c" >/dev/null; do sleep 30; done
D=$(ls -d logs/rsl_rl/grasp3_press/*_$RUN | tail -1); C=$(ls -v $D/model_*.pt | tail -1)
echo "$(date +%H:%M) teacher 끝: $C"
EVAL_TAG=$RUN RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --checkpoint $C --num_envs 1024 > $L/eval_$RUN.log 2>&1 < /dev/null
echo "== teacher $RUN"; grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_$RUN.log
NPZ=$(ls $D/p4_traj_*_$RUN.npz 2>/dev/null | tail -1); mkdir -p $D/video
for K in succ fail; do [ -n "$NPZ" ] || break
  timeout 1800 $IS -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $RUN --out $D/video/${RUN}_$K.mp4 > $L/render_${RUN}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_${RUN}_$K.log; done
timeout 10800 $IS -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 4096 --max_iterations 300 --run_name $S_RUN --logger tensorboard --load_run $(basename $D) --checkpoint $(basename $C) > $L/train_$S_RUN.log 2>&1 < /dev/null
SD=$(ls -d logs/rsl_rl/grasp3_press/*_$S_RUN | tail -1); SC=$(ls -v $SD/model_*.pt | tail -1)
echo "$(date +%H:%M) student 끝: $SC"
EVAL_TAG=$S_RUN RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_$S_RUN.log 2>&1 < /dev/null
echo "== student $S_RUN"; grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_$S_RUN.log
[ -f $SD/exported/policy.pt ] && timeout 1800 $IS -p scripts/export_deploy_bundle.py --headless --task $T --policy $SD/exported/policy.pt --out deploy/bundles/$S_RUN --check > $L/bundle_$S_RUN.log 2>&1 < /dev/null && tail -2 $L/bundle_$S_RUN.log
echo "$(date +%H:%M) 체인 모두 끝"
