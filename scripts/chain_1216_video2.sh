#!/bin/bash
# 12-16 10:20 리포트용 추가 영상: 규칙 외란 없음 (실기와 같은 조건) 성공·실패
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
while [ -n "$(pgrep -f 'scripts/chain_1216_video.sh')" ]; do sleep 10; done
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; RD=logs/rsl_rl/grasp3_press/2026-12-15_22-35-35_P4H_r2s
for K in succ fail; do
  timeout 1800 $IS -p scripts/p4_render.py --headless --npz $RD/p4_traj_1024_rule_R2S_noDist.npz --kind $K --title "규칙 (새 시작, 외란 없음)" --out $L/video_1216/rule_R2S_noDist_$K.mp4 > $L/video_1216/rule_R2S_noDist_$K.log 2>&1 < /dev/null
  echo "$(date +%H:%M) 영상 rule_R2S_noDist_$K: $(grep -a '^\[render\] env' $L/video_1216/rule_R2S_noDist_$K.log | head -1)"
done
