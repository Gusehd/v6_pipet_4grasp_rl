#!/bin/bash
# P4G_a_S 영상 + 배포 묶음 (12-10 06:45)
cd ~/rl_project/v6_pipet_regrasp_rl
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
RUN=P4G_a_S; D=logs/rsl_rl/grasp3_press/2026-12-10_05-10-25_P4G_a_S; L=logs/p4
NPZ=$D/p4_traj_1024_$RUN.npz; mkdir -p $D/video
for K in succ fail; do
  for t in 1 2; do
    timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $RUN --out $D/video/${RUN}_$K.mp4 > $L/render_${RUN}_$K.log 2>&1 < /dev/null
    [ -f $D/video/${RUN}_$K.mp4 ] && break
  done
  grep -a "\[render\] env\|저장" $L/render_${RUN}_$K.log
done
OUT=$D/bundle
for t in 1 2; do
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/export_deploy_bundle.py --headless --task Pipet-Grasp4Press-P4G-Direct-v0 --policy $D/exported/policy.pt --out $OUT --check > $L/bundle_$RUN.log 2>&1 < /dev/null
  grep -aq "Traceback" $L/bundle_$RUN.log || break
done
tail -25 $L/bundle_$RUN.log | grep -v crashreporter
echo "$(date +%H:%M) 모두 끝"
