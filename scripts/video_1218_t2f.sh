#!/bin/bash
# 12-18 P4H_t2f 7600 영상 (성공·실패), 궤적은 RECORD_POSE 평가 512
cd /home/wr/rl_project/v6_pipet_regrasp_rl
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
for t in 1 2; do RECORD_POSE=1 EVAL_TAG=P4H_t2f7600_rec timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht2-Direct-v0 --agent rsl_rl_rma_cfg_entry_point --checkpoint logs/rsl_rl/grasp3_press/2026-12-18_06-43-40_P4H_t2f/model_7600.pt --num_envs 512 > logs/p4/eval_P4H_t2f7600_rec.log 2>&1 < /dev/null; grep -aq "^성공" logs/p4/eval_P4H_t2f7600_rec.log && break; done
N=$(ls logs/rsl_rl/grasp3_press/2026-12-18_06-43-40_P4H_t2f/p4_traj_*P4H_t2f7600_rec*.npz | tail -1); echo "traj $N"
for K in succ fail; do
  for t in 1 2; do timeout 1200 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $N --kind $K --title "P4H_t2f 7600 (10mm 20mm 15deg)" --out logs/rsl_rl/grasp3_press/2026-12-18_06-43-40_P4H_t2f/video/P4H_t2f7600_$K.mp4 > logs/p4/render_t2f7600_$K.log 2>&1 < /dev/null; [ -f logs/rsl_rl/grasp3_press/2026-12-18_06-43-40_P4H_t2f/video/P4H_t2f7600_$K.mp4 ] && break; done
done
echo "$(date +%H:%M) 영상 끝: $(ls logs/rsl_rl/grasp3_press/2026-12-18_06-43-40_P4H_t2f/video)"
