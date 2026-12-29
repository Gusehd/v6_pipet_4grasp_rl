#!/bin/bash
# 12-28: 시작을 15 초씩 띄워서 (같이 켜면 시작 단계에서 서로 멈춘다) 대기 2.0/1.0 초 평가 + 모터 마찰 시험. 180 초 안에 안 뜨면 죽이고 한 번 더
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
I=~/IsaacLab_3.0.0/isaaclab.sh; CP=logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/model_599.pt; CR=$(ls -v logs/rsl_rl/regrasp/*_RGSd/model_*.pt | tail -1)
W() { INDEX_RULE=1 WAIT_SKIP=$2 EVAL_TAG=wait_$1 timeout 400 $I -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $CP --num_envs 1024 > logs/p4/eval_wait_$1.log 2>&1 < /dev/null
  echo "$(date +%H:%M) 대기 $1 | $(grep -a '^성공' logs/p4/eval_wait_$1.log | cut -c1-14) | $(grep -aE '^(hold_s|heat) ' logs/p4/eval_wait_$1.log | cut -c1-40 | tr '\n' ' ')"; }
R() { HAND_ACT_SET="$2" timeout 400 $I -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $CR --agent rsl_rl_rma_adapt_cfg_entry_point --traj 64 --out logs/rg/gap_$1.npz > logs/rg/gap_$1.log 2>&1 < /dev/null
  echo "$(date +%H:%M) $1 | $(grep -a 'rgeval. 연결 성공' logs/rg/gap_$1.log | cut -c10-60) | $(grep -a '정책 끝 자세' logs/rg/gap_$1.log | sed 's/.*열 H/열 H/')"; }
W 2.0 40,0 & sleep 15; W 1.0 20,20 & sleep 15; R jf10 "friction=0.10" & sleep 15; R jf10slow "friction=0.10,damping=0.16" & wait
