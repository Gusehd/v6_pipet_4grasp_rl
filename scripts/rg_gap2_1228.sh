#!/bin/bash
# 12-28: 실제 손의 차이를 하나씩 sim 에 넣고 RGSd 를 닫힌 루프로 돌려 발열이 실기처럼 오르는지 본다 (3 개씩 동시에)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
C=$(ls -v logs/rsl_rl/regrasp/*_RGSd/model_*.pt | tail -1); L=logs/rg
run() { local n=$1 h=$2; shift 2; HAND_ACT_SET="$h" timeout 420 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --agent rsl_rl_rma_adapt_cfg_entry_point --traj 64 --out $L/gap_$n.npz "$@" > $L/gap_$n.log 2>&1 < /dev/null
  echo "$n | $(grep -a 'rgeval. 연결 성공' $L/gap_$n.log | cut -c10-60) | $(grep -a '정책 끝 자세' $L/gap_$n.log | sed 's/.*열 H/열 H/')"; }
# 둘째 묶음: 모터 안쪽 마찰 (기본 0.0186 N·m), 더 느린 손. kp06 은 저장본의 dr_hand_kp 가 덮어써 무효였다
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 3; done
run jf05 "friction=0.05" & run jf10 "friction=0.10" & run jf10slow "friction=0.10,damping=0.16" & wait
