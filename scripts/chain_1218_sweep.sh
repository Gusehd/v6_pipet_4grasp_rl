#!/bin/bash
# 12-18 새벽: T3 체인이 끝나면 (GPU 혼자 쓸 때)
#  1) 빠진 T3 별도 평가 다시 (메모리 부족으로 빠진 것)
#  2) 엄지 전수 탐색: 재현 실험에서 32 번 중 75 % 넘게 못 누른 27 개 상태 x 엄지 4 관절 고정 보정 무작위 512 개 x 범위 ±0.3 / ±0.6 rad (±17° / ±34°)
#  3) 7350 15·12 영상 (성공·실패)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
L=logs/p4; G=logs/rsl_rl/grasp3_press
until grep -aq "T3 체인 모두 끝" $L/chain_1217_T3.log; do sleep 30; done
echo "$(date +%H:%M) T3 체인 끝 확인"
D=$(ls -d $G/*_P4H_s0T3 | tail -1)
for f in $(ls -v $D/model_*.pt); do it=$(basename $f .pt | sed 's/model_//'); lg=$L/evalw_P4H_s0T3_$it.log
  [ $(( (it - 7350) % 50 )) -eq 0 ] || continue
  if [ ! -f $lg ] || ! grep -aq "^성공" $lg; then
    EVAL_TAG=P4H_s0T3_w$it timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hs0T3-Direct-v0 \
      --agent rsl_rl_rma_cfg_entry_point --checkpoint $f --num_envs 512 > $lg 2>&1 < /dev/null
    echo "== $(date +%H:%M) P4H_s0T3 model_$it (다시) | $(grep -a '^성공' $lg | cut -c1-12) | $(grep -a '버튼 실제' $lg | sed 's/.*도달/도달/')"
  fi
done
SRC=$G/2026-12-17_12-11-19_P4H_r/eval_1024_P4H_r7350_R15.npz; CK=$G/2026-12-17_12-11-19_P4H_r/model_7350.pt
SWEEP_CASES=$L/sweep_bad27.npy SWEEP_SRC=$SRC SWEEP_R=0.3,0.6 SWEEP_PER=512 SWEEP_CTRL=8 SWEEP_OUT=$L/sweep_thumb_bad27.npz timeout 7200 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/thumb_sweep_1218.py --headless \
  --task Pipet-Grasp4Press-P4Hs0R15-Direct-v0 --agent rsl_rl_rma_cfg_entry_point --checkpoint $CK --num_envs 4096 > $L/sweep_thumb_bad27.log 2>&1 < /dev/null
echo "$(date +%H:%M) 엄지 전수 탐색 끝 ($(grep -a -c 'PhysX error' $L/sweep_thumb_bad27.log) PhysX 오류)"
~/env_isaaclab/bin/python - <<'PY'
import json
s=json.load(open('logs/p4/sweep_thumb_bad27.json'))
a=[r for r in s if (r.get('press_frac_R0.3') or 0)>0]; b=[r for r in s if not (r.get('press_frac_R0.3') or 0)>0 and (r.get('press_frac_R0.6') or 0)>0]
c=[r for r in s if not (r.get('press_frac_R0.3') or 0)>0 and not (r.get('press_frac_R0.6') or 0)>0]
print(f"== 엄지 전수 탐색 ({len(s)} 상태): ±17° 안에서 눌림 {len(a)} | ±34° 에서만 눌림 {len(b)} | 어디서도 안 눌림 {len(c)}")
for r in s: print("   ", r)
PY
for K in succ fail; do
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $G/2026-12-17_12-11-19_P4H_r/p4_traj_1024_P4H_r7350_R15.npz --kind $K --title "P4H_r 7350 (15mm·12°)" \
    --out $G/2026-12-17_12-11-19_P4H_r/video/P4H_r7350_R15_$K.mp4 > $L/render_7350_R15_$K.log 2>&1 < /dev/null
done
echo "$(date +%H:%M) 영상: $(ls $G/2026-12-17_12-11-19_P4H_r/video/ | grep R15 | tr '\n' ' ')"
echo "$(date +%H:%M) sweep 체인 끝"
