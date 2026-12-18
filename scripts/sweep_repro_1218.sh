#!/bin/bash
# 12-18: 시작 상태 재현성 (못 누름 34 개 / 잘 눌린 16 개, 각 32 번, 정책 엄지 그대로)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SRC=logs/rsl_rl/grasp3_press/2026-12-17_12-11-19_P4H_r/eval_1024_P4H_r7350_R15.npz; CK=logs/rsl_rl/grasp3_press/2026-12-17_12-11-19_P4H_r/model_7350.pt
for g in unpressed pressed16; do
  C=""; [ $g = pressed16 ] && C=pressed16
  SWEEP_CASES=$C SWEEP_SRC=$SRC SWEEP_R=0.3 SWEEP_PER=32 SWEEP_CTRL=32 SWEEP_OUT=logs/p4/sweep_repro_$g.npz timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/thumb_sweep_1218.py --headless \
    --task Pipet-Grasp4Press-P4Hs0R15-Direct-v0 --agent rsl_rl_rma_cfg_entry_point --checkpoint $CK --num_envs 512 > logs/p4/sweep_repro_$g.log 2>&1 < /dev/null
  grep -a "고정 확인\|Traceback" logs/p4/sweep_repro_$g.log | head -2
  ~/env_isaaclab/bin/python - $g <<'PY'
import numpy as np, sys
g=sys.argv[1]; d=np.load(f'logs/p4/sweep_repro_{g}.npz'); p=(d['btn']>=10)&(d['fail']==0)
cs=np.unique(d['case']); fr=np.array([1-p[d['case']==c].mean() for c in cs])
print(f"== {g}: {len(cs)} 상태 x 32 | 못 누름 평균 {fr.mean()*100:.1f} % | 상태별 못 누름 비율 분포 0: {np.sum(fr==0)}, (0,0.25]: {np.sum((fr>0)&(fr<=0.25))}, (0.25,0.75]: {np.sum((fr>0.25)&(fr<=0.75))}, >0.75: {np.sum(fr>0.75)}")
print("   상태별:", np.round(fr,2).tolist())
PY
done
