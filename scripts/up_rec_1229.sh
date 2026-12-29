#!/bin/bash
# 12-29: 3, 6 mm 밀린 저장본이 시작하자마자 튀는지 (손가락과 겹친 상태인지) 확인. 하나씩
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1 RECORD_POSE=1 ZERO_ACTION=1
R=$PWD/logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2
for d in 3 6; do EVAL_TAG=rec_up${d}_rule timeout 700 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $R/model_599.pt --num_envs 256 env.h2_snapshot=$PWD/logs/p4/snap_up${d}_1228.pt > logs/p4/eval_rec_up${d}_rule.log 2>&1 < /dev/null; done
python - <<'P'
import numpy as np
D="logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2/p4_traj_"
for n in ("1024_S600s2_idxrule","256_rec_up3_rule","256_rec_up6_rule","256_rec_up10_rule"):
    d=np.load(D+n+".npz"); p=np.linalg.norm(d["p"]-d["tp"][None],axis=-1)*1e3
    print(n,"첫 0.05 s 이동 mm 10/50/90 %",np.round(np.nanpercentile(p[1],[10,50,90]),1),"0.25 s",np.round(np.nanpercentile(p[5],[10,50,90]),1),"| 0.25 s 안에 20 mm 넘게 %.0f %%"%(100*(p[5]>20).mean()))
P
