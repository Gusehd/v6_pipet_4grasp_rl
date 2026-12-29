#!/bin/bash
# 12-29: 실제로 밀어서 만든 시작 (snap_push_1229.pt) 에서 규칙·정책 비교, 밀린 정도별로 나눔
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1 RECORD_POSE=1
R=$PWD/logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2
r(){ for t in 1 2; do ZERO_ACTION=$1 EVAL_TAG=push_$2 timeout 700 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Ht3c-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $R/model_599.pt --num_envs 1024 env.h2_snapshot=$PWD/logs/p4/snap_push_1229.pt > logs/p4/eval_push_$2.log 2>&1 < /dev/null; grep -aq "^성공" logs/p4/eval_push_$2.log && break; done; }
r 1 rule & sleep 20; r 0 pol & wait
python - $R <<'P'
import numpy as np, torch, sys
S = torch.load("logs/p4/snap_push_1229.pt", weights_only=False); mv = (S["shift_ax"]**2 + S["shift_side"]**2).sqrt().numpy(); tl = S["tilt_deg"].numpy(); jp = S["joint_pos"].numpy()
for n in ("rule", "pol"):
    d = np.load(f"{sys.argv[1]}/p4_traj_1024_push_{n}.npz"); p1 = np.linalg.norm(d["p"][1] - d["tp"], axis=-1) * 1e3
    tp = S["inhand_p"].numpy(); q = d["tp"]; D2 = ((q[:, None] - tp[None]) ** 2).sum(-1); i = D2.argmin(1); print(n, "저장본 짝 맞추기 오차 최대 mm %.3f | 첫 0.05 s 이동 중앙 %.1f, 90%% %.1f mm" % (1e3 * np.sqrt(D2.min(1).max()), np.median(p1), np.percentile(p1, 90)))
    b = np.nanmax(d["btn"] / float(d["pressed_m"]), 0); ok = b >= 1; F = np.where(d["k"] > int(d["n_policy"]), np.nan_to_num(d["ff"])[..., 0], 0).max(0)
    print("  전체 눌림 %.1f %%" % (100 * ok.mean()))
    for nm, x, bs in (("이동 mm", mv[i], (0, 3, 6, 10, 15, 99)), ("기울기 deg", tl[i], (0, 3, 6, 10, 15, 99))):
        print("  %s:" % nm, " | ".join("%d-%d: %.0f %% (%d), 엄지 안 닿음 %.0f %%" % (a, c, 100 * ok[m].mean(), m.sum(), 100 * (F[m] < .5).mean()) for a, c in zip(bs, bs[1:]) if (m := (x >= a) & (x < c)).any()))
P
