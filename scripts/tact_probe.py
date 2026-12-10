"""촉각 18 채널의 피펫 접촉점·힘 방향을 센서 body 좌표로 기록한다 (보수적 촉각 모델 설계용, 2026-12-07).

정책 (checkpoint) 을 한 에피소드 돌리며 매 step: 접촉점 (피펫 필터 접촉의 평균 위치), 법선 힘 벡터를 센서 body 좌표로.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/tact_probe.py --headless --task Pipet-Regrasp-G1All-Direct-v0 \
        --num_envs 512 --checkpoint <model.pt> --out logs/regrasp/tact_probe_B.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Regrasp-G1All-Direct-v0")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--tact_model", default="net", help="net / conservative (정책 관측 촉각)")
parser.add_argument("--r_frac", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402
import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.scene_cfg import TACTILE18  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    txt = open(os.path.join(os.path.dirname(args.checkpoint), "params", "env.yaml"), encoding="utf-8").read()
    for k in ("delta_max_rad", "g_range_rad", "g_s", "g_hold_s", "g_tol_mm", "g_tol_deg", "action_ema"):
        setattr(cfg, k, float(re.search(r"^%s: ([-\d.eE]+)$" % k, txt, re.M).group(1)))
    cfg.tactile_model, cfg.tact_r_frac = args.tact_model, args.r_frac
    for b in TACTILE18:
        s = getattr(cfg.scene, "pc_" + b)
        s.track_contact_points, s.track_pose, s.max_contact_data_count_per_prim = True, True, 32
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    u = env.unwrapped
    ac = load_cfg_from_registry(args.task, "rsl_rl_rma_cfg_entry_point")
    runner = OnPolicyRunner(env, ac.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    sens = [u.scene["pc_" + b] for b in TACTILE18]
    rec = {k: [] for k in ("p", "f", "fn", "tact")}
    u.cfg.g_eval_r_mm = 5.0
    u.set_eval(True)
    with torch.inference_mode():
        obs, _ = env.reset()
        for _ in range(u.n_short - 1):
            obs, *_ = env.step(policy(obs))
            P, Fv = [], []
            for s in sens:
                d = s.data
                fm = d.force_matrix_w.torch[:, 0]                        # (N, M, 3)
                cp = d.contact_pos_w.torch[:, 0]                         # (N, M, 3), 접촉 없으면 nan
                w = fm.norm(dim=-1)                                      # (N, M)
                cp = torch.nan_to_num(cp, nan=0.0)
                ws = w.sum(-1, keepdim=True)
                pw = (cp * w[..., None]).sum(1) / ws.clamp(min=1e-9)     # 힘 가중 평균 접촉점 (world)
                pw = torch.where(ws > 1e-6, pw, torch.full_like(pw, float("nan")))
                bp, bq = d.pos_w.torch[:, 0], d.quat_w.torch[:, 0]
                P.append(quat_apply_inverse(bq, pw - bp))
                Fv.append(quat_apply_inverse(bq, fm.sum(1)))
            rec["p"].append(torch.stack(P, 1).cpu().numpy())
            rec["f"].append(torch.stack(Fv, 1).cpu().numpy())
            rec["fn"].append(u.tact_ema.cpu().numpy())
            rec["tact"].append((u.tact_ema > u.tactile_thr).float().cpu().numpy())
    np.savez(args.out, **{k: np.stack(v).astype(np.float32) for k, v in rec.items()}, names=np.array(TACTILE18), thr=u.tactile_thr.cpu().numpy())
    print("[probe] 저장", args.out, {k: np.stack(v).shape for k, v in rec.items()})
    env.close()


if __name__ == "__main__":
    main()
    app.close()
