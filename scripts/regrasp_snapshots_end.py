"""skill 2 시작 상태 (2026-12-07): skill 1 정책으로 재파지 (g_s) -> 규칙으로 엄지·검지 떼기 (g_release_s) -> 대기 (g_settle_s) 끝 상태를 저장한다.

env_hold3 (task Pipet-Hold3-S1-Direct-v0) 가 읽는다. 학습용 저장본 (85 %) 에서, 목표 반경 --r_mm 으로 돌린다. 실패 안 하고, 피펫이 손 안에 있고,
기울기 < 15 deg 인 것만 남긴다 (재파지 정확도는 따지지 않는다: skill 2 는 그 자세를 지키기만 한다).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_snapshots_end.py --headless --task Pipet-Regrasp-G1All-Direct-v0 \
        --checkpoint <skill 1 model.pt> --num_envs 2048 --rounds 2 --out logs/regrasp/snap_hold3.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Regrasp-G1All-Direct-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--r_mm", type=float, default=5.0)
parser.add_argument("--release_s", type=float, default=1.0)
parser.add_argument("--settle_s", type=float, default=1.0)
parser.add_argument("--out", default="logs/regrasp/snap_hold3.pt")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402
import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.click import pipette_in_palm, quat_apply  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    txt = open(os.path.join(os.path.dirname(args.checkpoint), "params", "env.yaml"), encoding="utf-8").read()
    for k in ("delta_max_rad", "g_range_rad", "g_s", "g_hold_s", "g_tol_mm", "g_tol_deg", "action_ema"):
        setattr(cfg, k, float(re.search(r"^%s: ([-\d.eE]+)$" % k, txt, re.M).group(1)))
    cfg.g_release_s, cfg.g_settle_s = args.release_s, args.settle_s
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    u = env.unwrapped
    ac = load_cfg_from_registry(args.task, "rsl_rl_rma_cfg_entry_point")
    runner = OnPolicyRunner(env, ac.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    N, dev = u.num_envs, u.device
    u.cfg.g_eval_r_mm = args.r_mm
    u.eval_mode = True                                                   # 고정 반경, 하지만 학습용 저장본에서 (set_eval 은 평가용 저장본으로 바꾼다)
    out, K = {}, None
    with torch.inference_mode():
        for r in range(args.rounds):
            obs, _ = env.reset()
            dead = torch.zeros(N, dtype=torch.bool, device=dev)
            for _ in range(u.n_total - 1):
                obs, *_ = env.step(policy(obs))
                dead |= u.failed
            K = int(u.episode_length_buf[~dead][0])                     # 실패해서 다시 시작한 env 는 시각이 다르다 (어차피 뺀다)
            assert bool((u.episode_length_buf[~dead] == K).all())
            org = u.scene.env_origins
            noz, nq = u.nozzle_in_base()
            d = {"joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch, "joint_tgt": u.robot.data.joint_pos_target.torch,
                 "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_vel": u.pip.data.root_vel_w.torch, "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
                 "tau_obs": obs["policy"][:, 60:80], "tact_obs": obs["policy"][:, 80:80 + u.n_tact], "noz": noz,
                 "tilt_deg": torch.rad2deg(torch.acos(quat_apply(nq, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3))[:, 2].clamp(-1, 1))),
                 "palm_d": pipette_in_palm(u)[0].norm(dim=-1), "ff": u.finger_force(), "dead": dead, "g_e": u.g_e, "g_th": u.g_th}
            d.update({k: getattr(u, k) for k in SNAP_BUF})
            d.update({"dr_" + k: v for k, v in u.dr.items()})
            for k, v in d.items():
                out.setdefault(k, []).append(v.detach().clone().cpu())
            print("[snap_end] 바퀴 %d 끝, 시각 step %d, 실패 %d" % (r, K, int(dead.sum())), flush=True)
    s = {k: torch.cat(v, 0) for k, v in out.items()}
    ok = ~s["dead"] & (s["palm_d"] < 0.2) & (s["tilt_deg"] < 15) & (s["pip_root_vel"][:, :3].norm(dim=-1) < 0.05)
    ids = ok.nonzero().squeeze(-1)
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))]
    res = {k: v[ids] for k, v in s.items()}
    q = lambda x: [round(float(x.quantile(p)), 2) for p in (0.1, 0.5, 0.9)]           # noqa: E731
    print("[snap_end] 남긴 것 %d / %d. 떼고 난 뒤 노즐-목표 p10/50/90 %s mm, 기울기 %s deg, 손가락 힘 중앙 %s N" % (
        len(ids), len(ok), q(res["g_e"]), q(res["tilt_deg"]), [round(float(x), 2) for x in res["ff"].median(0).values]))
    res.update(k=K, center=u.center.cpu())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(res, args.out)
    print("[snap_end] 저장", args.out)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
