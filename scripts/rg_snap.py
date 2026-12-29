"""RG 시작 상태: 거치대부터 규칙으로 집어 고리를 뗀 직후 (index_out2 끝, 8.0 s) 잘 들고 있는 env 를 저장 (2026-12-22). env_rg.RGEnv 가 읽는다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_snap.py --headless --num_envs 2048 --rounds 2 --out logs/rg/snap_rg.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--out", default="logs/rg/snap_rg.pt")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.rg_cfg import T_START  # noqa: E402


def main():
    task = "Pipet-RG0-Direct-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    u = gym.make(task, cfg=cfg).unwrapped
    K = u.k_of(T_START)
    act = torch.zeros(u.num_envs, int(u.cfg.action_space), device=u.device)
    out = {}
    with torch.inference_mode():
        for r in range(args.rounds):
            obs, _ = u.reset()
            for _ in range(K):
                obs, *_ = u.step(act)
            assert int(u.episode_length_buf[0]) == K
            org = u.scene.env_origins
            pp, pq = pipette_in_palm(u)
            d = {"joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch, "joint_tgt": u.robot.data.joint_pos_target.torch,
                 "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_vel": u.pip.data.root_vel_w.torch, "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
                 "tau_obs": obs["policy"][:, 60:80], "tact_obs": obs["policy"][:, 80:80 + u.n_tact], "palm_p": pp, "palm_q": pq, "ff": u.finger_force()}
            d.update({k: getattr(u, k) for k in SNAP_BUF})
            d.update({"dr_" + k: v for k, v in u.dr.items()})
            for k, v in d.items():
                out.setdefault(k, []).append(v.detach().clone().cpu())
            print("[rgsnap] 바퀴 %d" % r, flush=True)
    s = {k: torch.cat(v, 0) for k, v in out.items()}
    held = s["palm_p"].norm(dim=-1) < 0.2
    med = s["palm_p"][held].median(0).values
    qm = torch.linalg.eigh(torch.einsum("ni,nj->ij", s["palm_q"][held], s["palm_q"][held]))[1][:, -1]
    e, a = (s["palm_p"] - med).norm(dim=-1) * 1e3, torch.rad2deg(2 * torch.acos((s["palm_q"] @ qm).abs().clamp(max=1)))
    ok = held & (s["pip_root_vel"][:, :3].norm(dim=-1) < 0.1) & (a < 40) & (e < 40)
    ids = ok.nonzero().squeeze(-1)
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))]
    q = lambda x: [round(float(x.quantile(p)), 1) for p in (0.1, 0.5, 0.9)]           # noqa: E731
    print("[rgsnap] 들고 있음 %d, 저장 %d / %d, 어긋남 p10/50/90 %s mm %s deg, 손가락 힘 중앙 %s N" % (
        int(held.sum()), len(ids), len(ok), q(e[ids]), q(a[ids]), [round(float(x), 1) for x in s["ff"][ids].median(0).values]))
    res = {k: v[ids] for k, v in s.items()}
    res["k"] = K
    torch.save(res, args.out)
    print("[rgsnap] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
