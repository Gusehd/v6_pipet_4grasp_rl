"""재파지 시작 상태: 규칙 동작을 'ready' 까지 돌려 잘 쥔 env 만 저장한다 (env_regrasp.py 가 읽는다).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_snapshots.py --headless --num_envs 2048 --rounds 2 --out logs/regrasp/snap_ready.pt
잘 쥔 것 = 피펫이 손 안에 있고, 기울기 < 15 deg, 노즐이 명목 중심 (중앙) 에서 25 mm 안, 3지 중 하나 이상 피펫에 닿음, 거의 멈춰 있음.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--out", default="logs/regrasp/snap_ready.pt")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm, quat_apply  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_insert import MARKS  # noqa: E402


def main():
    task = "Pipet-Insert-Rule-Direct-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.dr_pos_xy_m, cfg.dr_pos_z_m, cfg.dr_yaw_deg = 0.005, 0.003, 5.0
    cfg.dr_hand_kp, cfg.dr_current = (0.9, 1.1), (0.9, 1.1)
    u = gym.make(task, cfg=cfg).unwrapped
    K, N, dev = u.k_of(MARKS["ready"]), u.num_envs, u.device
    act = torch.zeros(N, int(u.cfg.action_space), device=dev)
    out = {}
    with torch.inference_mode():
        for r in range(args.rounds):
            obs, _ = u.reset()
            for _ in range(K):
                obs, *_ = u.step(act)
            org = u.scene.env_origins
            noz, nq = u.nozzle_in_base()
            d = {"joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch, "joint_tgt": u.robot.data.joint_pos_target.torch,
                 "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
                 "pip_root_vel": u.pip.data.root_vel_w.torch, "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
                 "tau_obs": obs["policy"][:, 60:80], "tact_obs": obs["policy"][:, 80:80 + u.n_tact], "noz": noz,
                 "tilt_deg": torch.rad2deg(torch.acos(quat_apply(nq, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3))[:, 2].clamp(-1, 1))),
                 "palm_d": pipette_in_palm(u)[0].norm(dim=-1), "ff": u.finger_force()}
            d.update({k: getattr(u, k) for k in SNAP_BUF})
            d.update({"dr_" + k: v for k, v in u.dr.items()})
            for k, v in d.items():
                out.setdefault(k, []).append(v.detach().clone().cpu())
            print("[snap] 바퀴 %d 끝" % r, flush=True)
    s = {k: torch.cat(v, 0) for k, v in out.items()}
    ok = (s["palm_d"] < 0.2) & (s["tilt_deg"] < 15) & (s["ff"][:, 2:].max(-1).values > 0.2) & (s["pip_root_vel"][:, :3].norm(dim=-1) < 0.05)
    center = s["noz"][ok][:, :2].median(0).values
    e = (s["noz"][:, :2] - center).norm(dim=-1) * 1e3
    ok &= e < 25
    center = s["noz"][ok][:, :2].median(0).values
    ids = ok.nonzero().squeeze(-1)
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))]
    res = {k: v[ids] for k, v in s.items()}
    e = (res["noz"][:, :2] - center).norm(dim=-1) * 1e3
    q = lambda x: [round(float(x.quantile(p)), 1) for p in (0.1, 0.5, 0.9)]           # noqa: E731
    print("[snap] 잘 쥔 것 %d / %d (%.0f %%), 명목 중심에서 p10/50/90 %s mm, 기울기 %s deg, 손가락 힘 중앙 %s N" % (
        len(ids), len(ok), 100 * ok.float().mean(), q(e), q(res["tilt_deg"]), [round(float(x), 1) for x in res["ff"].median(0).values]))
    res.update(k=K, center=center)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(res, args.out)
    print("[snap] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
