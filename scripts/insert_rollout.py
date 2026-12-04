"""규칙 기반 전체 동작을 여러 env 에서 돌려 노즐 위치의 퍼짐을 재고, 궤적을 저장한다 (영상은 insert_render.py).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/insert_rollout.py --headless --num_envs 512 --out logs/insert/rollout.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--out", default="logs/insert/rollout.npz")
parser.add_argument("--xy", type=float, default=0.005)
parser.add_argument("--z", type=float, default=0.003)
parser.add_argument("--yaw", type=float, default=5.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_insert import MARKS  # noqa: E402


def main():
    task = "Pipet-Insert-Rule-Direct-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.dr_pos_xy_m, cfg.dr_pos_z_m, cfg.dr_yaw_deg = args.xy, args.z, args.yaw
    cfg.dr_hand_kp, cfg.dr_current = (0.9, 1.1), (0.9, 1.1)
    env = gym.make(task, cfg=cfg)
    u = env.unwrapped
    rec = {k: [] for k in ("q", "pip", "pipj", "noz", "nozq", "palm_p", "palm_q", "ff")}
    with torch.inference_mode():
        env.reset()
        act = torch.zeros(u.num_envs, int(u.cfg.action_space), device=u.device)
        for k in range(u.n_policy - 1):
            env.step(act)
            p, q = u.pipette_pose()
            n, nq = u.nozzle_in_base()
            pp, pq = pipette_in_palm(u)
            for name, v in (("q", u.robot.data.joint_pos.torch), ("pip", torch.cat([p, q], -1)), ("pipj", u.pip.data.joint_pos.torch),
                            ("noz", n), ("nozq", nq), ("palm_p", pp), ("palm_q", pq), ("ff", u.finger_force())):
                rec[name].append(v.detach().cpu().numpy().astype(np.float32).copy())
        base = torch.cat([u.robot.data.root_pos_w.torch - u.scene.env_origins, u.robot.data.root_quat_w.torch], -1).cpu().numpy()
    out = {k: np.stack(v) for k, v in rec.items()}                       # (step, env, ...)
    out.update(base=base, dt=u.step_dt, t_app=u.t_app, joint_names=np.array(u.robot.joint_names),
               **{"mark_" + k: v for k, v in MARKS.items()}, **{"dr_" + k: v.cpu().numpy() for k, v in u.dr.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print("[rollout] 저장", args.out, {k: v.shape for k, v in out.items() if hasattr(v, "shape") and v.ndim > 1})
    env.close()


if __name__ == "__main__":
    main()
    app.close()
