"""H1q2 시작 상태 풀 (2026-12-02 사용자: 들기에 성공한 경우만, π1 은 들기 끝부터 8 초).

기준 동작 (R14, 행동 0) 을 돌리면서 여러 정책 step (기본: 들기 끝 124 ~ 누르기 준비 564) 에서 상태를 저장해 한 파일로 합친다.
들린 것만 남긴다 (엄지+검지 피펫 접촉 > 0.5 N 이고 피펫이 시작보다 0.1 m 넘게 올라감). 저장본의 시각 k 는 들기 끝 (k0) 으로 적는다 —
H1q env 는 모든 시작 상태를 k0 에서 시작하는 것으로 다루고 (팔은 들기 끝 뒤 멈춤, 기준 동작은 안 씀), 원래 시각은 k_src 로 남긴다.
학습 때만 쓰는 '쉬운 시작' 섞기 (역방향 커리큘럼). 평가·실기는 들기 끝 (k_src = k0) 에서만 시작한다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/h1q_pool_snapshots.py --headless --num_envs 1024 --out logs/h1q/pool.pt --set dr_pos_xy_m=0.005 ...
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp3Press-H1sHold-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--ks", type=int, nargs="*", default=[124, 234, 364, 398, 432, 466, 540, 564])
parser.add_argument("--out", default="logs/h1q/pool.pt")
parser.add_argument("--set", nargs="*", default=[])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_cfg import set_value  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402

NAMES = ("엄지", "검지", "중지", "약지", "소지")


def parse_v(v):
    if v.startswith("(") and v.endswith(")"):
        return tuple(float(x) for x in v[1:-1].split(","))
    return v


def capture(u, obs, act):
    org = u.scene.env_origins
    d = {
        "joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch,
        "joint_tgt": u.robot.data.joint_pos_target.torch,
        "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
        "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
        "pip_root_vel": u.pip.data.root_vel_w.torch,
        "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
        "tau_obs": obs["policy"][:, 60:80], "tact_obs": obs["policy"][:, 80:80 + u.n_tact], "pi3_act": act,
    }
    for k in SNAP_BUF:
        d[k] = getattr(u, k)
    for k, v in u.dr.items():
        d["dr_" + k] = v
    p, q = pipette_in_palm(u)
    d["pose_mm"] = (p - u.pose_tp).norm(dim=-1) * 1e3
    d["pose_deg"] = torch.rad2deg(2.0 * torch.acos((q * u.pose_tq).sum(-1).abs().clamp(max=1.0)))
    d["finger_force"] = u.finger_force()
    d["btn_m"] = u.button_pos()[:, u.press_idx]
    return d


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    for kv in args.set:
        k, v = kv.split("=", 1)
        v = parse_v(v)
        if isinstance(v, tuple):
            setattr(cfg, k, v)
        else:
            set_value(cfg, k, v)
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    k0 = u._k0()
    ks = sorted(set(args.ks))
    assert ks[0] >= k0, "들기 끝 (%d) 전 시각은 안 된다" % k0
    na = int(u.cfg.action_space)
    out = {}
    print("[pool] 들기 끝 k0 %d, 저장 시각 %s, env %d" % (k0, ks, args.num_envs), flush=True)
    with torch.inference_mode():
        obs, _ = env.reset()
        for it in range(ks[-1] + 1):
            act = torch.zeros(u.num_envs, na, device=u.device)
            if it in ks:
                m = u.episode_length_buf == it                               # 한 번도 끝나지 않고 여기까지 온 env
                d = capture(u, obs, act)
                dz = d["pip_root_pose"][:, 2] - d["z0"]
                held = m & (d["finger_force"].sum(-1) > 0.5) & (dz > 0.1)
                d["k_src"] = torch.full((u.num_envs,), it, device=u.device, dtype=torch.long)
                for k, v in d.items():
                    out.setdefault(k, []).append(v[held].detach().clone().cpu())
                ff = d["finger_force"][held].cpu().numpy()
                thr = u.click_cfg["contact_threshold_n"]
                print("[pool] k %d (%.1f s): 살아 있음 %d, 들림 %d | 정답 대비 중앙 %.1f mm %.1f deg | 닿음 %s"
                      % (it, it * u.step_dt, int(m.sum()), int(held.sum()),
                         float(d["pose_mm"][held].median()), float(d["pose_deg"][held].median()),
                         " ".join("%s %.0f%%" % (n, 100 * (ff[:, i] > thr).mean()) for i, n in enumerate(NAMES))), flush=True)
            if it < ks[-1]:
                obs, _, _, _, _ = env.step(act)
    snap = {k: torch.cat(v, 0) for k, v in out.items()}
    snap["k"] = k0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(snap, args.out)
    torch.save({k: (v[snap["k_src"] == k0] if torch.is_tensor(v) and v.ndim > 0 else v) for k, v in snap.items()},
               args.out.replace(".pt", "_lift.pt"))
    print("[pool] 저장 %s: %d 개 (들기 끝만 %s: %d 개)" % (args.out, snap["joint_pos"].shape[0], args.out.replace(".pt", "_lift.pt"),
                                                    int((snap["k_src"] == k0).sum())))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
