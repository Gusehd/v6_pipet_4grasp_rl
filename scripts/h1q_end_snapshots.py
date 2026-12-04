"""H1q π1 끝 상태 -> π3+π2 시작 저장본 (2026-12-02 사용자: 체인 조건부 평가).

H1q2 env (들기 끝 저장본 pool_lift.pt 에서 시작) 를 π1 정책 (student policy.pt) 으로 끝 바로 전 step (k_end − 1) 까지 돌리고,
살아 있는 env 의 상태를 H2 env (π3 ∥ π2, 정책 step 604 에서 시작) 가 읽는 저장본으로 바꿔 저장한다.
  - 팔: sim 팔 경로는 들기 끝에서 멈추므로 H1q 와 π3 구간의 팔 자세가 같다 (그대로 넘긴다).
  - π3 은 잔차 (3지 목표 = 기준 동작 ref[k+1] + 저역 통과 행동 x 0.3 rad). π1 의 마지막 3지 목표를 그대로 이어받도록
    act_used·pi3_act·prev_action 의 3지 칸 = (π1 3지 목표 − ref[605]) / 0.3 (±1 로 자름 — 잘린 비율을 출력: π3 이 표현 못 하는 손 모양).
  - π2 (엄지·검지, 적분 방식) 칸은 0 (목표는 π1 의 마지막 목표에서 이어짐).
저장본의 시각 k = n_policy (604).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/h1q_end_snapshots.py --headless --policy <student>/exported/policy.pt --out logs/h1q/snap_end_H1q2.pt \\
        --set h2_snapshot=logs/h1q/pool_lift.pt dr_pos_xy_m=0.005 ...
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp3Press-H1q2-Direct-v0")
parser.add_argument("--policy", required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--rmax", type=float, default=0.3, help="π3 보정 범위 (H2t h2_pi3_rmax)")
parser.add_argument("--out", default="logs/h1q/snap_end.pt")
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
    if (v.startswith("(") and v.endswith(")")) or (v.startswith("[") and v.endswith("]")):
        return tuple(float(x) for x in v[1:-1].split(","))
    return v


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
    pi1 = torch.jit.load(args.policy, map_location=u.device).eval()
    n_run = u.k_end - 1 - u.k_start                                      # 끝 바로 전 step 까지
    ref = u.ref[u.n_policy + 1]                                          # π3 첫 step 이 쓰는 기준 동작 목표
    print("[end] 시작 k %d -> k %d (%d step), 저장본 시각 %d, env %d x %d" % (u.k_start, u.k_end - 1, n_run, u.n_policy, args.num_envs, args.rounds), flush=True)
    out = {}
    for r in range(args.rounds):
        with torch.inference_mode():
            obs, _ = env.reset()
            for it in range(n_run):
                act = pi1(torch.cat([obs["policy"], obs["hist"]], dim=-1))
                obs, _, _, _, _ = env.step(act)
            m = (u.episode_length_buf == u.k_end - 1) & ~u.failed
            org = u.scene.env_origins
            d = {
                "joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch,
                "joint_tgt": u.robot.data.joint_pos_target.torch,
                "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
                "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
                "pip_root_vel": u.pip.data.root_vel_w.torch,
                "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
                "tau_obs": obs["policy"][:, 60:80], "tact_obs": obs["policy"][:, 80:80 + u.n_tact],
            }
            for k in SNAP_BUF:
                d[k] = getattr(u, k).clone()
            a3 = (u.hand_target[:, 8:] - ref[None, 8:]) / args.rmax
            d["clip3"] = (a3.abs() > 1.0).any(-1)
            a3 = a3.clamp(-1.0, 1.0)
            d["pi3_act"] = a3
            d["act_used"][:, 8:] = a3
            d["act_used"][:, :8] = 0.0
            d["prev_action"][:, 8:] = a3
            d["prev_action"][:, :8] = 0.0
            for k, v in u.dr.items():
                d["dr_" + k] = v
            p, q = pipette_in_palm(u)
            d["pose_mm"] = (p - u.pose_tp).norm(dim=-1) * 1e3
            d["pose_deg"] = torch.rad2deg(2.0 * torch.acos((q * u.pose_tq).sum(-1).abs().clamp(max=1.0)))
            d["finger_force"] = u.finger_force()
            d["btn_m"] = u.button_pos()[:, u.press_idx]
            for k, v in d.items():
                out.setdefault(k, []).append(v[m].detach().clone().cpu())
        print("[end] 바퀴 %d: 살아 있음 %d / %d" % (r, int(m.sum()), args.num_envs), flush=True)
    snap = {k: torch.cat(v, 0) for k, v in out.items()}
    snap["k"] = u.n_policy
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(snap, args.out)
    n = snap["joint_pos"].shape[0]
    pm, pd = snap["pose_mm"].numpy(), snap["pose_deg"].numpy()
    ff = snap["finger_force"].numpy()
    print("[end] 저장 %s: %d 개 (살아 있음 %.1f %%)" % (args.out, n, 100.0 * n / (args.num_envs * args.rounds)))
    print("[end] π3 시작 중심 대비: 위치 중앙 %.1f / p90 %.1f mm, 자세 중앙 %.1f / p90 %.1f deg, 10/10 안 %.1f %%, 6/6 안 %.1f %%"
          % (np.median(pm), np.percentile(pm, 90), np.median(pd), np.percentile(pd, 90),
             100 * ((pm < 10) & (pd < 10)).mean(), 100 * ((pm < 6) & (pd < 6)).mean()))
    print("[end] π3 잔차 범위 밖 (3지 목표가 ref ± %.2f rad 를 넘음) %.1f %%" % (args.rmax, 100 * snap["clip3"].float().mean()))
    print("[end] 접촉 " + " ".join("%s %.0f%% (%.1f N)" % (nm, 100 * (ff[:, i] > 0.5).mean(), np.median(ff[:, i])) for i, nm in enumerate(NAMES)))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
