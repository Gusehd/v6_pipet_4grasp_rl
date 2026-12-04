"""H2 시작 상태 저장 (3rd sprint, 2026-11-27): H1-hold 를 고정 π3 (실기 묶음 policy.pt) 로 '누르기 준비 자세 2 초 대기' 끝까지 돌려
살아 있는 env 의 상태를 모은다. H2 env (env_h2.py) 가 이 파일에서 에피소드를 시작한다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/h2_snapshots.py --headless --num_envs 2048 --rounds 4 --out logs/h2/snap_hold1000.pt \\
        --set dr_pos_xy_m=0.005 dr_pos_z_m=0.003 dr_yaw_deg=5 "dr_btn_k=(0.7,1.4)" "dr_hand_kp=(0.9,1.1)" "dr_current=(0.9,1.1)"

시각 = 정책 step n_policy (604): 그 step 의 행동 직전 (env 가 딸깍을 시작하기 직전). 한 바퀴 = reset 뒤 604 step (그때까지 한 번도 끝나지 않은 env 만 모음).
같이 남기는 것: 그 순간 손바닥 기준 피펫 자세 (H1 정답 대비 오차), 손가락별 피펫 접촉력 (2지가 파지에 관여하나).
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp3Press-H1Hold-Direct-v0")
parser.add_argument("--policy", default="pipet_rl_deploy/bundles/H1_student_hold1000/policy.pt")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--out", default="logs/h2/snap_hold1000.pt")
parser.add_argument("--k", type=int, default=None, help="저장할 정책 step (기본 n_policy 604). 2026-12-01: 전환을 누르기 준비 자세 도착 (564 = 26.2 s) 으로 당기는 시험")
parser.add_argument("--zero", action="store_true", help="정책 대신 행동 0 (= 기준 동작). 2026-12-02 H1q: 들기 끝 (--k k0) 저장본")
parser.add_argument("--set", nargs="*", default=[], help="env_cfg 값: 이름=값 (튜플은 (a,b))")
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


def parse_v(v):
    if v.startswith("(") and v.endswith(")"):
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
    if args.zero:
        na = int(u.cfg.action_space)
        pi3 = lambda x: torch.zeros(x.shape[0], na, device=x.device)     # noqa: E731
    else:
        pi3 = torch.jit.load(args.policy, map_location=u.device).eval()
    K = u.n_policy if args.k is None else (u._k0() if int(args.k) < 0 else int(args.k))   # --k -1 = 들기 끝 (정책 시작 step)
    print("[snap] n_policy %d, 에피소드 %d step, env %d x %d 바퀴" % (K, u.max_episode_length, args.num_envs, args.rounds))
    out = {}
    stats = []
    for r in range(args.rounds):
        with torch.inference_mode():                                     # reset 도 안에서 (inference 텐서가 된 버퍼를 밖에서 고치면 오류)
            obs, _ = env.reset()
            for it in range(K):
                o = obs
                act = pi3(torch.cat([o["policy"], o["hist"]], dim=-1))
                obs, _, _, _, _ = env.step(act)
            m = u.episode_length_buf == K                                # 한 번도 끝나지 않고 여기까지 온 env
            o = obs
            act = pi3(torch.cat([o["policy"], o["hist"]], dim=-1))
            org = u.scene.env_origins
            d = {
                "joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch,
                "joint_tgt": u.robot.data.joint_pos_target.torch,
                "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
                "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
                "pip_root_vel": u.pip.data.root_vel_w.torch,
                "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
                "tau_obs": o["policy"][:, 60:80], "tact_obs": o["policy"][:, 80:80 + u.n_tact], "pi3_act": act,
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
            for k, v in d.items():
                out.setdefault(k, []).append(v[m].detach().clone().cpu())
        stats.append(int(m.sum()))
        print("[snap] 바퀴 %d: 살아 있는 env %d / %d" % (r, int(m.sum()), args.num_envs), flush=True)
    snap = {k: torch.cat(v, 0) for k, v in out.items()}
    snap["k"] = K
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(snap, args.out)
    n = snap["joint_pos"].shape[0]
    pm, pd = snap["pose_mm"].numpy(), snap["pose_deg"].numpy()
    ff = snap["finger_force"].numpy()
    thr = u.click_cfg["contact_threshold_n"]
    print("[snap] 저장 %s: %d 개 (살아 있음 %.1f %%)" % (args.out, n, 100.0 * n / (args.num_envs * args.rounds)))
    print("[snap] H1 정답 대비 6DoF: 위치 중앙 %.1f / p90 %.1f mm, 자세 중앙 %.1f / p90 %.1f deg, 범위 안 (%.1f mm, %.1f deg) %.1f %%"
          % (np.median(pm), np.percentile(pm, 90), np.median(pd), np.percentile(pd, 90), u.cfg.pose_tol_mm, u.cfg.pose_tol_deg,
             100 * ((pm < u.cfg.pose_tol_mm) & (pd < u.cfg.pose_tol_deg)).mean()))
    for i, name in enumerate(("엄지", "검지", "중지", "약지", "소지")):
        print("[snap] %s 피펫 접촉: 닿음 %.1f %%, 힘 평균 %.2f N, p90 %.2f N" % (name, 100 * (ff[:, i] > thr).mean(), ff[:, i].mean(), np.percentile(ff[:, i], 90)))
    print("[snap] 버튼 깊이 중앙 %.2f mm" % (1e3 * np.median(snap["btn_m"].numpy())))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
