"""P0-d (2026-12-09): P4F 학습 env 용 새 시작 상태 저장본.

옛 저장본 (snap_rule564.pt = R14 step 564) 의 팔·시각·env 버퍼는 그대로 두고, 손 관절과 손바닥 기준 피펫 자세를
실기 순서 재생 상태 (p0b_stage_trace.py --skip 27-39 의 A: rdy_push_tip 도착) 로 바꾼다 (+ 위치 ± pos_mm, 회전 ± rot_deg 잡음).
손바닥 자세는 팔 관절로만 정해지므로 옛 저장본의 손바닥 자세 그대로 쓴다. 바꾼 뒤 행동 0 으로 settle_s 돌려 자리 잡힌 env 만 모은다.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0d_make_snap.py --headless --num_envs 1024 --out logs/p4/snap_ces_rdy.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp4Press-P4F-Direct-v0")
parser.add_argument("--state", default="logs/p4/p0b/trace_skip_a.pt")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--pos_mm", type=float, default=2.0)
parser.add_argument("--rot_deg", type=float, default=3.0)
parser.add_argument("--settle_s", type=float, default=0.4)
parser.add_argument("--max_slip_mm", type=float, default=3.0)
parser.add_argument("--out", required=True)
parser.add_argument("--inhand_json", default=None, help="12-15: 손 안 피펫 평균 자세를 이 값으로 (r2s_fit_pipette.py 의 fit.json 또는 평균: inhand_p_m, inhand_q_xyzw)")
parser.add_argument("--inhand_npz", default=None, help="12-15: 손 안 피펫 자세 목록 (npz p0_palm (M,3), q0_palm (M,4) xyzw). env i 는 i %% M 번째 + 잡음")
parser.add_argument("--hand_q", default=None, help="12-15: 손 관절을 실기 q 로 (npz q 키 중앙값 또는 json q, rad, HAND_DOFS 순서)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.click import pipette_in_palm, quat_apply, quat_mul  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402


def axis_angle_quat(v):
    a = v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.cat([v / a * torch.sin(a / 2), torch.cos(a / 2)], dim=-1)


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.p4f_force_n = (0.0, 0.0)
    cfg.h3_on_prob = 0.0
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    N, dev = u.num_envs, u.device
    A = torch.load(args.state, weights_only=False)["A"]
    names_sim = A["joint_names"]
    names_env = list(u.robot.joint_names)
    hand_names = [names_env[i] for i in u.hand_idx]
    hq = torch.tensor([float(A["joint_pos"][names_sim.index(n)]) for n in hand_names], device=dev)
    if args.hand_q:
        import json
        import numpy as np
        from pipet_regrasp.scene_cfg import HAND_DOFS
        qr = np.asarray(json.load(open(args.hand_q))["q"]) if args.hand_q.endswith(".json") else np.median(np.load(args.hand_q)["q"], axis=0)
        hq = torch.tensor([float(qr[HAND_DOFS.index(n)]) for n in hand_names], device=dev)
        print("[snapd] 손 관절 = 실기 q (%s)" % args.hand_q, flush=True)
    if args.inhand_json:
        import json
        J = json.load(open(args.inhand_json))
        A["inhand_p"] = torch.tensor(J["inhand_p_m"], dtype=torch.float32)
        A["inhand_q"] = torch.tensor(J["inhand_q_xyzw"], dtype=torch.float32)
        print("[snapd] 손 안 피펫 평균 = %s (p %s mm)" % (args.inhand_json, (A["inhand_p"] * 1e3).numpy().round(1)), flush=True)
    zero = torch.zeros(N, int(u.cfg.action_space), device=dev)
    with torch.inference_mode():
        env.reset()
        k0 = int(u.episode_length_buf[0])
        jp = u.robot.data.joint_pos.torch.clone()
        jp[:, u.hand_idx] = hq
        u.robot.write_joint_position_to_sim_index(position=jp)
        u.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp))
        pp, pq = u.body_pos(u.palm_body), u.body_quat(u.palm_body)
        dp = (torch.rand(N, 3, device=dev) * 2 - 1) * args.pos_mm * 1e-3
        rv = torch.nn.functional.normalize(torch.randn(N, 3, device=dev), dim=-1) * torch.rand(N, 1, device=dev) * math.radians(args.rot_deg)
        if args.inhand_npz:
            import numpy as np
            Z = np.load(args.inhand_npz); M = Z["p0_palm"].shape[0]; ii = torch.arange(N, device=dev) % M
            P0 = torch.tensor(Z["p0_palm"], dtype=torch.float32, device=dev)[ii]; Q0 = torch.tensor(Z["q0_palm"], dtype=torch.float32, device=dev)[ii]
            print("[snapd] 손 안 피펫 자세 목록 %s (%d 개)" % (args.inhand_npz, M), flush=True)
        else:
            P0, Q0 = A["inhand_p"].to(dev).expand(N, 3), A["inhand_q"].to(dev).expand(N, 4)
        tp = P0 + dp
        tq = quat_mul(axis_angle_quat(rv), Q0)
        wp = pp + quat_apply(pq, tp) + u.scene.env_origins
        wq = quat_mul(pq, tq)
        u.pip.write_root_pose_to_sim_index(root_pose=torch.cat([wp, wq], -1))
        u.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        u.pip.write_joint_position_to_sim_index(position=torch.zeros(N, u.pip.num_joints, device=dev))
        u.pip.write_joint_velocity_to_sim_index(velocity=torch.zeros(N, u.pip.num_joints, device=dev))
        n = int(round(args.settle_s / u.step_dt))
        for _ in range(n):
            obs, *_ = env.step(zero)
        p, q = pipette_in_palm(u)
        slip = 1e3 * (p - tp).norm(dim=-1)
        alive = (u.episode_length_buf == k0 + n) & (slip < args.max_slip_mm)
        ff = u.finger_force()
        print("[snapd] 시작 step %d, 정착 %d step, 살아 있고 밀림 < %.1f mm: %d / %d, 밀림 중앙 %.2f mm" % (k0, n, args.max_slip_mm, int(alive.sum()), N, float(slip.median())), flush=True)
        print("[snapd] 손가락 힘 평균 (엄지..소지) %s N" % ff[alive].mean(0).cpu().numpy().round(2), flush=True)
        org = u.scene.env_origins
        o = obs
        d = {
            "joint_pos": u.robot.data.joint_pos.torch, "joint_vel": u.robot.data.joint_vel.torch, "joint_tgt": u.robot.data.joint_pos_target.torch,
            "root_pose": torch.cat([u.robot.data.root_pose_w.torch[:, :3] - org, u.robot.data.root_pose_w.torch[:, 3:]], -1),
            "pip_root_pose": torch.cat([u.pip.data.root_pose_w.torch[:, :3] - org, u.pip.data.root_pose_w.torch[:, 3:]], -1),
            "pip_root_vel": u.pip.data.root_vel_w.torch, "pip_joint_pos": u.pip.data.joint_pos.torch, "pip_joint_vel": u.pip.data.joint_vel.torch,
            "tau_obs": o["policy"][:, 60:80], "tact_obs": o["policy"][:, 80:80 + u.n_tact], "pi3_act": zero[:, :12] if zero.shape[1] >= 12 else zero,
        }
        for k in SNAP_BUF:
            d[k] = getattr(u, k)
        for k, v in u.dr.items():
            d["dr_" + k] = v
        d["finger_force"] = ff
        d["btn_m"] = u.button_pos()[:, u.press_idx]
        d["pose_mm"] = slip
        d["pose_deg"] = torch.zeros(N, device=dev)
        snap = {k: v[alive].detach().clone().cpu() for k, v in d.items()}
    snap["k"] = k0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(snap, args.out)
    print("[snapd] 저장 %s (%d 개, k %d)" % (args.out, snap["joint_pos"].shape[0], k0), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
