"""P0-c (2026-12-09): 규칙 4지 기준선. 실기 순서 재생으로 만든 rdy_push_tip 시작 상태 (p0b_stage_trace.py --skip 27-39 의 A) 에서
손 목표를 규칙 자세 그대로 두고 엄지 대신 이젝터 패들에 외력을 건다 (P4F 와 같은 작용점·원뿔 방식).

시간: 정착 settle_s -> 램프 ramp_s -> 유지 hold_s (실기 push_tip 0.5 s + wait 1.5 s) -> 해제 뒤 after_s.
env 를 외력 크기별 묶음으로 나눈다 (--forces). 원뿔 cone_deg, 작용점 ± pt_mm 는 env 마다 무작위.
기록: 힘 동안 손바닥 기준 피펫 최대 밀림 (mm, °), 놓침, 버튼 깊이, 4지 관절별 전류² 누적 (열 대용, A²·s).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0c_rule_baseline.py --headless --num_envs 1020 --out logs/p4/p0c/rule.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--start", default="logs/p4/p0b/trace_skip_a.pt")
parser.add_argument("--num_envs", type=int, default=1020)
parser.add_argument("--forces", default="0,4,6,8,10,12")
parser.add_argument("--cone_deg", type=float, default=10.0)
parser.add_argument("--pt_mm", type=float, default=3.0)
parser.add_argument("--settle_s", type=float, default=0.5)
parser.add_argument("--ramp_s", type=float, default=0.5)
parser.add_argument("--hold_s", type=float, default=1.5)
parser.add_argument("--after_s", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--friction", type=float, default=None)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipet_regrasp.click import pipette_in_palm, quat_apply  # noqa: E402
from pipet_regrasp.pipette_variant import load as pv_load  # noqa: E402
from pipet_regrasp.pipette_variant import press_face  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

FINGER = ["thumb", "index", "middle", "ring", "pinky"]


def main():
    torch.manual_seed(args.seed)
    A = torch.load(args.start, weights_only=False)["A"]
    sc = PipetSim(num_envs=args.num_envs, device=args.device, render=False, friction=args.friction)
    N, dev, dt = sc.num_envs, sc.device, sc.dt
    q = A["joint_pos"].to(dev)
    sc.reset_state(q[sc.arm_idx].cpu().numpy(), q[sc.hand_idx].cpu().numpy())
    sc.set_arm_joint_target(q[sc.arm_idx])
    sc.set_hand_target(A["hand_goal"].to(dev), A["hand_goal_ma"].to(dev))
    pose = A["pip_root_pose"].to(dev).expand(N, 7).clone()
    pose[:, :3] += sc.origins
    sc.pip.write_root_pose_to_sim_index(root_pose=pose)
    sc.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
    sc.pip.write_joint_position_to_sim_index(position=A["pip_joint_pos"].to(dev).expand(N, -1).contiguous())
    sc.scene.write_data_to_sim()

    names = list(sc.pip.body_names)
    ej = [i for i, n in enumerate(names) if "ejector" in n.lower()][0]
    v = pv_load()
    fx, _, fz = press_face(v)
    face0 = torch.tensor([fx - v["root_x_m"], 0.0, fz - v["root_z_m"]], device=dev)
    d = math.radians(v.get("droop_deg", 20.0))
    u_len = torch.tensor([-math.cos(d), 0.0, -math.sin(d)], device=dev)
    u_wid = torch.tensor([0.0, 1.0, 0.0], device=dev)
    F = torch.tensor([float(x) for x in args.forces.split(",")], device=dev)
    fid = torch.arange(N, device=dev) % len(F)
    mag = F[fid]
    r = lambda: (torch.rand(N, device=dev) * 2 - 1) * args.pt_mm * 1e-3     # noqa: E731
    off = face0 + r()[:, None] * u_len + r()[:, None] * u_wid
    cmax = math.cos(math.radians(args.cone_deg))
    ct = 1.0 - torch.rand(N, device=dev) * (1.0 - cmax)
    st = (1.0 - ct * ct).clamp(min=0).sqrt()
    ph = 2 * math.pi * torch.rand(N, device=dev)
    fdir = torch.stack([st * ph.cos(), st * ph.sin(), -ct], -1)
    ejt = torch.tensor([ej], device=dev, dtype=torch.int32)
    all_e = torch.arange(N, device=dev, dtype=torch.int32)
    bi = sc.pip.joint_names.index("ejector_joint")

    n0, n1, n2, n3 = (int(round(x / dt)) for x in (args.settle_s, args.ramp_s, args.hold_s, args.after_s))
    T = n0 + n1 + n2 + n3
    p_ref = q_ref = None
    mx_mm = torch.zeros(N, device=dev)
    mx_deg = torch.zeros(N, device=dev)
    btn = torch.zeros(N, device=dev)
    i2 = torch.zeros(N, 20, device=dev)          # 관절별 ∑ I² dt [A²·s], 힘이 걸린 동안 (램프 + 유지)
    i_peak = torch.zeros(N, 20, device=dev)
    for k in range(T):
        s = 0.0 if k < n0 else min(1.0, (k - n0 + 1) / n1) if k < n0 + n1 + n2 else 0.0
        pq = sc.pip.data.root_quat_w.torch
        f = quat_apply(pq, fdir) * (mag * s)[:, None]
        bp = sc.pip.data.body_pos_w.torch[:, ej]
        bq = sc.pip.data.body_quat_w.torch[:, ej]
        pos = bp + quat_apply(bq, off)
        sc.pip.permanent_wrench_composer.set_forces_and_torques_index(
            forces=f[:, None, :].contiguous(), positions=pos[:, None, :].contiguous(), body_ids=ejt, env_ids=all_e, is_global=True)
        sc.physics_step()
        p, qq = pipette_in_palm(sc)
        if k == n0 - 1:
            p_ref, q_ref = p.clone(), qq.clone()
        if n0 <= k < n0 + n1 + n2:
            mx_mm = torch.maximum(mx_mm, 1e3 * (p - p_ref).norm(dim=-1))
            mx_deg = torch.maximum(mx_deg, torch.rad2deg(2 * torch.acos((qq * q_ref).sum(-1).abs().clamp(max=1.0))))
            btn = torch.maximum(btn, sc.pip.data.joint_pos.torch[:, bi].abs())
            cur = sc.hand_current.abs() * 1e-3
            i2 += cur * cur * dt
            i_peak = torch.maximum(i_peak, cur)
    p, qq = pipette_in_palm(sc)
    end_mm = 1e3 * (p - p_ref).norm(dim=-1)
    dropped = end_mm > 20.0
    ok = (mx_mm < 5.0) & (mx_deg < 5.0) & ~dropped
    i2f = i2.reshape(N, 5, 4)
    heat4 = i2f[:, 1:].sum(dim=(1, 2))
    hot4 = i2f[:, 1:].reshape(N, 16).max(-1).values
    print("[p0c] 마찰 %s" % sc.friction, flush=True)
    print("[p0c] 시작 %s, env %d, 원뿔 %.0f°, 작용점 ±%.0f mm, 정착 %.1f + 램프 %.1f + 유지 %.1f s" % (args.start, N, args.cone_deg, args.pt_mm, args.settle_s, args.ramp_s, args.hold_s), flush=True)
    print("[p0c] 외력 N | 성공 % | 놓침 % | 밀림 중앙 mm / ° | 버튼 최대 중앙 mm | 4지 ∑I²dt 평균 A²s | 가장 뜨거운 4지 관절 ∑I²dt", flush=True)
    for i, fv in enumerate(F.tolist()):
        m = fid == i
        print("[p0c] %5.1f | %5.1f | %5.1f | %6.1f / %5.1f | %5.1f | %.4f | %.4f" % (
            fv, 100 * ok[m].float().mean(), 100 * dropped[m].float().mean(), mx_mm[m].median(), mx_deg[m].median(),
            1e3 * btn[m].median(), heat4[m].mean(), hot4[m].mean()), flush=True)
    m = fid == (F == 8.0).nonzero()[0, 0] if (F == 8.0).any() else torch.ones(N, dtype=torch.bool, device=dev)
    print("[p0c] 8 N 관절별 ∑I²dt (엄지..소지 x J0-3)\n", i2f[m].mean(0).cpu().numpy().round(4), flush=True)
    print("[p0c] 8 N 관절별 최대 전류 A\n", i_peak[m].mean(0).reshape(5, 4).cpu().numpy().round(3), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, F=F.cpu().numpy(), fid=fid.cpu().numpy(), ok=ok.cpu().numpy(), dropped=dropped.cpu().numpy(), mx_mm=mx_mm.cpu().numpy(),
             mx_deg=mx_deg.cpu().numpy(), btn=btn.cpu().numpy(), i2=i2.cpu().numpy(), i_peak=i_peak.cpu().numpy(), end_mm=end_mm.cpu().numpy())
    print("[p0c] 저장", args.out, flush=True)


if __name__ == "__main__":
    main()
    app.close()
