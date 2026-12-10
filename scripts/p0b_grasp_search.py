"""P0-b 2 차 (2026-12-09): 실기 로그 기준으로 rdy_push_tip 시작 상태 찾기.

시뮬 재생으로는 팁 꽂기·손목 회전 동안 쥐는 힘이 풀려 시작 상태가 안 나온다 (p0b_start_state.py). 그래서
  1. 팔 = 시뮬 재생의 rdy_push_tip 순간 팔 관절, 손 목표 = rdy_push_tip 자세 (실기 명령과 같은 값), 전류 상한 = 그때 값
  2. 손바닥 기준 피펫 자세 후보를 env 마다 뽑아 (중심 = --center, 위치 ± pos_mm, 회전 ± rot_deg) 그 자리에 고정
  3. 손을 조금 벌린 자세 -> 목표 자세로 close_s 동안 쥔다 (피펫 고정)
  4. 고정을 풀고 settle_s 동안 물리만 -> 밀림, 손가락별 접촉력, 관절각
  5. 실기 접촉 패턴 (엄지 + 중지·약지·소지 중 2 개 이상 닿음, 검지 안 닿음) 이고 밀림이 작은 후보만 남긴다
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0b_grasp_search.py --headless --num_envs 512 --out logs/p4/p0b/search1.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--ref", default="logs/p4/p0b/start_rdy_push_tip.pt", help="팔 관절·손 목표·전류 상한·중심 자세를 가져올 재생 저장본 (A)")
parser.add_argument("--center", default="", help="중심 손바닥 기준 자세 저장본 (search*.pt 의 best). 비우면 --ref 의 A")
parser.add_argument("--pos_mm", type=float, default=12.0)
parser.add_argument("--rot_deg", type=float, default=20.0)
parser.add_argument("--open_deg", type=float, default=20.0)
parser.add_argument("--close_s", type=float, default=0.6)
parser.add_argument("--settle_s", type=float, default=1.5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipet_regrasp.click import pipette_in_palm, quat_apply, quat_mul  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

REAL = np.array([[20.8, -70.0, 31.0, 84.0], [3.9, 15.2, -0.9, -0.0], [-54.5, 49.4, 37.0, 77.5],
                 [-56.3, 48.7, 49.2, 59.2], [-45.5, 54.0, 64.1, 45.0]])      # 실기 40 회 rdy_push_tip 평균 관절 [deg] (CES_2027/logs, 엄지..소지 x J0-J3)


def axis_angle_quat(v):
    """(N,3) 회전 벡터 -> quat xyzw."""
    a = v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.cat([v / a * torch.sin(a / 2), torch.cos(a / 2)], dim=-1)


def main():
    torch.manual_seed(args.seed)
    R = torch.load(args.ref, weights_only=False)["A"]
    sc = PipetSim(num_envs=args.num_envs, device=args.device, render=False)
    N, dev = sc.num_envs, sc.device
    names = list(sc.robot.joint_names)
    arm_q = R["joint_pos"][sc.arm_idx].to(dev)
    goal = R["hand_goal"].to(dev)
    ma = R["hand_goal_ma"].to(dev)
    opened = goal.clone()
    o = math.radians(args.open_deg)
    for f in (2, 3, 4):                                                  # 중지·약지·소지 J1-J3 를 펴서 시작
        opened[4 * f + 1:4 * f + 4] -= o
    opened[2:4] -= o                                                     # 엄지 J2, J3
    if args.center:
        C = torch.load(args.center, weights_only=False)
        p0, q0 = C["best_p"].to(dev), C["best_q"].to(dev)
    else:
        p0, q0 = R["inhand_p"].to(dev), R["inhand_q"].to(dev)
    dp = (torch.rand(N, 3, device=dev) * 2 - 1) * args.pos_mm * 1e-3
    rv = torch.randn(N, 3, device=dev)
    rv = rv / rv.norm(dim=-1, keepdim=True) * (torch.rand(N, 1, device=dev) * math.radians(args.rot_deg))
    dp[0], rv[0] = 0.0, 0.0                                              # env 0 = 중심 그대로
    cand_p = p0 + dp
    cand_q = quat_mul(axis_angle_quat(rv), q0.expand(N, 4))

    sc.reset_state(arm_q.cpu().numpy(), opened.cpu().numpy())
    sc.set_arm_joint_target(arm_q)
    sc.set_hand_target(opened, ma)

    def pin():
        pp, pq = sc.body_pos(sc.palm_body), sc.body_quat(sc.palm_body)
        wp = pp + quat_apply(pq, cand_p) + sc.origins
        wq = quat_mul(pq, cand_q)
        sc.pin_pipette = torch.cat([wp, wq], dim=-1)

    for _ in range(int(0.2 / sc.dt)):                                    # 팔 자리 잡기
        pin()
        sc.physics_step()
    n = int(args.close_s / sc.dt)
    for i in range(n):
        s = (i + 1) / n
        s = s * s * (3 - 2 * s)
        sc.set_hand_target(opened + (goal - opened) * s, ma)
        pin()
        sc.physics_step()
    for _ in range(int(0.2 / sc.dt)):
        pin()
        sc.physics_step()
    p_a, q_a = pipette_in_palm(sc)
    p_a, q_a = p_a.clone(), q_a.clone()
    sc.pin_pipette = None
    ff_sum = torch.zeros(N, 5, device=dev)
    k = 0
    n = int(args.settle_s / sc.dt)
    for i in range(n):
        sc.physics_step()
        if i >= n // 2:
            ff_sum += sc.finger_force()
            k += 1
    p_b, q_b = pipette_in_palm(sc)
    slip_mm = 1e3 * (p_b - p_a).norm(dim=-1)
    slip_deg = torch.rad2deg(2 * torch.acos((q_a * q_b).sum(-1).abs().clamp(max=1.0)))
    ff = ff_sum / max(1, k)
    on = ff > 0.3
    pattern = on[:, 0] & (on[:, 2:5].sum(-1) >= 2)                     # 실기 촉각은 접촉 정보가 없어 (단계마다 값이 같음) 검지는 따지지 않는다
    hq = torch.rad2deg(sc.hand_q).reshape(N, 5, 4)
    # 실기 관절은 명령 (서보 deg) 과 3° 안 = 피펫이 손가락을 거의 막지 않음. 시뮬도 목표 (같은 명령을 URDF 로 바꾼 값) 근처여야 한다
    jerr = (hq - torch.rad2deg(goal).reshape(1, 5, 4)).abs()[:, [0, 2, 3, 4]].mean(dim=(1, 2))   # 검지 빼고 목표와 평균 관절 차이 [deg]
    good = pattern & (slip_mm < 2.0) & (slip_deg < 3.0) & (ff.sum(-1) < 40.0) & (jerr < 6.0)
    score = slip_mm + slip_deg - 2.0 * on[:, 2:5].sum(-1) + 0.2 * jerr
    score[~good] += 1e3
    best = int(score.argmin())
    print("[search] 후보 %d, 실기 접촉 패턴 %d, 패턴 + 밀림 < 2 mm 3° = %d" % (N, int(pattern.sum()), int(good.sum())), flush=True)
    print("[search] 중심 (env 0): 밀림 %.1f mm %.1f°, 힘 %s, 패턴 %s" % (slip_mm[0], slip_deg[0], ff[0].cpu().numpy().round(2), bool(pattern[0])), flush=True)
    print("[search] 최고 env %d: 밀림 %.2f mm %.2f°, 손가락 힘 %s N, 관절 차이 %.1f°, 중심에서 %.1f mm" % (
        best, slip_mm[best], slip_deg[best], ff[best].cpu().numpy().round(2), jerr[best], 1e3 * dp[best].norm()), flush=True)
    print("[search] 최고 관절 (sim)\n", hq[best].cpu().numpy().round(1), "\n목표\n", torch.rad2deg(goal).reshape(5, 4).cpu().numpy().round(1), flush=True)
    gi = torch.where(good)[0]
    if len(gi):
        print("[search] 좋은 후보 중심에서 거리 mm: 중앙 %.1f, 범위 %s" % (float((1e3 * dp[gi].norm(dim=-1)).median()),
              (1e3 * (p_b[gi] - p0).abs().max(0).values).cpu().numpy().round(1)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"cand_p": cand_p.cpu(), "cand_q": cand_q.cpu(), "p_b": p_b.cpu(), "q_b": q_b.cpu(), "slip_mm": slip_mm.cpu(), "slip_deg": slip_deg.cpu(),
                "ff": ff.cpu(), "pattern": pattern.cpu(), "good": good.cpu(), "jerr": jerr.cpu(), "hand_q": sc.hand_q.cpu(),
                "joint_pos": sc.robot.data.joint_pos.torch.cpu(), "pip_joint_pos": sc.pip.data.joint_pos.torch.cpu(),
                "best": best, "best_p": p_b[best].cpu(), "best_q": q_b[best].cpu(), "arm_q": arm_q.cpu(), "goal": goal.cpu(), "ma": ma.cpu(),
                "args": vars(args)}, args.out)
    print("[search] 저장", args.out, flush=True)


if __name__ == "__main__":
    main()
    app.close()
