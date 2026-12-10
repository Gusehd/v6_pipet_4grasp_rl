"""P0-b (2026-12-09): 실기 순서 (demo_1 = CES) 를 rdy_push_tip (팁 버리기 준비) 도착까지 재생해 RL 시작 상태를 뽑는다.

시뮬 재생은 흡입 누르기에서 피펫을 떨어뜨리므로 팁 꽂기 준비 (arm movel rdy_tip_insert) 부터 피펫을 플랜지 기준 자세에 고정한다 (full_demo_render.py 와 같은 방법).
rdy_push_tip 자세 램프 + 정착이 끝나면 고정을 풀고 목표를 그대로 둔 채 --settle_s 동안 물리만 돌려 손 안 피펫이 얼마나 움직이는지 본다.
저장: 고정 상태 (A) 와 정착 뒤 상태 (B) 의 로봇 관절 (26), 손 목표·전류 상한, 피펫 root 자세·관절, 손바닥 기준 피펫 자세, 손가락별 접촉력.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0b_start_state.py --headless --out logs/p4/p0b/start_rdy_push_tip.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--settle_s", type=float, default=3.0)
parser.add_argument("--mode", default="pin", help="pin = 팁 꽂기 준비부터 고정 / skip = 고정 없이, 흡입·분주 누르기 (push_button) 만 건너뜀")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.demo import Demo  # noqa: E402
from pipet_regrasp.replay import DemoPlayer  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402


def grab(sc, pl):
    p, q = pipette_in_palm(sc)
    pr, qr = sc.pipette_pose()
    return {"t": pl.t, "joint_pos": sc.robot.data.joint_pos.torch[0].clone().cpu(), "joint_names": list(sc.robot.joint_names),
            "hand_goal": sc.hand_goal[0].clone().cpu(), "hand_goal_ma": sc.hand_goal_ma[0].clone().cpu(),
            "pip_root_pose": torch.cat([pr[0], qr[0]]).cpu(), "pip_joint_pos": sc.pip.data.joint_pos.torch[0].clone().cpu(),
            "inhand_p": p[0].cpu(), "inhand_q": q[0].cpu(), "finger_force": sc.finger_force()[0].cpu(),
            "tilt_deg": float(sc.pipette_tilt_deg()[0]), "hand_current": sc.hand_current[0].cpu()}


def diff(a, b):
    dp = 1e3 * float((a["inhand_p"] - b["inhand_p"]).norm())
    dq = float((a["inhand_q"] * b["inhand_q"]).sum().abs().clamp(max=1.0))
    return dp, math.degrees(2 * math.acos(dq))


def main():
    demo = Demo()
    sc = PipetSim(num_envs=1, device=args.device, render=False)
    st = {"rel": None}

    def on_step(pl):
        pf, rf = sc.flange_world()
        if st["rel"] is None and "arm:movel:rdy_tip_insert" in pl.label:
            pp, pq = sc.pipette_pose()
            st["rel"] = (rf.inv().apply(pp[0].cpu().numpy() - pf), rf.inv() * Rot.from_quat(pq[0].cpu().numpy()))
        if st["rel"] is not None:
            rp = pf + rf.apply(st["rel"][0]) + sc.origins[0].cpu().numpy()
            rq = (rf * st["rel"][1]).as_quat()
            sc.pin_pipette = torch.tensor([list(rp) + list(rq)], dtype=torch.float32, device=sc.device)

    pl = DemoPlayer(sc, demo, on_step if args.mode == "pin" else None)
    if args.mode == "skip":
        orig_pose = pl.pose

        def pose(name, ms, **kw):
            if name == "push_button":                                   # 누르지 않고 그 시간만큼 기다림
                print("[p0b] t %.1f s push_button 건너뜀, 손가락 힘 %s, 기울기 %.1f°" % (pl.t, np.round(sc.finger_force()[0].cpu().numpy(), 2), float(sc.pipette_tilt_deg()[0])), flush=True)
                pl.wait(ms / 1000.0)
                return
            orig_pose(name, ms, **kw)
        pl.pose = pose
    ok = pl.run(until="rdy_push_tip")
    assert ok, "rdy_push_tip 을 못 찾음"
    A = grab(sc, pl)
    print("[p0b] A (고정) t %.2f s, 손바닥 기준 피펫 %s mm, 기울기 %.1f°, 손가락 힘 %s N, 전류 %s mA"
          % (A["t"], np.round(1e3 * A["inhand_p"].numpy(), 1), A["tilt_deg"], np.round(A["finger_force"].numpy(), 2),
             np.round(A["hand_current"].numpy()).astype(int).tolist()), flush=True)
    pl.on_step = None
    sc.pin_pipette = None
    trace = []
    n = int(round(args.settle_s / sc.dt))
    for i in range(n):
        sc.physics_step()
        pl.t += sc.dt
        if (i + 1) % int(round(0.25 / sc.dt)) == 0:
            g = grab(sc, pl)
            dp, dd = diff(g, A)
            trace.append((g["t"] - A["t"], dp, dd, g["tilt_deg"], g["finger_force"].numpy().round(2).tolist()))
            print("[p0b] 풀고 %.2f s: 밀림 %.2f mm %.2f°, 기울기 %.1f°, 손가락 힘 %s" % trace[-1], flush=True)
    B = grab(sc, pl)
    S0 = torch.load(os.path.join(os.path.dirname(args.out), "..", "snap_rule564.pt"), map_location="cpu", weights_only=False)
    old = {"inhand_p": S0["inhand_p"].mean(0), "inhand_q": S0["inhand_q"][0]}
    dp, dd = diff(B, old)
    print("[p0b] 옛 시작 (R14 step 564, 평균) 과 손바닥 기준 피펫 차이: %.1f mm, %.1f°" % (dp, dd), flush=True)
    print("[p0b] 옛 시작 손 관절 차이 (B - 564 평균, deg): %s" % np.round(np.degrees(
        (B["joint_pos"][[B["joint_names"].index(n) for n in sc.robot.joint_names]] - S0["joint_pos"].mean(0)).numpy()), 1).tolist(), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"A": A, "B": B, "trace": trace, "settle_s": args.settle_s}, args.out)
    print("[p0b] 저장", args.out, flush=True)


if __name__ == "__main__":
    main()
    app.close()
