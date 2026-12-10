"""P0-b 3 차 (2026-12-09): 실기 순서를 고정 없이 재생하며 단계마다 쥐는 상태 (손가락별 접촉력, 기울기, 손바닥 기준 피펫) 를 찍는다.
--skip a-b,c : 그 순서 번호 (Demo().sequence) 를 건너뜀. 예: 20-38 = 팁 꽂기·흡입·분주를 건너뛰고 rdy_push_button3 -> 팁 버리기 위치로.
rdy_push_tip (첫 번째) 에 도착하면 상태를 저장하고 --settle_s 동안 물리만 돌려 밀림을 본다.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0b_stage_trace.py --headless --skip 20-38 --out logs/p4/p0b/trace_skip.pt
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--skip", default="")
parser.add_argument("--settle_s", type=float, default=2.0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.demo import Demo  # noqa: E402
from pipet_regrasp.replay import DemoPlayer  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402


def skips(s):
    out = set()
    for part in filter(None, s.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def state(sc, pl):
    p, q = pipette_in_palm(sc)
    return {"t": pl.t, "joint_pos": sc.robot.data.joint_pos.torch[0].clone().cpu(), "joint_names": list(sc.robot.joint_names),
            "hand_goal": sc.hand_goal[0].clone().cpu(), "hand_goal_ma": sc.hand_goal_ma[0].clone().cpu(),
            "pip_root_pose": torch.cat([sc.pipette_pose()[0][0], sc.pipette_pose()[1][0]]).cpu(),
            "pip_joint_pos": sc.pip.data.joint_pos.torch[0].clone().cpu(), "inhand_p": p[0].cpu(), "inhand_q": q[0].cpu(),
            "finger_force": sc.finger_force()[0].cpu(), "tilt_deg": float(sc.pipette_tilt_deg()[0]),
            "palm_force": float(sc.sensor_force()[0, -3:].sum())}


def main():
    demo = Demo()
    sk = skips(args.skip)
    sc = PipetSim(num_envs=1, device=args.device, render=False)
    pl = DemoPlayer(sc, demo, None)
    first, got, prev = True, None, None
    for i, st in enumerate(demo.sequence):
        if i in sk:
            continue
        dev, op, a = st["dev"], st["op"], st.get("args", [])
        pl.label = "%s:%s:%s" % (dev, op, "->".join(str(x) for x in a))
        if dev == "arm" and op == "movej":
            pl.reset(arm=a[0]) if first else pl.movej(a[0], st.get("vel", 50))
            first = False
        elif dev == "arm" and op == "movel":
            pl.movel(a[0], st.get("vel", 50))
        elif dev == "arm" and op == "movec":
            pl.movec(a[0], a[1], st.get("vel", 50))
        elif dev == "hand" and op == "pose":
            pl.pose(a[0], **{k: v for k, v in st.items() if k not in ("dev", "op", "args")})
        elif dev == "hand" and op == "wait_arrive":
            pl.wait(0.5)
        elif dev == "wait":
            pl.wait(a[0])
        s = state(sc, pl)
        mv = ""
        if prev is not None:
            mv = "손 안 이동 %5.1f mm" % (1e3 * float((s["inhand_p"] - prev["inhand_p"]).norm()))
        prev = s
        print("[trace] %2d %6.1f s %-34s 힘 엄지~소지 %s 손바닥 %.1f N | 기울기 %5.1f° | %s" % (
            i, pl.t, pl.label[:34], np.round(s["finger_force"].numpy(), 1), s["palm_force"], s["tilt_deg"], mv), flush=True)
        if a and a[0] == "rdy_push_tip":
            got = s
            break
    assert got is not None
    trace = []
    for k in range(int(args.settle_s / sc.dt)):
        sc.physics_step()
        pl.t += sc.dt
    B = state(sc, pl)
    dp = 1e3 * float((B["inhand_p"] - got["inhand_p"]).norm())
    dd = math.degrees(2 * math.acos(min(1.0, float((B["inhand_q"] * got["inhand_q"]).sum().abs()))))
    print("[trace] rdy_push_tip 뒤 %.1f s 그대로: 밀림 %.2f mm %.2f°, 힘 %s, 손바닥 %.1f N" % (args.settle_s, dp, dd, np.round(B["finger_force"].numpy(), 2), B["palm_force"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"A": got, "B": B, "skip": sorted(sk)}, args.out)
    print("[trace] 저장", args.out, flush=True)


if __name__ == "__main__":
    main()
    app.close()
