"""3지 (중지·약지·소지 12 관절) 목표만 바꿔 노즐을 xy 로 얼마나 옮길 수 있나 (정책 없이 무작위 상수 오프셋, 2026-12-04).

규칙 동작으로 'ready' (팁 위에서 다시 쥔 뒤) 까지 간 다음 팔을 멈추고, env 마다 다른 오프셋을 2 초에 걸쳐 넣고 2 초 기다린다.
앞 1/8 env 는 오프셋 0 (저절로 흐르는 양).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/insert_reach.py --headless --num_envs 2048 --amp 0.3
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--amp", type=float, default=0.3, help="관절 오프셋 최대 [rad]")
parser.add_argument("--out", default="logs/insert/reach.npz")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm, quat_apply  # noqa: E402
from pipet_regrasp.demo import smooth  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_insert import MARKS  # noqa: E402


def main():
    task = "Pipet-Insert-Rule-Direct-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    cfg.dr_pos_xy_m, cfg.dr_pos_z_m, cfg.dr_yaw_deg = 0.005, 0.003, 5.0
    cfg.dr_hand_kp, cfg.dr_current = (0.9, 1.1), (0.9, 1.1)
    cfg.residual_max_rad = args.amp
    u = gym.make(task, cfg=cfg).unwrapped
    N, dev = u.num_envs, u.device
    na = int(u.cfg.action_space)
    assert na == 12, na
    kr = u.k_of(MARKS["ready"])
    u.arm_stop = kr * u.cfg.decimation - u.ext0
    g = torch.Generator(device=dev).manual_seed(0)
    off = torch.rand(N, na, device=dev, generator=g) * 2 - 1
    off = off * torch.rand(N, 1, device=dev, generator=g)                # 작은 것부터 큰 것까지
    off[: N // 8] = 0.0

    def state():
        p, q = u.nozzle_in_base()
        ax = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3))
        return p.clone(), ax.clone(), pipette_in_palm(u)[0].norm(dim=-1).clone(), u.finger_force().clone()
    with torch.inference_mode():
        u.reset()
        z = torch.zeros(N, na, device=dev)
        for _ in range(kr):
            u.step(z)
        s0 = state()
        nr = int(2.0 / u.step_dt)
        for i in range(nr * 2):
            u.step(off * smooth((i + 1) / nr))
        s1 = state()
    a = [x.cpu().numpy() for x in s0 + s1]
    np.savez(args.out, off=off.cpu().numpy() * args.amp, p0=a[0], ax0=a[1], d0=a[2], f0=a[3], p1=a[4], ax1=a[5], d1=a[6], f1=a[7])
    t0, t1 = (np.degrees(np.arccos(np.clip(a[i][:, 2], -1, 1))) for i in (1, 5))
    good = (a[2] < 0.2) & (t0 < 20)
    held = good & (a[6] < 0.2) & (t1 < 35)
    d = (a[4] - a[0]) * 1e3
    base = np.arange(N) < N // 8
    print("[reach] ready 에서 잘 쥔 env %d / %d" % (good.sum(), N))
    r0 = np.linalg.norm(d[held & base][:, :2], axis=-1)
    print("[reach] 오프셋 0: 4 초 뒤 들고 있음 %.0f %%, 노즐 xy 흐름 p50/p90 %.1f / %.1f mm" % (100 * held[base].sum() / good[base].sum(), *np.percentile(r0, [50, 90])))
    m = held & ~base
    print("[reach] 오프셋 ± %.2f rad: 들고 있음 %.0f %%" % (args.amp, 100 * m.sum() / (good & ~base).sum()))
    r = np.linalg.norm(d[m][:, :2], axis=-1)
    print("[reach] 노즐 xy 이동 p50/p90/max %.1f / %.1f / %.1f mm, z 이동 p50 |%.1f| mm, 기울기 변화 p50 %.1f deg" % (*np.percentile(r, [50, 90]), r.max(), np.median(np.abs(d[m][:, 2])),
          np.median(np.degrees(np.arccos(np.clip((a[1][m] * a[5][m]).sum(-1), -1, 1))))))
    ang = np.degrees(np.arctan2(d[m][:, 1], d[m][:, 0])) % 360
    for lo in range(0, 360, 45):
        s = (ang >= lo) & (ang < lo + 45)
        print("[reach]   방향 %3d-%3d deg: %4d 개, 이동 p50 %.1f, p90 %.1f mm, 5 mm 넘음 %d, 10 mm 넘음 %d" % (
            lo, lo + 45, s.sum(), *(np.percentile(r[s], [50, 90]) if s.any() else (0, 0)), (r[s] > 5).sum(), (r[s] > 10).sum()))


if __name__ == "__main__":
    main()
    app.close()
