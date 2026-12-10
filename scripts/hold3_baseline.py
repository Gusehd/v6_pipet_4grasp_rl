"""skill 2 기준선 (2026-12-07): skill 1 (B) 로 재파지한 뒤 규칙으로 엄지·검지를 떼면 노즐이 얼마나 밀리나, 그 뒤 3지가 행동 0 으로 외력을 얼마나 버티나.

단계 (env 마다): B 정책 8 초 -> 엄지·검지 목표각을 1 초 동안 B 시작 때 값 (규칙 3지 자세 g_h0) 으로 되돌림 -> 1 초 대기 -> 외력 2 초 (행동 0).
외력은 피펫 root (= 노즐 끝) 에 world 좌표로: 꽂기 = 피펫 축 위쪽, 돌리기 = 축 둘레 토크, 옆 = 축에 수직. env 를 크기별 묶음으로 나눈다.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/hold3_baseline.py --headless --num_envs 1024 --checkpoint <B model.pt> --out logs/regrasp/hold3_baseline.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Regrasp-G1All-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--release_s", type=float, default=1.0)
parser.add_argument("--settle_s", type=float, default=1.0)
parser.add_argument("--force_s", type=float, default=2.0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402
import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.click import quat_apply  # noqa: E402

# (이름, 종류, 크기): 종류 axial [N] / twist [N·m] / lateral [N]
GROUPS = [("none", "axial", 0.0), ("axial 2N", "axial", 2.0), ("axial 5N", "axial", 5.0), ("axial 10N", "axial", 10.0), ("axial 15N", "axial", 15.0),
          ("twist 0.02", "twist", 0.02), ("twist 0.05", "twist", 0.05), ("lateral 2N", "lateral", 2.0), ("lateral 5N", "lateral", 5.0)]


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    txt = open(os.path.join(os.path.dirname(args.checkpoint), "params", "env.yaml"), encoding="utf-8").read()
    for k in ("delta_max_rad", "g_range_rad", "g_s", "g_hold_s", "g_tol_mm", "g_tol_deg", "action_ema"):
        setattr(cfg, k, float(re.search(r"^%s: ([-\d.eE]+)$" % k, txt, re.M).group(1)))
    cfg.h3_resample_s = 1e4                                              # 외란 자동 재추첨 끔 (아래서 직접 준다)
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    u = env.unwrapped
    ac = load_cfg_from_registry(args.task, "rsl_rl_rma_cfg_entry_point")
    runner = OnPolicyRunner(env, ac.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    N, dev, dt = u.num_envs, u.device, u.step_dt
    n_rel, n_set, n_f = (int(round(x / dt)) for x in (args.release_s, args.settle_s, args.force_s))
    extra = n_rel + n_set + n_f + 2
    u.cfg.g_eval_r_mm = 5.0
    u.set_eval(True)
    zero = torch.zeros(N, int(u.cfg.action_space), device=dev)
    grp = torch.arange(N, device=dev) % len(GROUPS)

    def pose():
        p, q = u.nozzle_in_base()
        ax = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3))
        return p.clone(), ax.clone()

    with torch.inference_mode():
        obs, _ = env.reset()
        assert u.k_end + extra < u.n_policy, "에피소드를 늘릴 자리가 없다 (k_end %d + %d >= n_policy %d)" % (u.k_end, extra, u.n_policy)
        u.k_end += extra                                                 # 재파지 끝에 종료하지 않게
        for _ in range(u.n_short - 1):
            obs, *_ = env.step(policy(obs))
        alive0 = u.fail_reason == 0
        ok1 = alive0 & (u.g_e < 2.0) & (u.g_th < 5.0)
        p0, a0 = pose()
        ht0 = u.hand_target.clone()
        dead1 = torch.zeros(N, dtype=torch.bool, device=dev)
        # 엄지·검지 (손 관절 0-7) 를 g_h0 로 천천히 되돌린다. 나머지는 지금 목표 그대로 (행동 0 = 목표 변화 0)
        for i in range(n_rel):
            s = (i + 1) / n_rel
            u.hand_target[:, 0:8] = ht0[:, 0:8] + (u.g_h0[:, 0:8] - ht0[:, 0:8]) * s
            obs, *_ = env.step(zero)
            dead1 |= u.failed
        for _ in range(n_set):
            obs, *_ = env.step(zero)
            dead1 |= u.failed
        p1, a1 = pose()
        ff1 = u.finger_force().clone()
        # 외력
        kind = [GROUPS[int(g)][1] for g in grp]
        mag = torch.tensor([GROUPS[int(g)][2] for g in grp], device=dev)
        is_ax = torch.tensor([k == "axial" for k in kind], device=dev)
        is_tw = torch.tensor([k == "twist" for k in kind], device=dev)
        is_la = torch.tensor([k == "lateral" for k in kind], device=dev)
        side = torch.nn.functional.normalize(torch.cross(a1, torch.randn(N, 3, device=dev), dim=-1), dim=-1)
        u.w_force[:] = (is_ax[:, None] * a1 + is_la[:, None] * side) * mag[:, None]
        u.w_torque[:] = is_tw[:, None] * a1 * mag[:, None]
        dead2 = dead1.clone()
        for _ in range(n_f):
            obs, *_ = env.step(zero)
            dead2 |= u.failed
        p2, a2 = pose()
        alive2 = ~dead2

    def change(pa, aa, pb, ab):
        d = (pb - pa) * 1e3
        axial = (d * aa).sum(-1)
        lat = (d - axial[:, None] * aa).norm(dim=-1)
        tilt = torch.rad2deg(torch.acos((aa * ab).sum(-1).clamp(-1, 1)))
        return lat, tilt, axial

    l1, t1, x1 = change(p0, a0, p1, a1)
    l2, t2, x2 = change(p1, a1, p2, a2)
    q = lambda x: "%5.2f / %5.2f / %5.2f" % tuple(float(x.quantile(p)) for p in (0.5, 0.9, 0.99))     # noqa: E731
    print("[hold3] 재파지 성공 (끝에 2 mm, 5 deg 안) %d / %d" % (int(ok1.sum()), N))
    print("[hold3] 떼기·대기 중 실패 %d / %d" % (int((dead1 & ok1).sum()), int(ok1.sum())))
    ok1 = ok1 & ~dead1
    print("[hold3] 엄지·검지 떼기 (%.1f s) + 대기 (%.1f s) 뒤 노즐 변화, 중앙 / p90 / p99:" % (args.release_s, args.settle_s))
    print("        옆 %s mm | 기울기 %s deg | 축 방향 %s mm | 엄지·검지 힘 중앙 %.2f / %.2f N" % (q(l1[ok1]), q(t1[ok1]), q(x1[ok1].abs()), float(ff1[ok1, 0].median()), float(ff1[ok1, 1].median())))
    print("[hold3] 외력 %.1f s (행동 0) 동안 노즐 변화 (떼기 뒤 자세 기준), 중앙 / p90 / p99, 그리고 실패:" % args.force_s)
    for gi, (name, _, _) in enumerate(GROUPS):
        g = ok1 & (grp == gi)
        if not bool(g.any()):
            continue
        a = g & alive2
        fail = 1.0 - float(a.sum()) / float(g.sum())
        print("        %-11s 옆 %s mm | 기울기 %s deg | 축 %s mm | 실패 %4.1f %% (n=%d)" % (name, q(l2[a]), q(t2[a]), q(x2[a].abs()), 100 * fail, int(g.sum())))
    np.savez(args.out, grp=grp.cpu().numpy(), ok1=ok1.cpu().numpy(), alive2=alive2.cpu().numpy(), l1=l1.cpu().numpy(), t1=t1.cpu().numpy(), x1=x1.cpu().numpy(),
             l2=l2.cpu().numpy(), t2=t2.cpu().numpy(), x2=x2.cpu().numpy(), ff1=ff1.cpu().numpy(), groups=np.array([g[0] for g in GROUPS]))
    print("[hold3] 저장", args.out)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
