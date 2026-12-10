"""P4G 원인 분리 (2026-12-09 23:40): 행동 0 (손 목표 그대로 = 시작 자세 유지) 으로 P4G env 를 한 에피소드 돌려
외력·몸통 외란 조합별로 성공·밀림을 잰다. 정책이 스스로 피펫을 옮기는지, 시작 상태·env 가 그런지 가른다.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4g_zero_probe.py --headless --num_envs 256
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp4Press-P4G-Direct-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--force", default="0.1,0.1")
parser.add_argument("--h3", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.p4f_force_n = tuple(float(x) for x in args.force.split(","))
    cfg.h3_on_prob = args.h3
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    N, dev = u.num_envs, u.device
    env.reset()
    zero = torch.zeros(N, int(u.cfg.action_space), device=dev)
    T = int(u.max_episode_length) - 2
    mm, dg, succ, drop = [], [], torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
    for t in range(T):
        _, _, term, trunc, _ = env.step(zero)
        mm.append(u.pose_err_mm.clone()); dg.append(u.pose_err_deg.clone())
        succ |= u.success.bool()
        drop |= term.bool() & ~u.success.bool()
        if t % 20 == 0:
            print(f"[zero] t={t * u.step_dt:.2f}s 오차 중앙 {u.pose_err_mm.median():.1f} mm {u.pose_err_deg.median():.1f}°  ck_slip 중앙 {u.ck_now_slip.median():.2f}  finger_force 평균 {u.finger_force().mean(0).cpu().numpy().round(2)}", flush=True)
        if bool((term | trunc).all()):
            break
    mm, dg = torch.stack(mm), torch.stack(dg)
    print(f"[zero] force {args.force} h3 {args.h3}: 성공 {succ.float().mean() * 100:.1f} %, 끝남(실패) {drop.float().mean() * 100:.1f} %, "
          f"오차 최대 중앙 {mm.max(0).values.median():.1f} mm {dg.max(0).values.median():.1f}°, 끝 오차 중앙 {mm[-1].median():.1f} mm", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
