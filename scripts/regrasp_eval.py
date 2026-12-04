"""재파지 정책 평가 (결정적 정책, 평가용 시작 상태, 목표 반경 고정). --checkpoint 가 없으면 행동 0 (기준).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_eval.py --headless --task Pipet-Regrasp-G1-Direct-v0 --num_envs 1024 [--checkpoint <model.pt>] [--r 5] [--traj out.npz]
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Regrasp-G1-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--r", type=float, nargs="*", default=[5.0], help="목표 반경 [mm] (여러 개면 차례로)")
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--traj", default=None, help="첫 반경의 궤적을 npz 로 (영상용)")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.rl.train_eval import eval_episode  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    u = env.unwrapped
    if args.checkpoint:
        ac = load_cfg_from_registry(args.task, "rsl_rl_rma_cfg_entry_point")
        runner = OnPolicyRunner(env, ac.to_dict(), log_dir=None, device=args.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=u.device)
    else:
        policy = lambda obs: torch.zeros(u.num_envs, int(u.cfg.action_space), device=u.device)     # noqa: E731
    print("[eval] %s %s" % (args.task, args.checkpoint or "행동 0"))
    for i, r in enumerate(args.r):
        u.cfg.g_eval_r_mm = r
        res = [eval_episode(env, policy) for _ in range(args.rounds)]
        a = {k: float(np.nanmean([x[k] for x in res])) for k in res[0]}
        print("[eval] 목표 반경 %g mm, 에피소드 %d: 성공 %.1f %% | 1/2/3/5 mm %.1f / %.1f / %.1f / %.1f %% | 시작 %.1f mm, 끝 %.2f mm (p90 %.1f), 최소 %.2f mm, 기울기 %.1f deg | 놓침 %.1f 기울기 %.1f 힘 %.1f %% | 시간 %.1f s, 높이 %.1f mm, 토크합 %.2f" % (
            r, sum(x["eval/n"] for x in res), 100 * a["eval/success"], *(100 * a["eval/g_ok%d" % q] for q in (1, 2, 3, 5)), a["eval/g_start_mm"], a.get("eval/g_end_mm", np.nan), a.get("eval/g_end_mm_p90", np.nan),
            a.get("eval/g_min_mm", np.nan), a.get("eval/g_end_deg", np.nan), 100 * a["eval/fail_drop"], 100 * a["eval/fail_tilt"], 100 * a["eval/fail_force"], a.get("eval/g_time_s", np.nan), a.get("eval/g_dz_mm", np.nan), a["eval/torque_sum_nms"]), flush=True)
    if args.traj:
        u.cfg.g_eval_r_mm = args.r[0]
        u.set_eval(True)
        rec = {k: [] for k in ("q", "noz", "nozq", "pipj", "tgt", "e", "th", "tact")}
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(u.n_short - 1):
                obs, *_ = env.step(policy(obs))
                n, nq = u.nozzle_in_base()
                for k, v in (("q", u.robot.data.joint_pos.torch), ("noz", n), ("nozq", nq), ("pipj", u.pip.data.joint_pos.torch), ("tgt", u.g_tgt), ("e", u.g_e), ("th", u.g_th),
                             ("tact", (u.tact_ema > u.tactile_thr).float())):
                    rec[k].append(v.cpu().numpy().astype(np.float32).copy())
        np.savez(args.traj, **{k: np.stack(v) for k, v in rec.items()}, dt=u.step_dt, center=u.center.cpu().numpy())
        print("[eval] 궤적", args.traj)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
