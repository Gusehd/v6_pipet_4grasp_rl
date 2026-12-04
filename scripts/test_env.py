"""L4 env 확인: 리셋 뒤 모든 env 가 같은 상태인지, 랜덤 행동으로 에피소드가 돌아가는지, baseline (residual 모드 + 행동 0).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/test_env.py --headless --num_envs 64 --mode random --episodes 2
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/test_env.py --headless --num_envs 256 --mode baseline --episodes 1
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="grasp3_press env 확인")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--mode", choices=["random", "baseline", "zero_delta"], default="random")
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--heat", type=float, default=0.0)
parser.add_argument("--click_mode", default=None, help="script / policy (env_cfg click_mode)")
parser.add_argument("--view", default="button", help="영상 카메라 뷰 (env_cfg.VIEWS: button, side, wide)")
parser.add_argument("--cfg", default="Grasp3PressEnvCfg", help="env_cfg 의 설정 class 이름 (예: Grasp3PressR8EnvCfg = 내려오기 + 기운 받침)")
parser.add_argument("--set", nargs="*", default=[], help="env_cfg 값 바꾸기: 이름=값 (숫자)")
parser.add_argument("--video", default=None, help="영상 저장 폴더 (env 0, 손 가까이). --num_envs 1 권장")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.demo import REPO  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_cfg import Grasp3PressEnvCfg  # noqa: E402


def main():
    import pipet_regrasp.tasks.grasp3_press.env_cfg as _ec
    cfg = getattr(_ec, args.cfg)()
    for kv in args.set:
        k_, v_ = kv.split("=")
        _ec.set_value(cfg, k_, v_)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.rewards.heat_lambda = args.heat
    if args.click_mode:
        cfg.click_mode = args.click_mode
    if args.mode == "baseline":
        cfg.action_mode = "residual"
    if args.video:                                                       # 손 클로즈업 (env_cfg viewer 대신)
        from pipet_regrasp.tasks.grasp3_press.env_cfg import VIEWS
        cfg.viewer.eye, cfg.viewer.lookat = VIEWS[args.view]
    env = gym.make("Pipet-Grasp3Press-Direct-v0", cfg=cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        from pipet_regrasp.video_overlay import OverlayVideo                 # 화면 + 촉각 센서·버튼 깊이 패널 (2026-11-20)
        env = OverlayVideo(env, args.video, int(env.unwrapped.max_episode_length) * args.episodes - 1, name="baseline_" + args.view)
    u = env.unwrapped
    obs, _ = env.reset()
    o = obs["policy"]
    spread = (o - o[0:1]).abs().max().item()
    print("리셋 뒤 관측 env 간 최대 차이 %.2e, 관측 차원 %d, NaN %s" % (spread, o.shape[1], bool(torch.isnan(o).any())))
    n_ep_steps = int(u.max_episode_length)
    print("에피소드 정책 step %d (정책 구간 %d), 물리 dt %.4f, decimation %d" % (n_ep_steps, u.n_policy, u.physics_dt, u.cfg.decimation))
    logs, t0, steps, rew_sum = [], time.time(), 0, torch.zeros(u.num_envs, device=u.device)
    finished = 0
    while finished < args.episodes * u.num_envs and steps < n_ep_steps * (args.episodes + 2):
        if args.mode == "random":
            a = torch.rand(u.num_envs, int(u.cfg.action_space), device=u.device) * 2 - 1
        else:
            a = torch.zeros(u.num_envs, int(u.cfg.action_space), device=u.device)
        obs, r, term, trunc, ext = env.step(a)
        rew_sum += r
        steps += 1
        d = term | trunc
        if bool(d.any()):
            finished += int(d.sum())
            if "log" in u.extras:
                lg = dict(u.extras["log"])
                lg["n"] = int(d.sum())
                lg["step"] = steps
                logs.append(lg)
        assert not torch.isnan(obs["policy"]).any(), "관측 NaN"
    wall = time.time() - t0
    print("정책 step %d, %.1f s, %.0f env-step/s" % (steps, wall, steps * u.num_envs / wall))
    tot = sum(l["n"] for l in logs)
    agg = {k: sum(l[k] * l["n"] for l in logs) / max(1, tot) for k in logs[0] if k not in ("n", "step")} if logs else {}
    print("끝난 에피소드 %d, 평균:" % tot, json.dumps({k: round(v, 4) for k, v in agg.items()}, ensure_ascii=False))
    print("에피소드 보상 합 평균 (마지막 상태 기준) %.3f" % float(rew_sum.mean()))
    out = os.path.join(REPO, "logs", "test_env_%s.json" % args.mode)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "obs_spread_after_reset": spread, "episodes": tot, "mean": agg, "batches": logs}, f,
                  ensure_ascii=False, indent=1)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
