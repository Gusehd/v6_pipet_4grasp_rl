# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""12-18 엄지 전수 탐색 (사용자 아이디어): 평가에서 못 누른 에피소드의 시작 상태를 그대로 다시 만들고, 엄지 4 관절에
고정 보정값 (규칙 push_tip + 보정) 을 무작위로 많이 줘서 눌리는 각도가 있는지 본다 -> "어떻게 해도 못 누름" / "범위 밖이면 눌림" / "범위 안에서 눌림" 분류.
4지 (16 관절) 는 checkpoint 정책 그대로. 시작 상태 = 저장된 시작 상태 표의 줄 (평가 npz 의 dr_* 값으로 찾음, env.snap_override). 엄지 = env.thumb_offset_override.
    SWEEP_SRC=<eval npz> SWEEP_R=0.3,0.6 SWEEP_PER=512 isaaclab.sh -p scripts/rsl_rl/thumb_sweep_1218.py --headless --task <task> --agent rsl_rl_rma_cfg_entry_point --checkpoint <pt> --num_envs 4096
"""

import warnings

warnings.warn(
    "scripts/reinforcement_learning/rsl_rl/play.py is deprecated. Use "
    "`./isaaclab.sh play --rl_library rsl_rl --task <TASK>` instead. "
    "Example: `./isaaclab.sh play --rl_library rsl_rl --task Isaac-Cartpole-v0`.",
    DeprecationWarning,
    stacklevel=1,
)

import argparse
import contextlib
import importlib.metadata as metadata
import os
import sys
import time

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import (
    add_launcher_args,
    get_checkpoint_path,
    launch_simulation,
    setup_preset_cli,
)
from isaaclab_tasks.utils.hydra import hydra_task_config

# local imports
import cli_args  # isort: skip

import pipet_regrasp.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)

if args_cli.video:
    args_cli.enable_cameras = True


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

# clear out sys.argv for Hydra
# The remaining arguments are the arguments that were not consumed by both this scripts
# argparser and (optionally) the external callback function. Both sides of this
# intersection are pre-fold (the callback reads the user's original sys.argv), so
# preset tokens like ``physics=NAME`` compare correctly here. Fold runs after.
remaining_args = list_intersection(remaining_args, remaining_args_env_registration)
sys.argv = [sys.argv[0]] + remaining_args

# Check for installed RSL-RL version
installed_version = metadata.version("rsl-rl-lib")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    with launch_simulation(env_cfg, args_cli):
        # grab task name for checkpoint path
        task_name = args_cli.task.split(":")[-1]
        train_task_name = task_name.replace("-Play", "")

        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # create isaac environment
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during training.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        # configure_seed must be called after runner construction so that PyTorch deterministic settings
        # do not interfere with the runner's internal initialization.
        if args_cli.deterministic:
            configure_seed(env_cfg.seed, True)
        runner.load(resume_path)

        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        # ---- 12-18 엄지 전수 탐색 ----
        import json
        import numpy as np
        u = env.unwrapped
        N, dev = u.num_envs, u.device
        src = np.load(os.environ["SWEEP_SRC"])
        radii = [float(x) for x in os.environ.get("SWEEP_R", "0.3,0.6").split(",")]
        per = int(os.environ.get("SWEEP_PER", "512"))
        n_ctrl = int(os.environ.get("SWEEP_CTRL", "8"))                  # 경우마다 정책 엄지 그대로 (재현 확인) env 수
        cases = np.where((src["btn_mm"] < 10.0) & (src["fail"] == 0))[0]   # 못 누름 (놓침·기울기·힘 실패 없이 10 mm 미만)
        if os.environ.get("SWEEP_CASES") == "pressed16":                    # 비교군: 잘 눌린 상태 16 개 (고정 시드)
            ok = np.where((src["btn_mm"] >= 10.0) & (src["fail"] == 0))[0]
            cases = np.random.default_rng(0).choice(ok, 16, replace=False)
        if (os.environ.get("SWEEP_CASES") or "").endswith(".npy"):          # 경우 목록 파일 (예: 재현 실험에서 결정적으로 못 누른 상태)
            cases = np.load(os.environ["SWEEP_CASES"])
        if os.environ.get("SWEEP_MAX"):
            cases = cases[: int(os.environ["SWEEP_MAX"])]
        # 시작 상태 = 저장된 시작 상태 표 (env_h3 _restore) 의 한 줄. 평가 npz 의 dr 값으로 그 줄 번호를 찾는다
        mk = [k for k in ("dx", "dy", "dz", "yaw_deg", "btn_k", "hand_kp", "current") if "dr_" + k in u.snap]
        tab = torch.stack([u.snap["dr_" + k].float() for k in mk], -1)
        snap_j = {}
        for cse in cases:
            v = torch.tensor([float(src["dr_" + k][cse]) for k in mk], device=dev)
            dist = (tab - v).abs().max(-1).values
            snap_j[int(cse)] = int(dist.argmin())
            if float(dist.min()) > 1e-4:
                print(f"[sweep] 경고: 경우 {cse} 시작 상태 표 일치 오차 {float(dist.min()):.2e}", flush=True)
        dr_keys = mk
        print(f"[sweep] 못 누름 {len(cases)} 개, 범위 {radii} rad, 경우당 {per} env (재현 확인 {n_ctrl}), dr {dr_keys}", flush=True)
        per_round = max(1, N // per)
        out_path = os.environ.get("SWEEP_OUT", os.path.join(os.path.dirname(resume_path), "thumb_sweep.npz"))
        res = {"case": [], "R": [], "off": [], "ctrl": [], "btn": [], "fail": [], "succ": []}
        T = int(u.max_episode_length) + 5
        armed = {"on": False}
        btn = torch.full((N,), float("nan"), device=dev); fl = btn.clone(); sc = btn.clone()
        orig = u._reset_idx

        def hooked(env_ids):
            if armed["on"]:
                ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long) if env_ids is not None else torch.arange(N, device=dev)
                ids = ids[torch.isnan(btn[ids])]
                if len(ids):
                    btn[ids] = u.btn_max[ids] * 1e3; fl[ids] = u.fail_reason[ids].float(); sc[ids] = u.success[ids].float()
            orig(env_ids)
        u._reset_idx = hooked
        t0 = time.time()
        for R in radii:
            for r0 in range(0, len(cases), per_round):
                cs = cases[r0:r0 + per_round]
                cid = np.repeat(cs, per)[:N]
                cid = np.concatenate([cid, np.full(N - len(cid), cs[0])])   # 남는 env 는 첫 경우로 채움 (결과에서 버리지 않고 그대로 씀)
                ov = {k: torch.as_tensor(src["dr_" + k][cid], device=dev, dtype=torch.float32) for k in dr_keys}
                u.snap_override = torch.as_tensor([snap_j[int(c)] for c in cid], device=dev, dtype=torch.long)
                off = (torch.rand(N, 4, device=dev) * 2 - 1) * R
                j = torch.as_tensor(np.tile(np.arange(per), len(cs))[:N].tolist() + [per] * (N - min(N, per * len(cs))), device=dev)
                ctrl = j < n_ctrl                                            # 정책 엄지 그대로
                off[j == n_ctrl] = 0.0                                       # 규칙 엄지 + 0 보정
                u.thumb_offset_override = (off, ~ctrl)
                armed["on"] = False
                if os.environ.get("SWEEP_DEBUG"):
                    print("[dbg] before", u.dr["yaw_deg"][:3].tolist(), id(u.dr["yaw_deg"]), type(u).__name__, flush=True)
                with torch.inference_mode():
                    obs, _ = env.reset()
                if os.environ.get("SWEEP_DEBUG"):
                    print("[dbg] after", u.dr["yaw_deg"][:3].tolist(), id(u.dr["yaw_deg"]), flush=True)
                dd = {k: round(float((u.dr[k].float() - ov[k]).abs().max()), 5) for k in dr_keys}
                print(f"[sweep] 시작 상태 고정 확인: 표 줄 일치 {float((u.snap_id == u.snap_override).float().mean()) * 100:.0f} %, dr 최대 차이 {dd}", flush=True)
                if os.environ.get("SWEEP_DEBUG"):
                    print("[sweep] env0 dr", {k: float(u.dr[k][0]) for k in dr_keys}, "목표", {k: float(ov[k][0]) for k in dr_keys}, flush=True)
                    break
                btn.fill_(float("nan")); fl.fill_(float("nan")); sc.fill_(float("nan"))
                armed["on"] = True
                with torch.inference_mode():
                    for it in range(T):
                        obs, _, _, _ = env.step(policy(obs))
                        if not torch.isnan(btn).any():
                            break
                armed["on"] = False
                res["case"].append(cid); res["R"].append(np.full(N, R)); res["off"].append(off.cpu().numpy()); res["ctrl"].append(ctrl.cpu().numpy())
                res["btn"].append(btn.cpu().numpy()); res["fail"].append(fl.cpu().numpy()); res["succ"].append(sc.cpu().numpy())
                b, c_ = btn.cpu().numpy(), ctrl.cpu().numpy()
                print(f"[sweep] R {R} 경우 {list(cs)} | 재현 (정책 엄지) 10 mm 도달 {np.mean(b[c_] >= 10) * 100:.0f} % | 보정 env 10 mm 도달 {np.mean(b[~c_] >= 10) * 100:.1f} % | {time.time() - t0:.0f} s", flush=True)
                np.savez(out_path, **{k: np.concatenate(v) for k, v in res.items()})
        # 요약: 경우마다 (재현 여부, 범위별 눌린 보정 비율, 눌린 보정 중 가장 작은 최대 관절 보정)
        d = {k: np.concatenate(v) for k, v in res.items()}
        pressed = (d["btn"] >= 10.0) & (d["fail"] == 0)
        summ = []
        for cse in cases:
            m = d["case"] == cse
            row = {"case": int(cse), "repro_unpressed": float(1 - pressed[m & d["ctrl"]].mean()) if (m & d["ctrl"]).any() else None}
            for R in radii:
                mr = m & (d["R"] == R) & ~d["ctrl"]
                pr = pressed & mr
                row[f"press_frac_R{R}"] = float(pr.mean() / max(mr.mean(), 1e-9)) if mr.any() else None
                row[f"min_maxdeg_R{R}"] = float(np.degrees(np.abs(d["off"][pr]).max(-1).min())) if pr.any() else None
            summ.append(row)
            print("[sweep] " + json.dumps(row), flush=True)
        json.dump(summ, open(out_path.replace(".npz", ".json"), "w"), indent=1)
        print(f"[sweep] 끝 -> {out_path}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
