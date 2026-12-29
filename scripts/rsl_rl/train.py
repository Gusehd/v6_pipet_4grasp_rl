# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

import warnings

warnings.warn(
    "scripts/reinforcement_learning/rsl_rl/train.py is deprecated. Use "
    "`./isaaclab.sh train --rl_library rsl_rl --task <TASK>` instead. "
    "Example: `./isaaclab.sh train --rl_library rsl_rl --task Isaac-Cartpole-v0`.",
    DeprecationWarning,
    stacklevel=1,
)

import argparse
import contextlib
import importlib.metadata as metadata
import logging
import os
import platform
import sys
import time
from datetime import datetime

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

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

logger = logging.getLogger(__name__)

import pipet_regrasp.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

RSL_RL_VERSION = "5.0.1"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--eval_interval", type=int, default=0, help="학습 몇 회마다 결정적 정책 평가 (0 = 안 함). pipet_regrasp/rl/train_eval.py")
parser.add_argument("--eval_video", action="store_true", default=False, help="평가 때 env 0 영상을 찍어 <run>/videos/eval 과 wandb 에 올린다")
parser.add_argument("--eval_view", type=str, default="button", help="평가 영상 카메라 뷰 (env_cfg.VIEWS)")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)

if args_cli.video or args_cli.eval_video:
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
# intersection share the same token vocabulary (the callback reads the user's
# original sys.argv), so preset tokens like ``physics=NAME`` compare correctly.
remaining_args = list_intersection(remaining_args, remaining_args_env_registration)
sys.argv = [sys.argv[0]] + remaining_args

# -- check RSL-RL version ----------------------------------------------------
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    with launch_simulation(env_cfg, args_cli):
        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
        agent_cfg.max_iterations = (
            args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
        )

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        # For distributed training, launch_simulation() already resolved the
        # correct per-rank device; only apply a CLI --device override for
        # non-distributed runs (the default "cuda:0" would clobber the
        # per-rank device otherwise).
        if not args_cli.distributed:
            env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        # check for invalid combination of CPU device with distributed training
        if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
            raise ValueError(
                "Distributed training is not supported when using CPU device. "
                "Please use GPU device (e.g., --device cuda) for distributed training."
            )

        # multi-gpu training configuration
        if args_cli.distributed:
            global_rank = int(os.getenv("RANK", "0"))
            # env_cfg.sim.device is resolved by launch_simulation() which
            # accounts for CUDA_VISIBLE_DEVICES restrictions.
            agent_cfg.device = env_cfg.sim.device

            # use global rank for seed diversity across all nodes
            seed = agent_cfg.seed + global_rank
            env_cfg.seed = seed
            agent_cfg.seed = seed

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Logging experiment in directory: {log_root_path}")
        # specify directory for logging runs: {time-stamp}_{run_name}
        log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
        # change it (see PR #2346, comment-2819298849)
        print(f"Exact experiment name requested from command line: {log_dir}")
        if agent_cfg.run_name:
            log_dir += f"_{agent_cfg.run_name}"
        log_dir = os.path.join(log_root_path, log_dir)

        # set the IO descriptors export flag if requested
        if isinstance(env_cfg, ManagerBasedRLEnvCfg):
            env_cfg.export_io_descriptors = args_cli.export_io_descriptors
        else:
            logger.warning(
                "IO descriptors are only supported for manager based RL environments."
                " No IO descriptors will be exported."
            )

        # set the log directory for the environment (works for all environment types)
        env_cfg.log_dir = log_dir

        # create isaac environment
        if args_cli.eval_video and hasattr(env_cfg, "viewer"):
            from pipet_regrasp.tasks.grasp3_press.env_cfg import VIEWS
            env_cfg.viewer.eye, env_cfg.viewer.lookat = VIEWS[args_cli.eval_view]
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if (args_cli.video or args_cli.eval_video) else None)

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # save resume path before creating a new log_dir
        if agent_cfg.resume or agent_cfg.class_name == "DistillationRunner":
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "train"),
                "step_trigger": lambda step: step % args_cli.video_interval == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during training.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        start_time = time.time()

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # create runner from rsl-rl
        if agent_cfg.logger == "wandb":                                 # wandb 는 핵심 차트만, pipet_rl 이름으로 (2026-11-20)
            from pipet_regrasp.rl.wandb_core import install as install_wandb_core
            install_wandb_core()
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        # configure_seed must be called after runner construction so that PyTorch deterministic settings
        # do not interfere with the runner's internal initialization.
        if args_cli.deterministic:
            configure_seed(env_cfg.seed, True)
        # write git state to logs
        runner.add_git_repo_to_log(__file__)
        # load the checkpoint
        if agent_cfg.resume or agent_cfg.class_name == "DistillationRunner":
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            # load previously trained model
            runner.load(resume_path)
            # 12-17 RESUME_LR=1: 이어 학습할 때 checkpoint 의 optimizer 학습률을 그대로 쓴다.
            # rsl_rl 은 alg.learning_rate 를 cfg 값 (1e-3) 으로 두어, adaptive 스케줄이 첫 minibatch 뒤 lr 을 1e-3 으로 되돌린다.
            # P4H_r model_7350 은 lr 1e-5 에서 저장됐다 -> 이어 학습하면 100 배 점프 (P4Hs 첫 value loss 72346, 100 회 만에 붕괴).
            if os.environ.get("RESUME_LR", "0") == "1" and agent_cfg.class_name == "OnPolicyRunner":
                lr_ck = runner.alg.optimizer.param_groups[0]["lr"]
                print(f"[RESUME_LR] alg.learning_rate {runner.alg.learning_rate} -> checkpoint lr {lr_ck}", flush=True)
                runner.alg.learning_rate = lr_ck
            # 12-21 INIT_STD=x: 이어 학습할 때 행동 노이즈 std 를 x 로 되돌린다 (기본 끔).
            # t3cs2 7999 는 std 0.04 (처음 0.5, entropy_coef 0 이라 계속 줄어듦) -> 복귀처럼 새 행동을 찾아볼 탐색이 없음.
            s0 = os.environ.get("INIT_STD")
            if s0:
                import math
                import torch
                with torch.no_grad():
                    for n, p in runner.alg.actor.named_parameters():
                        if n.endswith("log_std_param"):
                            print(f"[INIT_STD] {n} mean {p.exp().mean().item():.4f} -> {s0}", flush=True); p.fill_(math.log(float(s0)))
                        elif n.endswith("std_param"):
                            print(f"[INIT_STD] {n} mean {p.mean().item():.4f} -> {s0}", flush=True); p.fill_(float(s0))

        # dump the configuration into log-directory
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

        # run training
        try:
            if args_cli.eval_interval > 0:                               # 끊어 돌리며 사이사이 결정적 정책 평가 (+ 영상)
                from pipet_regrasp.rl.train_eval import learn_with_eval
                learn_with_eval(runner, env, agent_cfg.max_iterations, args_cli.eval_interval,
                                os.path.join(log_dir, "videos", "eval") if args_cli.eval_video else None, view=args_cli.eval_view)
            else:
                # 12-17 CRITIC_WARMUP=N: 보상을 바꿔 이어 학습할 때 처음 N 회는 가치 머리 (critic.value) 만 학습, actor (몸통 포함) 고정.
                # P4Hs 를 P4Hr 7350 에서 이어 학습하자 첫 value loss 72346 (새 critic 으로 시작한 Spark 는 82) 이고 100 회 만에 엄지가 안 누르게 무너짐.
                # RmaCritic 은 actor 몸통을 같이 쓰므로 큰 가치 오차의 기울기가 정책 몸통을 직접 흔든다.
                nwarm = int(os.environ.get("CRITIC_WARMUP", "0"))
                if nwarm > 0:
                    alg = runner.alg
                    frozen = [p for p in alg.actor.parameters() if p.requires_grad]
                    for p in frozen:
                        p.requires_grad_(False)
                    lr0 = alg.learning_rate
                    sched = alg.schedule
                    alg.schedule = "fixed"                               # KL 이 0 이라 adaptive 면 lr 이 상한까지 오름
                    print(f"[CRITIC_WARMUP] {nwarm} 회 가치 머리만 학습 (actor {len(frozen)} 텐서 고정, lr {lr0})", flush=True)
                    runner.learn(num_learning_iterations=nwarm, init_at_random_ep_len=True)
                    for p in frozen:
                        p.requires_grad_(True)
                    alg.schedule, alg.learning_rate = sched, lr0
                    for g in alg.optimizer.param_groups:
                        g["lr"] = lr0
                    print("[CRITIC_WARMUP] 끝 -> actor 학습 켬", flush=True)
                    runner.learn(num_learning_iterations=agent_cfg.max_iterations - nwarm, init_at_random_ep_len=False)
                else:
                    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
            print(f"Training time: {round(time.time() - start_time, 2)} seconds")
            # close the simulator
            env.close()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
