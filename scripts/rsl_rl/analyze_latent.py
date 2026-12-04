# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RMA latent z 분석 (2026-11-21 사용자: z 가 정말 의미 있는 latent 인지).

1 단계 (teacher) checkpoint: z = tanh(인코더(특권 관측 15)). 2 단계 (student) checkpoint 를 주면 ẑ = tanh(adapter(관절 이력)) 도 본다.
  (1) z 통계: 차원별 표준편차, 포화 (|z| > 0.95) 비율, PCA 로 본 유효 차원 수, 에피소드 안 / 에피소드 사이 변화
  (2) 정보: z 에서 특권 관측 15 개를 되읽을 수 있나 (선형 probe, 비선형 probe = random feature ridge). 시간만으로 맞힌 것과 비교
      (특권 값은 시간에 따라 변하므로 z 가 '지금 몇 초인지' 만 담아도 R² 가 나온다 -> 시간만 쓴 probe 를 기준선으로)
  (3) 쓰임: z 를 0 / 평균 / 다른 env 것으로 바꾸면 성공률·토크가 어떻게 변하나, 행동이 얼마나 달라지나
  (4) 2 단계: ẑ 가 z 를 얼마나 따라가나 (차원별 상관·R², 시간에 따른 오차), ẑ 로 돌린 성공률
결과: <run 폴더>/latent/report.json, *.png

    isaaclab.sh -p scripts/rsl_rl/analyze_latent.py --task <task> --agent rsl_rl_rma_cfg_entry_point --headless --num_envs 1024 \
        --checkpoint <전체 경로/model_999.pt>  [학습 때 env 인자]
    2 단계: --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint <student model>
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

        import json

        import numpy as np

        u = env.unwrapped
        N, dev = u.num_envs, u.device
        alg = runner.alg
        student = getattr(alg, "student", None) if agent_cfg.class_name == "DistillationRunner" else None
        actor = alg.teacher if student is not None else alg.actor
        actor.eval()
        PRIV = ["pip_x", "pip_y", "pip_z", "pip_qx", "pip_qy", "pip_qz", "pip_qw", "btn_trigger", "btn_ejector",
                "thumb_dx", "thumb_dy", "thumb_dz", "log_btn_k", "log_hand_kp", "current"]
        EVERY = 3                                                           # 기록 간격 [정책 step]

        def act(obs, z):
            return actor.distribution.deterministic_output(actor.mlp(actor.policy_input(obs, z)))

        cur = {}
        orig = u._reset_idx

        def hooked(env_ids):
            if cur.get("on"):
                ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
                ids = ids[torch.isnan(cur["success"][ids])]
                if len(ids):
                    cur["success"][ids] = u.success[ids].float()
                    cur["btn_mm"][ids] = u.btn_max[ids] * 1e3
                    cur["hold_s"][ids] = u.hold_max[ids].float() * u.physics_dt
                    cur["torque_sum"][ids] = u.ep_tau_sum[ids]
                    cur["torque_peak"][ids] = u.ep_tau_peak[ids].max(-1).values
                    cur["fail"][ids] = u.fail_reason[ids].float()
            orig(env_ids)

        u._reset_idx = hooked
        g = torch.Generator(device="cpu").manual_seed(0)
        perm = torch.randperm(N, generator=g).to(dev)

        def rollout(mode, z_mean=None, log=False):
            cur.clear()
            cur.update({k: torch.full((N,), float("nan"), device=dev) for k in ("success", "btn_mm", "hold_s", "torque_sum", "torque_peak", "fail")})
            cur["on"] = False
            with torch.inference_mode():                                     # 앞 rollout 의 텐서가 inference 텐서라 reset 도 같은 모드에서
                obs, _ = env.reset()
            cur["on"] = True
            data = {k: [] for k in ("priv", "z", "zh", "k", "da")}
            with torch.inference_mode():
                for step in range(int(u.max_episode_length) + 2):
                    z = actor.encode(obs)
                    zh = student.latent(obs) if student is not None else None
                    zu = {"teacher": z, "zero": torch.zeros_like(z), "mean": z_mean.expand_as(z) if z_mean is not None else z,
                          "shuffle": z[perm], "student": zh}[mode]
                    a = act(obs, zu)
                    if log and step % EVERY == 0 and step < int(u.max_episode_length):
                        live = torch.isnan(cur["success"])                       # 아직 첫 에피소드 중인 env 만
                        data["priv"].append(obs["priv"].clone()); data["z"].append(z.clone())
                        data["zh"].append(zh.clone() if zh is not None else torch.zeros(0))
                        data["k"].append(torch.where(live, u.episode_length_buf, -1).clone())
                        data["da"].append((act(obs, z) - act(obs, z[perm])).abs().mean(-1))
                    obs, _, _, _ = env.step(a)
                    if not bool(torch.isnan(cur["success"]).any()):
                        break
            res = {k: float(torch.nanmean(v)) for k, v in cur.items() if k not in ("on", "fail")}
            res["n"] = int((~torch.isnan(cur["success"])).sum())
            res["fail_frac"] = float((cur["fail"] > 0).float().mean())
            if log:
                return res, {k: torch.stack(v).cpu().numpy() for k, v in data.items() if len(v) and v[0].numel()}
            return res

        main_mode = "student" if student is not None else "teacher"
        abl = {}
        abl["teacher"], D = rollout("teacher", log=True)
        valid = D["k"] >= 0                                                 # (T, N)
        Z, P, K = D["z"][valid], D["priv"][valid], D["k"][valid].astype(float)
        z_mean = torch.tensor(Z.mean(0), dtype=torch.float32, device=dev)[None]
        for m in ("zero", "mean", "shuffle") + (("student",) if student is not None else ()):
            abl[m] = rollout(m, z_mean=z_mean)
            print("[latent] %-8s %s" % (m, {k: round(v, 3) for k, v in abl[m].items()}))
        print("[latent] %-8s %s" % ("teacher", {k: round(v, 3) for k, v in abl["teacher"].items()}))

        # ---- (1) z 통계 ----
        T_, N_, L = D["z"].shape
        zz = np.where(valid[..., None], D["z"], np.nan)
        within = np.nanmean(np.nanstd(zz, axis=0), axis=0)                  # 에피소드 안 (시간) 표준편차
        between = np.nanstd(np.nanmean(zz, axis=0), axis=0)                 # 에피소드 사이 (env 평균끼리) 표준편차
        Zc = Z - Z.mean(0)
        ev = np.linalg.svd(Zc, compute_uv=False) ** 2
        ev = ev / ev.sum()
        stats = {"std": Z.std(0).tolist(), "mean": Z.mean(0).tolist(), "saturated_frac": (np.abs(Z) > 0.95).mean(0).tolist(),
                 "within_episode_std": within.tolist(), "between_episode_std": between.tolist(),
                 "pca_explained": ev.tolist(), "effective_dim": float(1.0 / (ev ** 2).sum()),
                 "action_change_when_shuffled_rad": float(D["da"][valid].mean() * u.cfg.residual_max_rad)}

        # ---- (2) probe: 특권 관측을 되읽기 ----
        env_id = np.broadcast_to(np.arange(N_)[None], (T_, N_))[valid]
        test = env_id % 5 == 0                                              # env 단위로 나눔 (같은 에피소드가 양쪽에 안 들어가게)
        rng = np.random.default_rng(0)

        def feats(X, kind):
            Xs = (X - X[~test].mean(0)) / (X[~test].std(0) + 1e-6)
            if kind == "rff":                                               # 비선형: random Fourier feature 512
                W = rng.normal(size=(Xs.shape[1], 512)) * 0.7
                b = rng.uniform(0, 2 * np.pi, 512)
                Xs = np.cos(Xs @ W + b)
            return np.concatenate([Xs, np.ones((len(Xs), 1))], 1)

        def r2(F, y):
            A, yt = F[~test], y[~test]
            w = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(A.shape[1]), A.T @ yt)
            e = y[test] - F[test] @ w
            v = y[test].var()
            return float(1.0 - e.var() / v) if v > 1e-10 else float("nan")

        tfe = np.stack([K / K.max(), (K / K.max()) ** 2, (K / K.max()) ** 3, np.sin(6.28 * K / K.max()), np.cos(6.28 * K / K.max())], 1)
        sets = {"time_only": feats(tfe, "lin"), "z_linear": feats(Z, "lin"), "z_nonlinear": feats(Z, "rff"),
                "z_time_nonlinear": feats(np.concatenate([Z, tfe], 1), "rff")}
        if student is not None:
            ZH = D["zh"][valid]
            sets["zhat_linear"], sets["zhat_nonlinear"] = feats(ZH, "lin"), feats(ZH, "rff")
        probe = {name: {PRIV[i]: r2(F, P[:, i]) for i in range(P.shape[1])} for name, F in sets.items()}
        print("\n[latent] probe R² (test, env 단위 분리)   " + "  ".join("%-16s" % n for n in probe))
        for i, pn in enumerate(PRIV):
            print("  %-12s (std %.3f)  " % (pn, P[:, i].std()) + "  ".join("%-16s" % ("%.2f" % probe[n][pn]) for n in probe))

        # ---- (4) 2 단계: ẑ vs z ----
        adapt = None
        if student is not None:
            mse_t = [float(((D["zh"][t][valid[t]] - D["z"][t][valid[t]]) ** 2).mean()) if valid[t].any() else float("nan") for t in range(T_)]
            adapt = {"r": [float(np.corrcoef(ZH[:, j], Z[:, j])[0, 1]) for j in range(L)],
                     "r2": [float(1.0 - ((ZH[:, j] - Z[:, j]) ** 2).mean() / (Z[:, j].var() + 1e-12)) for j in range(L)],
                     "mse": float(((ZH - Z) ** 2).mean()), "z_var": float(Z.var(0).mean()),
                     "mse_by_step": mse_t, "step": (np.arange(T_) * EVERY).tolist()}
            print("[latent] ẑ vs z: 차원별 상관 %s, R² %s, MSE %.4f (z 분산 %.4f)" % (np.round(adapt["r"], 2).tolist(), np.round(adapt["r2"], 2).tolist(), adapt["mse"], adapt["z_var"]))

        out = os.path.join(log_dir, "latent")
        os.makedirs(out, exist_ok=True)
        rep = {"checkpoint": resume_path, "num_envs": N, "samples": int(len(Z)), "priv_names": PRIV, "priv_std": P.std(0).tolist(),
               "stats": stats, "probe_r2": probe, "ablation": abl, "adapt": adapt}
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
        print("[latent] z 표준편차 %s\n         포화 비율 %s\n         유효 차원 %.2f / %d, PCA %s\n         에피소드 안 std %s\n         에피소드 사이 std %s\n         z 를 섞으면 행동이 평균 %.4f rad 달라짐" % (
            np.round(stats["std"], 2).tolist(), np.round(stats["saturated_frac"], 2).tolist(), stats["effective_dim"], L, np.round(ev, 2).tolist(),
            np.round(within, 2).tolist(), np.round(between, 2).tolist(), stats["action_change_when_shuffled_rad"]))

        # ---- 그림 ----
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 4.2))
        names = [n for n in ("time_only", "z_linear", "z_nonlinear", "zhat_nonlinear") if n in probe]
        w = 0.8 / len(names)
        for j, n in enumerate(names):
            ax.bar(np.arange(len(PRIV)) + j * w, [max(-0.2, probe[n][p]) if probe[n][p] == probe[n][p] else 0 for p in PRIV], w, label=n)
        ax.set_xticks(np.arange(len(PRIV)) + 0.4 - w / 2, PRIV, rotation=45, ha="right")
        ax.set_ylabel("probe R2 (test)"); ax.set_ylim(-0.2, 1.05); ax.axhline(0, color="k", lw=0.5); ax.legend(ncol=4, fontsize=8)
        ax.set_title("privileged obs decodable from latent")
        fig.tight_layout(); fig.savefig(os.path.join(out, "probe_r2.png"), dpi=130); plt.close(fig)
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
        modes = list(abl)
        for ax, (k, lab) in zip(axs, (("success", "success rate"), ("btn_mm", "button max [mm]"), ("torque_sum", "torque sum [N m s]"), ("torque_peak", "torque peak [N m]"))):
            ax.bar(modes, [abl[m][k] for m in modes], color=["#2f6fd0"] + ["#8a8f98"] * (len(modes) - 1)); ax.set_title(lab, fontsize=10); ax.tick_params(axis="x", labelrotation=30)
        fig.suptitle("replace z: teacher / zero / mean / shuffled" + (" / student" if student is not None else ""), fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(out, "ablation.png"), dpi=130); plt.close(fig)
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
        axs[0].bar(range(1, L + 1), ev); axs[0].set_title("PCA explained variance (eff. dim %.2f)" % stats["effective_dim"], fontsize=10)
        axs[1].bar(np.arange(L) - 0.2, within, 0.4, label="within episode"); axs[1].bar(np.arange(L) + 0.2, between, 0.4, label="between episodes")
        axs[1].set_title("z std per dim", fontsize=10); axs[1].legend(fontsize=8)
        tt = np.arange(T_) * EVERY * u.step_dt
        for j in range(L):
            axs[2].plot(tt, np.nanmean(zz[:, :, j], axis=1), label="z%d" % j)
        axs[2].set_title("mean z over time [s]", fontsize=10); axs[2].legend(ncol=4, fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, "z_stats.png"), dpi=130); plt.close(fig)
        if adapt is not None:
            fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
            axs[0].bar(range(L), adapt["r2"]); axs[0].set_title("zhat vs z: R2 per dim", fontsize=10); axs[0].set_ylim(-0.2, 1.05)
            axs[1].plot(tt, adapt["mse_by_step"]); axs[1].axhline(adapt["z_var"], color="gray", ls="--", label="z variance")
            axs[1].set_title("zhat - z MSE over time [s]", fontsize=10); axs[1].legend(fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(out, "adapt.png"), dpi=130); plt.close(fig)
        print("[latent] 결과:", out)
        env.close()


if __name__ == "__main__":
    main()
