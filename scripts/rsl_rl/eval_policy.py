# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""학습된 정책 평가 (play.py 복사본, 루프만 바꿈): env 마다 에피소드 하나 -> 성공률, 딸깍 순간 기울기, 전류.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --task Pipet-Grasp3Press-Direct-v0 --headless --num_envs 1024 --load_run <폴더>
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

        # export the trained policy to JIT and ONNX formats
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

        if version.parse(installed_version) >= version.parse("4.0.0"):
            # use the new export functions for rsl-rl >= 4.0.0
            runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
            policy_nn = None  # Not needed for rsl-rl >= 4.0.0
        else:
            # extract the neural network for rsl-rl < 4.0.0
            if version.parse(installed_version) >= version.parse("2.3.0"):
                policy_nn = runner.alg.policy
            else:
                policy_nn = runner.alg.actor_critic

            # extract the normalizer
            if hasattr(policy_nn, "actor_obs_normalizer"):
                normalizer = policy_nn.actor_obs_normalizer
            elif hasattr(policy_nn, "student_obs_normalizer"):
                normalizer = policy_nn.student_obs_normalizer
            else:
                normalizer = None

            # export to JIT and ONNX
            export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

        # ---- 평가: env 마다 첫 에피소드 하나씩 (2026-11-18 추가) ----
        import numpy as np
        u = env.unwrapped
        N = u.num_envs
        rec = {k: torch.full((N,), float("nan"), device=u.device) for k in
               ("success", "fail", "tilt_end", "tilt_max", "tilt_at_succ", "btn_mm", "cur_A", "heat", "steps",
                "torque_sum", "torque_peak", "hold_s", "click_slip_mm", "click_slip_deg", "click_contacts", "press_s", "action_rate", "action_acc", "joint_speed")}
        rec["torque_peak_j"] = torch.full((N, 20), float("nan"), device=u.device)   # 관절별 피크 [N·m]
        tilt_max = torch.zeros(N, device=u.device)
        tilt_succ = torch.full((N,), float("nan"), device=u.device)
        prev_succ = torch.zeros(N, dtype=torch.bool, device=u.device)
        orig = u._reset_idx

        def hooked(env_ids):
            ids = torch.as_tensor(env_ids, device=u.device, dtype=torch.long) if env_ids is not None else torch.arange(N, device=u.device)
            first = torch.isnan(rec["success"][ids])
            ids = ids[first]
            if len(ids) and hasattr(u, "click_done"):
                t = torch.rad2deg(u.tilt()[ids])
                rec["success"][ids] = u.success[ids].float()
                rec["fail"][ids] = u.fail_reason[ids].float()
                rec["tilt_end"][ids] = t
                rec["tilt_max"][ids] = torch.max(tilt_max[ids], t)
                rec["tilt_at_succ"][ids] = tilt_succ[ids]
                rec["btn_mm"][ids] = u.btn_max[ids] * 1e3
                rec["cur_A"][ids] = u.ep_cur[ids] / u.ep_steps[ids].clamp(min=1)
                rec["heat"][ids] = u.ep_heat[ids] / u.ep_steps[ids].clamp(min=1)
                rec["steps"][ids] = u.episode_length_buf[ids].float()
                rec["torque_sum"][ids] = u.ep_tau_sum[ids]
                rec["torque_peak"][ids] = u.ep_tau_peak[ids].max(-1).values
                rec["torque_peak_j"][ids] = u.ep_tau_peak[ids]
                rec["hold_s"][ids] = u.hold_max[ids].float() * u.physics_dt
                rec["action_rate"][ids] = u.ep_act_rate[ids] / u.ep_steps[ids].clamp(min=1)
                rec["action_acc"][ids] = u.ep_act_acc[ids] / u.ep_steps[ids].clamp(min=1)
                rec["joint_speed"][ids] = u.ep_qd[ids] / u.ep_steps[ids].clamp(min=1)
                rec["click_slip_mm"][ids], rec["click_slip_deg"][ids] = u.ck_slip_mm[ids], u.ck_slip_deg[ids]
                rec["click_contacts"][ids], rec["press_s"][ids] = u.ck_n3_min[ids], u.ck_press_steps[ids] * u.physics_dt
                if getattr(u, "has_pose_target", False):                     # H 계열 (2026-11-26): 정답 6DoF 대비 오차
                    pn, cn = u.ep_pose_n[ids], u.ck_pose_n[ids]                     # 0 이면 (그 구간 전에 실패) nan -> 평균에서 빠진다
                    for kk, vv in (("pose_mm", u.ep_pose_mm[ids] / pn), ("pose_deg", u.ep_pose_deg[ids] / pn), ("pose_in", u.ep_pose_in[ids] / pn),
                                   ("pose_click_max_mm", u.ck_pose_mm[ids] / (cn > 0)), ("pose_click_max_deg", u.ck_pose_deg[ids] / (cn > 0)), ("pose_click_in", u.ck_pose_in[ids] / cn),
                                   ("torque_three", u.ep_tau_j[ids][:, 8:].sum(-1)), ("torque_ti", u.ep_tau_j[ids][:, :8].sum(-1))):
                        rec.setdefault(kk, torch.full((N,), float("nan"), device=u.device))[ids] = vv
                ep_t = (u.physics_dt * u.cfg.decimation * u.ep_steps[ids].clamp(min=1).float())[:, None]
                if hasattr(u, "heat_H"):                                     # 12-17 P4Hs: 에피소드 열 H (효율 보너스 기준)
                    rec.setdefault("heat_H", torch.full((N,), float("nan"), device=u.device))[ids] = u.heat_H()[ids]
                rec.setdefault("tau_j", torch.full((N, 20), float("nan"), device=u.device))[ids] = u.ep_tau_j[ids]          # 2026-12-08 P4: 관절별 토크 합 [N·m·s]
                rec.setdefault("cur_j_ma", torch.full((N, 20), float("nan"), device=u.device))[ids] = u.ep_tau_j[ids] / ep_t / 1.125 * 1e3   # 관절별 평균 |전류| [mA]
                if hasattr(u, "ep_t4_press"):                                # 12-18 P4Hc: 4지 Σ|τ| (16 관절 합, N·m) 누르는 중 (버튼 >= 1 mm) 평균 / 나머지 평균 / 물리 step 당 Σ|Δτ|
                    for kk, vv in (("t4_press", u.ep_t4_press[ids] / u.ep_n_press[ids]), ("t4_rest", u.ep_t4_rest[ids] / u.ep_n_rest[ids].clamp(min=1)),
                                   ("dt4", u.ep_dt4[ids] / (u.ep_n_press[ids] + u.ep_n_rest[ids]).clamp(min=1))):
                        rec.setdefault(kk, torch.full((N,), float("nan"), device=u.device))[ids] = vv
                if getattr(u, "ret_on", False) and hasattr(u, "ret_hold"):  # 12-21 P4HtR: 누르기 성공 / 복귀 유지 / 끝 순간 손 목표 차·손 안 자세 오차
                    for kk, vv in (("click_succ", u.click_succ_end[ids].float()), ("ret_ok", u.ret_ok_end[ids].float()), ("ret_jerr_deg", u.ret_jerr_deg[ids]),
                                   ("ret_pose_mm", u.pose_err_mm[ids]), ("ret_pose_deg", u.pose_err_deg[ids]), ("ret_hold_s", u.ret_hold[ids].float() * u.step_dt)):
                        rec.setdefault(kk, torch.full((N,), float("nan"), device=u.device))[ids] = vv
                if getattr(u, "tail_on", False) and hasattr(u, "tail_p0"):  # 12-22 깔때기 측정: 복귀 끝 / 뒷부분 끝 손바닥 기준 피펫 자세, 복귀 판정 (복귀 끝 순간), 끝 z
                    z_ = u.pipette_pose()[0][ids, 2] - u.z0[ids]
                    for kk, vv in (("tail_p0", u.tail_p0[ids]), ("tail_q0", u.tail_q0[ids]), ("tail_p1", u.tail_p1[ids]), ("tail_q1", u.tail_q1[ids]),
                                   ("tail_ok0", u.tail_ok0[ids].float()[:, None]), ("tail_dz", z_[:, None])):
                        rec.setdefault(kk, torch.full((N, vv.shape[1]), float("nan"), device=u.device))[ids] = vv
                for k, v in u.dr.items():                                    # 도메인 랜덤화 값 (구간 나누기)
                    rec.setdefault("dr_" + k, torch.full((N,), float("nan"), device=u.device))[ids] = v[ids].float()
            orig(env_ids)
        u._reset_idx = hooked
        # 2026-11-26 (H1 준비): RECORD_POSE=1 이면 첫 에피소드 동안 step 마다 손바닥 기준 피펫 자세·버튼 깊이를 남긴다 (<log_dir>/pose_traj_<N>[_tag].npz)
        # ZERO_ACTION=1 이면 행동 0 (= 규칙 기반 기준 동작). checkpoint 는 관측 크기를 맞추려고 그대로 불러 둔다
        rec_pose, zero_act = os.environ.get("RECORD_POSE") == "1", os.environ.get("ZERO_ACTION") == "1"
        stoch_std = None
        if os.environ.get("STOCH_ACTION") == "1":
            _sd = torch.load(resume_path, map_location="cpu", weights_only=False)["actor_state_dict"]
            stoch_std = (_sd["distribution.std_param"] if "distribution.std_param" in _sd else _sd["distribution.log_std_param"].exp()).to(env.unwrapped.device)
            print("[eval] 확률적 행동, std", stoch_std.cpu().numpy().round(3))
        T = int(u.max_episode_length) + 5
        if rec_pose:
            from pipet_regrasp.click import pipette_in_palm
            tr_p = torch.full((T, N, 3), float("nan"), device=u.device)
            tr_q = torch.full((T, N, 4), float("nan"), device=u.device)
            tr_b = torch.full((T, N), float("nan"), device=u.device)
            tr_k = torch.full((T, N), -1.0, device=u.device)
            tr_c = torch.full((T, N), -1.0, device=u.device)                 # 피펫에 닿은 3지 (중지·약지·소지) 수 (click.yaml contact_threshold_n)
            tr_f = torch.full((T, N, 5), float("nan"), device=u.device)      # 손가락별 피펫 접촉력 [N] (엄지..소지) — 3rd sprint: 누르기 준비 자세에서 2지가 파지에 관여하나
            tr_hd = torch.full((T, N), float("nan"), device=u.device)        # 12-21 P4Ht4h: 검지 ~ 피펫 catch 점 거리 [m] (env.index_hook_dist)
            from pipet_regrasp.click import THREE
            tr_h3 = torch.full((T, N), float("nan"), device=u.device)       # 2026-12-03 (H3T): step 의 3지 mean (τ/τ_ref)² (토크 벌점과 같은 값)
            tr_t3 = torch.full((T, N), float("nan"), device=u.device)       # 마지막 물리 step 의 3지 Σ|τ| [N·m]
            tr_wf = torch.full((T, N), float("nan"), device=u.device)       # H3 외란 힘 크기 [N] (H3 env 만, 나머지 nan)
            tr_wt = torch.full((T, N), float("nan"), device=u.device)       # H3 외란 토크 크기 [N·m]
            # 2026-12-08 P4 영상용 (scripts/p4_render.py): 로봇 관절·피펫 자세 (env 원점 기준)·피펫 관절·촉각 0/1
            org = u.scene.env_origins
            tr_jq = torch.full((T, N, u.robot.data.joint_pos.torch.shape[1]), float("nan"), device=u.device)
            tr_rp = torch.full((T, N, 7), float("nan"), device=u.device)
            tr_pp = torch.full((T, N, 7), float("nan"), device=u.device)
            tr_pj = torch.full((T, N, u.pip.data.joint_pos.torch.shape[1]), float("nan"), device=u.device)
            tr_tc = torch.full((T, N, u.n_tact), float("nan"), device=u.device)
            tr_tv = torch.full((T, N, 3), float("nan"), device=u.device)    # 12-10: 엄지 끝 -> 버튼 누르는 점 (손바닥 좌표) [m]
        # 12-28: WAIT_SKIP="10,30" = 시작 10 step 뒤 시각을 30 step 건너뛴다 (누르기 전 대기 2 초 -> 0.5 초, 실행기 --wait 0.5 와 같은 꼴: 관측·행동이 같은 새 시각을 본다)
        if os.environ.get("WAIT_SKIP"):
            _n, _s = (int(v) for v in os.environ["WAIT_SKIP"].split(","))
            _go, _k0 = u._get_observations, int(getattr(u, "k_start", 0))
            def _obs_skip():
                b = u.episode_length_buf
                b[:] = torch.where(b == _k0 + _n, b + _s, b)
                return _go()
            u._get_observations = _obs_skip
            print(f"[eval] 대기 건너뛰기: step {_k0} + {_n} 에서 {_s} step")
        obs = env.get_observations()
        with torch.inference_mode():
            for it in range(T):
                act = policy(obs)
                if zero_act:
                    act = torch.zeros_like(act)
                if stoch_std is not None:                                    # 12-16: STOCH_ACTION=1 -> 학습 때처럼 평균 + std x N(0,1) (결정적 평가와 학습 지표 차이 가르기)
                    act = act + stoch_std * torch.randn_like(act)
                obs, _, dones, _ = env.step(act)
                if rec_pose:
                    live = torch.isnan(rec["success"])                       # 첫 에피소드가 아직 안 끝난 env (끝난 env 는 이미 다시 시작)
                    p, q = pipette_in_palm(u)
                    tr_p[it] = torch.where(live[:, None], p, tr_p[it])
                    tr_q[it] = torch.where(live[:, None], q, tr_q[it])
                    tr_b[it] = torch.where(live, u.button_pos()[:, u.press_idx], tr_b[it])
                    tr_k[it] = torch.where(live, u.episode_length_buf.float(), tr_k[it])
                    n3 = (u.finger_force()[:, THREE] > u.click_cfg["contact_threshold_n"]).float().sum(-1)
                    tr_c[it] = torch.where(live, n3, tr_c[it])
                    tr_f[it] = torch.where(live[:, None], u.finger_force(), tr_f[it])
                    if hasattr(u, "index_hook_dist"):
                        tr_hd[it] = torch.where(live, u.index_hook_dist(), tr_hd[it])
                    tr_h3[it] = torch.where(live, u.heat3_acc, tr_h3[it])
                    t3 = u.robot.data.applied_torque.torch[:, u.hand_idx][:, 8:].abs().sum(-1)
                    tr_t3[it] = torch.where(live, t3, tr_t3[it])
                    lv = live[:, None]
                    tr_jq[it] = torch.where(lv, u.robot.data.joint_pos.torch, tr_jq[it])
                    rp = u.robot.data.root_pose_w.torch.clone(); rp[:, :3] -= org
                    pp = u.pip.data.root_pose_w.torch.clone(); pp[:, :3] -= org
                    tr_rp[it] = torch.where(lv, rp, tr_rp[it])
                    tr_pp[it] = torch.where(lv, pp, tr_pp[it])
                    tr_pj[it] = torch.where(lv, u.pip.data.joint_pos.torch, tr_pj[it])
                    tr_tc[it] = torch.where(lv, (obs["policy"][:, 80:80 + u.n_tact] > 0.5).float(), tr_tc[it])   # 정책이 보는 촉각 (0/1)
                    from pipet_regrasp.click import PRESS_FACE, quat_apply, quat_conj
                    _pp, _pq = u.pipette_pose()
                    _f = u.press_face_env if u.press_face_env is not None else torch.tensor(PRESS_FACE[u.click_cfg["press_joint"]][0], device=u.device).expand_as(_pp)
                    _tv = quat_apply(quat_conj(u.body_quat(u.palm_body)), _pp + quat_apply(_pq, _f) - u.body_pos(u.thumb_tip))
                    tr_tv[it] = torch.where(lv, _tv, tr_tv[it])
                    if hasattr(u, "w_force"):
                        tr_wf[it] = torch.where(live, u.w_force.norm(dim=-1), tr_wf[it])
                        tr_wt[it] = torch.where(live, u.w_torque.norm(dim=-1), tr_wt[it])
                t = torch.rad2deg(u.tilt())
                tilt_max = torch.max(tilt_max, t)
                new = u.success & ~prev_succ
                tilt_succ = torch.where(new & torch.isnan(tilt_succ), t, tilt_succ)
                prev_succ = u.success.clone()
                if not torch.isnan(rec["success"]).any():
                    break
        r = {k: v.cpu().numpy() for k, v in rec.items()}
        ok = r["success"] > 0.5
        print("\n==== 평가 %d env ====" % N)
        # 최종 비교 지표 (2026-11-20 사용자): 성공률 (높을수록), 토크 합 (낮을수록), 관절 피크 토크 최대 (낮을수록). 전 에피소드 평균
        print("== 지표: 성공률 %.1f %% (↑) | 토크 합 %.2f N·m·s (↓) | 피크 토크 %.3f N·m (↓, 에피소드마다 20 관절 중 최대)"
              % (100 * ok.mean(), np.nanmean(r["torque_sum"]), np.nanmean(r["torque_peak"])))
        pj = np.nanmean(r["torque_peak_j"], axis=0)
        print("관절별 피크 평균 [N·m]:", " ".join("%.2f" % x for x in pj), "| 가장 큰 관절 #%d" % int(np.argmax(pj)))
        print("성공 %.1f %%, 실패 원인 (1 놓침, 2 기울기, 3 힘):" % (100 * ok.mean()), {int(k): int((r["fail"] == k).sum()) for k in (1, 2, 3)})
        for k in ("tilt_at_succ", "tilt_end", "tilt_max", "btn_mm", "hold_s", "cur_A", "heat", "torque_sum", "torque_peak"):
            v = r[k][ok] if ok.any() else r[k]
            v = v[np.isfinite(v)]
            if v.size == 0:                                                  # 성공이 없으면 tilt_at_succ 는 전부 nan
                continue
            print("%-13s (성공만) 평균 %.2f  중앙 %.2f  p10 %.2f  p90 %.2f  최대 %.2f" % (k, v.mean(), np.median(v), *np.percentile(v, [10, 90]), v.max()))
        if "ret_ok" in r:                                                    # 12-21 P4HtR
            print("== 복귀: 누르기 성공 %.1f %% | 복귀 유지 %.1f %% | 둘 다 %.1f %% | 끝 순간 손 목표 차 중앙 %.1f° p90 %.1f° | 손 안 자세 중앙 %.1f mm %.1f° p90 %.1f mm %.1f°"
                  % (100 * np.nanmean(r["click_succ"]), 100 * np.nanmean(r["ret_ok"]), 100 * ok.mean(), np.nanmedian(r["ret_jerr_deg"]), np.nanpercentile(r["ret_jerr_deg"], 90),
                     np.nanmedian(r["ret_pose_mm"]), np.nanmedian(r["ret_pose_deg"]), np.nanpercentile(r["ret_pose_mm"], 90), np.nanpercentile(r["ret_pose_deg"], 90)))
        if "pose_mm" in r:                                                   # H 계열 지표 (1 순위 6DoF 오차): 전 에피소드 (실패 포함) 중앙 / 평균
            print("== 6DoF: 오차 위치 중앙 %.1f mm 평균 %.1f | 자세 중앙 %.1f° 평균 %.1f | 범위 안 비율 평균 %.1f %% | 누르는 동안 최대 오차 중앙 %.1f mm %.1f° | 누르는 동안 범위 안 %.1f %%"
                  % (np.nanmedian(r["pose_mm"]), np.nanmean(r["pose_mm"]), np.nanmedian(r["pose_deg"]), np.nanmean(r["pose_deg"]), 100 * np.nanmean(r["pose_in"]),
                     np.nanmedian(r["pose_click_max_mm"]), np.nanmedian(r["pose_click_max_deg"]), 100 * np.nanmean(r["pose_click_in"])))
            print("== 토크 합 (전 에피소드 평균) 3지 %.2f / 엄지·검지 %.2f N·m·s | 끝까지 놓치지 않음 %.1f %% | 버튼 성공 %.1f %%"
                  % (np.nanmean(r["torque_three"]), np.nanmean(r["torque_ti"]), 100 * (r["fail"] == 0).mean(), 100 * ok.mean()))
        if "heat_H" in r:                                                    # 12-17 P4Hs
            print("== 열 H: 평균 %.4f 중앙 %.4f (성공 에피소드 평균 %.4f)" % (np.nanmean(r["heat_H"]), np.nanmedian(r["heat_H"]),
                  np.nanmean(np.where(np.asarray(r["success"]) > 0.5, r["heat_H"], np.nan)) if "success" in r else float("nan")))
        if "t4_press" in r:                                                  # 12-18 P4Hc: 누를 때만 꽉 쥐나
            tp, tr_, dt = r["t4_press"], r["t4_rest"], r["dt4"]
            print("== 4지 타이밍: 누르는 중 Σ|τ| 평균 %.3f N·m | 나머지 %.3f N·m | 비율 (누름/나머지) %.2f | 물리 step 당 Σ|Δτ| %.4f N·m (성공 에피소드 누름 %.3f / 나머지 %.3f)"
                  % (np.nanmean(tp), np.nanmean(tr_), np.nanmean(tp) / max(np.nanmean(tr_), 1e-9), np.nanmean(dt),
                     np.nanmean(tp[r["success"] > 0.5]) if (r["success"] > 0.5).any() else float("nan"), np.nanmean(tr_[r["success"] > 0.5]) if (r["success"] > 0.5).any() else float("nan")))
        if "tau_j" in r:                                                     # 2026-12-08 P4: 손가락별 (엄지..소지) 토크 합·평균 전류 — 안 쓰는 손가락 확인
            tj, cj = r["tau_j"].reshape(N, 5, 4), r["cur_j_ma"].reshape(N, 5, 4)
            print("== 손가락별 (엄지/검지/중지/약지/소지) 토크 합 %s N·m·s | 관절 평균 전류 %s mA | 4지 (검지~소지) 토크 합 %.2f N·m·s, 전류 합 %.0f mA"
                  % (" / ".join("%.2f" % x for x in np.nanmean(tj.sum(-1), 0)), " / ".join("%.0f" % x for x in np.nanmean(cj.mean(-1), 0)),
                     np.nanmean(tj[:, 1:].sum((-1, -2))), np.nanmean(cj[:, 1:].sum((-1, -2)))))
        print("부드러움: 행동 변화율 %.4f (↓) | 행동 2 차 차분 %.4f (↓) | 손 관절 속도 %.3f rad/s (↓)" % (np.nanmean(r["action_rate"]), np.nanmean(r["action_acc"]), np.nanmean(r["joint_speed"])))
        pr = r["press_s"] > 0                                                # 딸깍 진단: 기준 깊이까지 눌린 에피소드에서 어떤 조건이 깨지나
        if pr.any():
            lab = "판정 구간 (외력·엄지 시각 기준, 버튼 깊이 아님) 에 들어간" if getattr(u.cfg, "succ_no_button", False) else "기준 깊이까지 눌린"   # 12-10: P4G 는 pr = press_gate
            print("딸깍 진단 (%s %d 개): 눌린 시간 중앙 %.2f s | 밀림 최대 중앙 %.1f mm (기준 5), %.1f° (기준 5) | 밀림 조건 통과 %.1f %% | 3지 접촉 >= 2 통과 %.1f %% | 시작 때 안 눌림 %.1f %%"
                  % (lab, pr.sum(), np.median(r["press_s"][pr]), np.median(r["click_slip_mm"][pr]), np.median(r["click_slip_deg"][pr]),
                     100 * ((r["click_slip_mm"][pr] < 5) & (r["click_slip_deg"][pr] < 5)).mean(), 100 * (r["click_contacts"][pr] >= 2).mean(),
                     100 * float((u.click_btn0 < 0.5 * u.click_cfg["pressed_m"]).float().mean()) if False else float("nan")))
        # 눌림 기준별 성공 (성공 판정은 configs/click.yaml 기준 + 나머지 조건, 다른 깊이는 그 에피소드의 이젝터 최대로 근사)
        print("버튼 실제 깊이 (에피소드 최대): 중앙 %.1f mm, 90 %% %.1f mm, 기준 %.0f mm 도달 %.1f %%" % (np.median(r["btn_mm"]), np.percentile(r["btn_mm"], 90), u.click_cfg["pressed_m"] * 1e3, 100 * (r["btn_mm"] >= u.click_cfg["pressed_m"] * 1e3 - 1e-6).mean()))
        print("눌림 기준별 성공:", {f"{t} mm": "%.1f %%" % (100 * (ok & (r["btn_mm"] >= t)).mean()) for t in (2.5, 5.0, 7.5, 10.0)})
        # 랜덤화 구간별 성공률·전류 (값이 퍼져 있는 것만, 3 구간)
        for k in sorted(r):
            if not k.startswith("dr_") or np.nanstd(r[k]) < 1e-6:
                continue
            v = r[k]
            edges = np.quantile(v, [0, 1 / 3, 2 / 3, 1])
            rows = []
            for i in range(3):
                m = (v >= edges[i]) & (v <= edges[i + 1])
                rows.append("[%.3g, %.3g] 성공 %.1f %% 전류 %.2f A" % (edges[i], edges[i + 1], 100 * ok[m].mean(), np.nanmean(r["cur_A"][m])))
            print("%-12s" % k, " | ".join(rows))
        tag = os.environ.get("EVAL_TAG", "")
        r = {k: v for k, v in r.items()}
        np.savez(os.path.join(log_dir, "eval_%d%s.npz" % (N, ("_" + tag) if tag else "")), **r)
        print("기록:", os.path.join(log_dir, "eval_%d%s.npz" % (N, ("_" + tag) if tag else "")))
        if rec_pose:
            out = os.path.join(log_dir, "pose_traj_%d%s.npz" % (N, ("_" + tag) if tag else ""))
            nT = it + 1
            np.savez_compressed(out.replace("pose_traj_", "p4_traj_"), jq=tr_jq[:nT].cpu().numpy(), rp=tr_rp[:nT].cpu().numpy(), pp=tr_pp[:nT].cpu().numpy(),
                                pj=tr_pj[:nT].cpu().numpy(), tact=tr_tc[:nT].cpu().numpy(), tipvec=tr_tv[:nT].cpu().numpy(), btn=tr_b[:nT].cpu().numpy(), k=tr_k[:nT].cpu().numpy(),
                                ff=tr_f[:nT].cpu().numpy(), p=tr_p[:nT].cpu().numpy(), q=tr_q[:nT].cpu().numpy(), success=r["success"], fail=r["fail"],
                                n_policy=u.n_policy, step_dt=u.step_dt, pressed_m=u.click_cfg["pressed_m"], tp=u.pose_tp.expand(N, 3).cpu().numpy(), tq=u.pose_tq.expand(N, 4).cpu().numpy())
            np.savez_compressed(out, p=tr_p.cpu().numpy(), q=tr_q.cpu().numpy(), btn=tr_b.cpu().numpy(), k=tr_k.cpu().numpy(), n3=tr_c.cpu().numpy(), ff=tr_f.cpu().numpy(), hd=tr_hd.cpu().numpy(), h3=tr_h3.cpu().numpy(), t3=tr_t3.cpu().numpy(), wf=tr_wf.cpu().numpy(), wt=tr_wt.cpu().numpy(),
                                success=r["success"], fail=r["fail"], n_policy=u.n_policy, k0=u._k0(), step_dt=u.step_dt,
                                pressed_m=u.click_cfg["pressed_m"])
            print("[pose] 자세 궤적:", out)
        env.close()


if __name__ == "__main__":
    main()
