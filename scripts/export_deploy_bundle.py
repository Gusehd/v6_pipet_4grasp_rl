"""학습한 정책을 실기로 가져갈 묶음 (deploy/bundles/<이름>/bundle.json + policy.pt) 을 만든다. --check 면 sim 과 대조한다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/export_deploy_bundle.py --headless --task Pipet-Grasp3Press-R10-Direct-v0 \\
        --policy logs/rsl_rl/grasp3_press/<run>/exported/policy.pt --out deploy/bundles/<이름> --check
    (policy.pt 는 scripts/rsl_rl/play.py 가 exported/ 에 만든다: 입력 [관측 114 (R11 부터 120), 관절 이력 1200] -> 행동 20 (R11 부터 21). 학생 (S) 정책이어야 한다.
     학습 때 기본값과 다르게 준 env 설정은 --set 이름=값 으로 다시 준다. 예전 모델이면 HOLDER_MODEL / PIPET_MODEL 환경변수도)

묶음에는 env 가 쓰는 표가 그대로 들어간다: 참조 손 자세 (정책 step 마다), 전류 상한, 관절 한계, 단위 환산, 촉각 문턱, 시간.
--check: deploy/policy_runner.py (실기에서 도는 코드) 에 sim 의 센서 값을 넣어 한 에피소드를 돌리고, 관측·손 목표가 env 와 같은지 본다.
"""
import argparse
import json
import os
import shutil
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--policy", required=True, help="exported/policy.pt (TorchScript)")
parser.add_argument("--out", required=True)
parser.add_argument("--set", nargs="*", default=[], help="env_cfg 값: 이름=값")
parser.add_argument("--check", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.demo import HAND_DOFS, lab_yaml  # noqa: E402
from pipet_regrasp.layout import holder_model  # noqa: E402
from pipet_regrasp.scene_cfg import HAND_ACT  # noqa: E402
from pipet_regrasp.pipette_variant import load as pip_variant  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy"))
from policy_runner import PolicyRunner  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_cfg import set_value  # noqa: E402


def check_snap(env, u, c, b):
    """저장본에서 시작하는 env (P4G): 복원한 상태를 runner.start_from 으로 넘기고 에피소드 끝까지 관측·이력·목표·전류를 대조한다."""
    obs, _ = env.reset()
    S, i = u.snap, int(u.snap_id[0])
    np_ = lambda t: t.detach().cpu().numpy().astype(np.float64)       # noqa: E731
    r = PolicyRunner(args.out)
    r.start_from(np_(u.hand_target[0]), k=int(u.episode_length_buf[0]), hist=np_(S["hist"][i]), prev_action=np_(u.prev_action[0]),
                 act_used=np_(u.act_used[0]), ref_delta=np_(u.ref_delta[0]), push_off=np_(u.push_off[0]))
    kp, st = np_(u.kp_ma_per_rad), float(b["stiffness_nm_per_rad"])
    d_obs, d_hist, d_tgt, d_ma, n, worst = 0.0, 0.0, 0.0, 0.0, 0, None
    for s in range(int(u.max_episode_length)):
        if s == 0:                                                       # 복원 직후 첫 관측 = 저장본 토크, 촉각 0 (env_h3._get_observations)
            cur = np_(S["tau_obs"][i]) * float(c.tau_ref_nm) / st * kp
            force = np.zeros(r.n_tact)
        else:
            cur = np_(u.robot.data.applied_torque.torch[0, u.hand_idx]) / st * kp
            force = np_(u.tact_ema[0] if u.tact_alpha < 1.0 else u.contact.data.net_forces_w.torch.norm(dim=-1)[0, u.cs_sensor])
        tgt, ma = r.step(np_(u.hand_q[0]), np_(u.robot.data.joint_vel.torch[0, u.hand_idx]), cur, force, "force")
        e = np.abs(r.last_obs - np_(obs["policy"][0]))
        if e.max() > d_obs:
            d_obs, worst = float(e.max()), int(e.argmax())
        d_hist = max(d_hist, float(np.abs(r.hist.reshape(-1) - np_(obs["hist"][0])).max()))
        obs, _, te, tr, _ = env.step(torch.tensor(r.act_raw, dtype=torch.float32, device=u.device)[None])
        n += 1
        if bool(te[0] | tr[0]):
            break
        d_tgt = max(d_tgt, float(np.abs(tgt - np_(u.hand_target[0])).max()))
        sim_ma = ma * float(u.dr["current"][0])
        if r.k - 1 >= r.n_policy:                                        # 딸깍 구간 엄지 = thumb_current_ma 그대로 (env._click_begin 은 전류 랜덤 배율을 안 곱한다)
            sim_ma[:4] = ma[:4]
        d_ma = max(d_ma, float(np.abs(sim_ma - np_(u.goal_ma[0])).max()))
    print("[check] 저장본 %d 에서 %d step 대조 (k %d -> %d) | 최대 오차: 관측 %.2e (칸 %s), 관절 이력 %.2e, 손 목표 %.2e rad, 전류 상한 %.2e mA"
          % (i, n, int(b["k_snap"]), r.k, d_obs, worst, d_hist, d_tgt, d_ma))
    print("[check] %s" % ("같다" if max(d_obs, d_hist, d_tgt) < 1e-3 and d_ma < 1e-2 else "다르다 - deploy/policy_runner.py 를 env 와 맞출 것"))
    return n


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    for kv in args.set:
        k, v = kv.split("=")
        set_value(cfg, k, v)
    if args.check:
        cfg.dr_obs_noise, cfg.dr_obs_delay = 0.0, 0
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    c = u.cfg
    tc = HAND_ACT                                        # 실제로 쓰는 손 모터 값 (sim_lab.yaml hand_actuator). 예전: upstream sim.yaml 의 hand
    L = lambda t: t.detach().cpu().numpy().tolist()   # noqa: E731
    k0 = u._k0()
    b = {
        "task": args.task, "pipette_model": pip_variant()["name"], "holder_model": holder_model(), "joints": HAND_DOFS,
        "step_dt": float(u.step_dt), "k0": int(k0), "k_start": int(u.n_app // c.decimation), "n_policy": int(u.n_policy), "n_act": int(u.n_act),
        "t_approach_s": c.t_approach_s, "t_close_s": c.t_close_s, "t_lift_s": c.t_lift_s, "t_hold_s": c.t_hold_s, "t_click_s": c.t_click_s,
        "ref": L(u.ref), "ref_ma": L(u.ref_ma), "relax_w": L(u.relax_w), "relax_k0": int(u.relax_k0), "relax_rad": L(u.relax_rad),
        "q_ready": L(u.q_ready), "lower": L(u.lower), "upper": L(u.upper),
        "residual_max_rad": c.residual_max_rad, "residual_max_click_rad": c.residual_max_click_rad, "action_ema": c.action_ema,
        "policy_fingers": c.policy_fingers, "click_mode": c.click_mode, "hist_len": c.hist_len,
        "kp_ma_per_rad": L(u.kp_ma_per_rad), "deg_per_rad": (u.demo.scale * 360.0 / 4096.0).tolist(),
        "stiffness_nm_per_rad": float(tc["stiffness"]), "tau_ref_nm": c.tau_ref_nm,
        "hand_current_ma": c.hand_current_ma, "thumb_current_ma": float(u.click_cfg["thumb_current_ma"]),
        "tactile_binary": bool(u.tactile_binary), "tactile_thr_n": L(u.tactile_thr),
        "contact_abs_hpa": float(lab_yaml()["tactile"]["contact_abs_hpa"]),
        "idle_hpa_18": [float(lab_yaml()["tactile"]["idle_hpa"]["finger"])] * 15 + [float(lab_yaml()["tactile"]["idle_hpa"]["palm"])] * 3,
        "tactile_layout": c.tactile_layout, "warp_max": int(c.warp_max), "k_hold0": int((u.n_close + u.n_lift) // c.decimation),
        "relax_thumb_actual": bool(c.relax_thumb_actual), "click_ref_all": bool(c.click_ref_all),
        "success_ends": bool(c.success_ends), "policy_from_lift": bool(c.policy_from_lift),
        "rewards": c.rewards.name, "act_three_only": bool(c.act_three_only), "action_dim": int(c.action_space), "obs_dim": int(c.observation_space),
        "arm_tcp_poses": {n: [float(v) for v in u.demo.data["arm_tcp_poses"][n]] for n in ("approach", "lifting")},
    }
    if u.push_k0 >= 0:
        b.update(push_k0=int(u.push_k0), push_k1=int(u.push_k1), push_w=L(u.push_w), push_goal=L(u.push_goal),
                 push={"tol_deg": c.push_tol_deg, "move_deg": c.push_move_deg, "stall_steps": int(c.push_stall_steps), "step_deg": c.push_step_deg, "cap_deg": float(u.push_cap_deg)})
    b.update(act_four_only=bool(getattr(c, "act_four_only", False)), residual_index_scale=float(getattr(c, "residual_index_scale", 1.0)),
             residual_thumb_scale=float(getattr(c, "residual_thumb_scale", 1.0)))
    b.update(free_joints=[int(j) for j in getattr(c, "free_joints", ())], free_delta_rad=float(getattr(c, "free_delta_rad", 0.0)),   # P4H (12-11)
             start_push3_deg=float(getattr(c, "start_push3_deg", 0.0)))
    if getattr(c, "index_rule", False):                                  # 12-22 P4Ht3cI: 검지 행동 0 (실행기 PolicyRunner.index_rule)
        b.update(index_rule=True)
    if hasattr(u, "win") and hasattr(u, "k_pol"):                        # 12-23 RG 재파지: 행동 배율, 정책 끝 step, 촉각은 늘 0
        b.update(win=L(u.win), k_pol=int(u.k_pol), tactile_off=float(c.dr_tact_drop) >= 1.0)
    if getattr(c, "thumb_rule_push4", None) is not None:                 # P4H_rr (12-16)
        b.update(thumb_rule_push4=[float(v) for v in c.thumb_rule_push4], thumb_res_rad=float(c.thumb_res_rad))
    snap = getattr(u, "snap", None)
    if snap is not None:                                                 # P4G 등 저장본에서 시작하는 env (2026-12-10): 넘겨받는 시각·상태
        S = {k: v.cpu() for k, v in snap.items()}
        ks = int(u.k_start)
        b.update(push_tip_rad=L(torch.as_tensor(u.demo.hand_rad("push_tip"), dtype=torch.float32)),   # 실기 규칙 엄지 누르기 자세 (P4GPressRunner)
                 k_snap=ks, snap_hand_target=L(S["hand_target"].mean(0)), snap_ref_delta=L(S["ref_delta"].mean(0)), snap_push_off=L(S["push_off"].mean(0)),
                 snap_goal_ma=L(S["goal_ma"].mean(0)))
        r0 = u.ref[ks + 1].cpu()
        print("[bundle] 저장본 시작 k=%d | 저장본 손 목표 퍼짐 최대 %.2e rad | ref[k+1] - 저장본 목표 (검지~소지) 최대 %.3f rad, 엄지 %.3f | ref_delta 최대 %.3f, push_off 최대 %.3f | relax_w %.2f push_w %.2f (k+1)"
              % (ks, float(S["hand_target"].std(0).max()), float((r0 - S["hand_target"][0])[4:].abs().max()), float((r0 - S["hand_target"][0])[:4].abs().max()),
                 float(S["ref_delta"].abs().max()), float(S["push_off"].abs().max()),
                 float(u.relax_w[ks + 1]) if u.relax_k0 >= 0 else 0.0, float(u.push_w[ks + 1]) if u.push_k0 >= 0 else 0.0))
    assert c.action_mode == "residual" and c.click_mode == "policy", "residual 행동 + 정책 딸깍 (click_mode policy) 만 지원한다"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bundle.json"), "w", encoding="utf-8") as f:
        json.dump(b, f)
    shutil.copy(args.policy, os.path.join(args.out, "policy.pt"))
    print("[bundle] %s: %d step (쥐기 시작 %d, 딸깍 %d), 참조 %s" % (args.out, b["n_act"], k0, b["n_policy"], tuple(u.ref.shape)))
    if args.check and snap is not None:
        for _ in range(8):                                               # 놓쳐서 일찍 끝나면 딸깍 구간을 못 보니, 끝까지 간 에피소드가 나올 때까지
            if check_snap(env, u, c, b) >= b.get("k_pol", b["n_act"]) - b["k_snap"]:
                break
    elif args.check:
        r = PolicyRunner(args.out)
        obs, _ = env.reset()
        d_obs, d_hist, d_tgt, d_ma = 0.0, 0.0, 0.0, 0.0
        n = 0
        for k in range(int(u.max_episode_length) - 1):
            if k < b["k_start"]:
                obs, _, te, tr, _ = env.step(torch.zeros(1, int(c.action_space), device=u.device))
                continue
            if k == b["k_start"]:
                r.reset()
            cur = (u.robot.data.applied_torque.torch[0, u.hand_idx] / b["stiffness_nm_per_rad"] * u.kp_ma_per_rad).cpu().numpy()
            force = u.tact_ema[0] if u.tact_alpha < 1.0 else u.contact.data.net_forces_w.torch.norm(dim=-1)[0, u.cs_sensor]
            tgt, ma = r.step(u.hand_q[0].cpu().numpy(), u.robot.data.joint_vel.torch[0, u.hand_idx].cpu().numpy(), cur, force.cpu().numpy(), "force")
            d_obs = max(d_obs, float(np.abs(r.last_obs - obs["policy"][0].cpu().numpy()).max()))
            if k >= b["k_start"] + c.hist_len:
                d_hist = max(d_hist, float(np.abs(r.hist.reshape(-1) - obs["hist"][0].cpu().numpy()).max()))
            act = np.concatenate([r.prev_action, [r.prev_warp_raw]]) if c.warp_max > 0 else r.prev_action
            obs, _, te, tr, _ = env.step(torch.tensor(act, dtype=torch.float32, device=u.device)[None])
            n += 1
            if bool(te[0] | tr[0]):
                break
            d_tgt = max(d_tgt, float(np.abs(tgt - u.hand_target[0].cpu().numpy()).max()))
            d_ma = max(d_ma, float(np.abs(ma * float(u.dr["current"][0]) - u.goal_ma[0].cpu().numpy()).max()))
        print("[check] %d step 대조 (에피소드 %s) | 최대 오차: 관측 %.2e, 관절 이력 %.2e, 손 목표 %.2e rad, 전류 상한 %.2e mA" % (
            n, "끝까지 또는 성공으로 끝남" if (n >= int(u.max_episode_length) - 2 - b["k_start"] or bool(u.success[0]) or r.warped > 0) else "도중에 끝남", d_obs, d_hist, d_tgt, d_ma))
        print("[check] %s" % ("같다" if max(d_obs, d_hist, d_tgt) < 1e-3 and d_ma < 1e-2 else "다르다 - deploy/policy_runner.py 를 env 와 맞출 것"))
    app.close()


main()
