"""RG 평가: 규칙 (행동 0) 또는 정책을 같은 시작에서 1 에피소드씩, 다음 규칙 동작 끝까지 (기본 task RG2). RG_T 로 규칙 속도를 바꾼다 (rg_cfg.py).

    RG_T=1.5,0.2,1.5,5.0,1.5,0.2,1.5,0.2,0 isaaclab.sh -p scripts/rg_eval.py --headless --num_envs 1024 --out logs/rg/rule1x.npz [--checkpoint model.pt] [--agent ..adapt..] [--split train]
"""
import argparse
import ast

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-RG2-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--agent", default="rsl_rl_rma_cfg_entry_point")
parser.add_argument("--split", default="eval")
parser.add_argument("--shuffle_obs", action="store_true", help="눈 가리기 시험: 다른 env 의 관측을 넣는다")
parser.add_argument("--obs_shift", default=None, help="12-28: npz (dq rad 20, dtau 관측 단위 20). 정책 관측의 관절각·토크·이력 관절각에 정책 구간 내내 더한다")
parser.add_argument("--out", default=None)
parser.add_argument("--set", nargs="*", default=[], help="env 설정 바꾸기: dr_obs_delay=1 rg_friction=(0.6,0.6)")
parser.add_argument("--mass", type=float, default=1.0, help="피펫 무게 배율")
parser.add_argument("--traj", type=int, default=0, help="앞 N 개 env 의 궤적을 <out>_traj.npz 로 저장 (영상용)")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.click import pipette_in_palm  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    for kv in args.set:
        k, v = kv.split("=", 1)
        assert hasattr(cfg, k), k
        setattr(cfg, k, ast.literal_eval(v))
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    u = env.unwrapped
    N, dev = u.num_envs, u.device
    if args.mass != 1.0:
        m0 = u.pip.data.body_mass.torch.clone()
        u.pip.set_masses_index(masses=m0 * args.mass)
        u.pip.set_inertias_index(inertias=u.pip.data.body_inertia.torch.clone() * args.mass)
        print("[rgeval] 피펫 무게 %.4f -> %.4f kg" % (float(m0[0].sum()), float(u.pip.data.body_mass.torch[0].sum())))
    if args.checkpoint:
        from rsl_rl.runners import DistillationRunner, OnPolicyRunner
        ac = load_cfg_from_registry(args.task, args.agent)
        runner = (DistillationRunner if "adapt" in args.agent else OnPolicyRunner)(env, ac.to_dict(), log_dir=None, device=args.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=dev)
    else:
        policy = lambda obs: torch.zeros(N, int(u.cfg.action_space), device=dev)          # noqa: E731
    perm = torch.randperm(N, device=dev)
    rec, seen, orig = {}, torch.zeros(N, dtype=torch.bool, device=dev), u._reset_idx

    def hooked(env_ids):
        ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
        ids = ids[~seen[ids]]
        if len(ids):
            v = dict(u.eval_extra(ids), success=u.success[ids].float(), fail=u.fail_reason[ids].float(), snap=u.snap_id[ids].float(), noz_e=u.g_e[ids], noz_th=u.g_th[ids],
                     noz_xy=u.nozzle_in_base()[0][ids, :2], pol_p=u.pol_p[ids], pol_q=u.pol_q[ids], pol_hq=u.pol_hq[ids], end_hq=u.hand_q[ids], tau_j=u.ep_tau_j[ids])
            for k, x in v.items():
                rec.setdefault(k, torch.full((N,) + x.shape[1:], float("nan"), device=dev))[ids] = x.float()
            seen[ids] = True
        orig(env_ids)

    u.set_eval(args.split == "eval")
    with torch.inference_mode():
        obs, _ = env.reset()
        u.pol_p, u.pol_q = torch.full((N, 3), float("nan"), device=dev), torch.full((N, 4), float("nan"), device=dev)
        u.pol_hq = torch.full((N, 20), float("nan"), device=dev)
        u._reset_idx = hooked
        tr, nt = {}, args.traj
        for _ in range(u.k_end - u.k_start + 3):
            if args.shuffle_obs:
                obs = obs.clone()
                for k in ("policy", "hist"):
                    obs[k] = obs[k][perm]
            if args.obs_shift:
                if _ == 0:
                    sh = np.load(args.obs_shift); dq, dt_ = (torch.tensor(sh[k], dtype=torch.float32, device=dev) for k in ("dq", "dtau"))
                obs = obs.clone(); p_, h_ = obs["policy"].clone(), obs["hist"].clone()
                p_[:, 0:20] += dq; p_[:, 60:80] += dt_
                h_.view(N, -1, 40)[:, :, 0:20] += dq
                obs["policy"], obs["hist"] = p_, h_
            act = policy(obs)
            if nt and not bool(seen.all()):
                n, nq = u.nozzle_in_base()
                for k, x in (("q", u.robot.data.joint_pos.torch), ("noz", n), ("nozq", nq), ("pipj", u.pip.data.joint_pos.torch), ("tau", u.robot.data.applied_torque.torch[:, u.hand_idx]),
                             ("ff", u.finger_force()), ("hq", u.hand_q), ("tgt", u.hand_target), ("tact", obs["policy"][:, 80:80 + u.n_tact]), ("k", u.episode_length_buf.float()), ("fs18", u.contact.data.net_forces_w.torch.norm(dim=-1)[:, u.cs_sensor]), ("palm_p", pipette_in_palm(u)[0]), ("act", act)):
                    tr.setdefault(k, []).append(x[:nt].detach().cpu().numpy().copy())
            obs, _, _, _ = env.step(act)
            if bool(seen.all()):
                break
    r = {k: v.cpu().numpy() for k, v in rec.items()}
    al = r["fail"] == 0
    pc = lambda x: "%.1f/%.1f" % tuple(np.nanpercentile(x, [50, 90])) if np.isfinite(x).any() else "nan"      # noqa: E731
    pt = (u.k_pol - u.k_start) * u.step_dt
    print("[rgeval] %s | %s | 정책 구간 %.1f s | n %d" % (args.task, args.checkpoint or "규칙 (행동 0)", pt, len(al)))
    print("[rgeval] 연결 성공 %.1f %% | 안 놓침 %.1f %% (놓침 %.1f 기울기 %.1f 힘 %.1f) | 자세 10/10 %.1f %% 5/5 %.1f %%" % (
        100 * np.nanmean(r["success"]), 100 * al.mean(), *(100 * (r["fail"] == i).mean() for i in (1, 2, 3)), 100 * np.nanmean(r["g_ok10"]), 100 * np.nanmean(r["g_ok5"])))
    print("[rgeval] 정책 끝 자세 p50/90 %s mm %s deg, 손 관절 최대 차 %s deg | 끝 노즐 %s mm %s deg | 열 H %.3f, I2t %.2f A2s (p90 %.2f)" % (
        pc(r["g_pol_mm"]), pc(r["g_pol_deg"]), pc(r["g_qerr_deg"]), pc(r["noz_e"][al]), pc(r["noz_th"][al]), np.nanmedian(r["g_H"]), np.nanmedian(r["g_i2t"]), np.nanpercentile(r["g_i2t"], 90)))
    if args.traj:
        np.savez(args.out.replace(".npz", "_traj.npz"), dt=u.step_dt, k_start=u.k_start, k_pol=u.k_pol, k_ready=u.k_ready, k_end=u.k_end, success=r["success"][:nt], fail=r["fail"][:nt], snap=r["snap"][:nt],
                 noz_e=r["noz_e"][:nt], center=np.array(u.cfg.rg_center), **{k: np.stack(v) for k, v in tr.items()})
    if args.out:
        np.savez(args.out, **r)
        print("[rgeval] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
