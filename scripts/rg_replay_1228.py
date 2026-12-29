"""12-28: 실기에서 재생한 녹화 모션 5 개를 sim 에 그대로 넣고, 시작 때 피펫 위치·축 회전·손 모터 마찰을 바꿔 어느 조건이 실기 전류 (특히 새끼 J2) 를 재현하는지 본다.
조건마다 env 128 개. 회전 = 피펫 긴 축 (노즐 z), 이동 = 피펫 축 좌표 [mm]. 실기 = deploy/logs/push_tip_20261228_162224"""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args).app
import glob, json  # noqa: E402,E401
import gymnasium as gym, numpy as np, pandas as pd, torch  # noqa: E402,E401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_mul, quat_from_angle_axis  # noqa: E402
import pipet_regrasp.tasks  # noqa: E402,F401
# 이름: (축 회전 도, 이동 mm (x, y, z), 모터 마찰)
CO = {"기본": (0, (0, 0, 0), None), "마찰 0.05": (0, (0, 0, 0), .05), "회전 -20": (-20, (0, 0, 0), None), "회전 -10": (-10, (0, 0, 0), None), "회전 +10": (10, (0, 0, 0), None), "회전 +20": (20, (0, 0, 0), None),
      "x-4": (0, (-4, 0, 0), None), "x+4": (0, (4, 0, 0), None), "y-4": (0, (0, -4, 0), None), "y+4": (0, (0, 4, 0), None), "z-8": (0, (0, 0, -8), None), "z+8": (0, (0, 0, 8), None)}
M = 128; N = M * len(CO)

def main():
    cfg = parse_env_cfg("Pipet-RG2-Direct-v0", device=args.device, num_envs=N); cfg.seed = 0
    env = gym.make("Pipet-RG2-Direct-v0", cfg=cfg); u = env.unwrapped; dev = u.device
    D = np.array(json.load(open("deploy/bundles/RGSd/bundle.json"))["deg_per_rad"]); Z = np.load("deploy/replay/rg_sim_1228.npz")
    tgt = torch.tensor(Z["tgt_rad"], dtype=torch.float32, device=dev)[torch.arange(N, device=dev) % 5]
    Q, C = [], []
    for f in sorted(glob.glob("deploy/logs/push_tip_20261228_162224/regrasp_*.csv")):
        x = pd.read_csv(f); x = x[x.phase == "재파지"].head(100); g = lambda c: x[[f"{c}_{i}" for i in range(20)]].to_numpy(float)  # noqa: E731,B023
        Q.append(g("q_deg") / D); C.append(g("cur_ma") / 1e3)
    Q, C = np.array(Q), np.array(C)
    k0 = [0]; orig = u._pre_physics_step
    def pre(a):
        orig(a)
        if k0[0] < 100: u.hand_target[:] = tgt[:, k0[0]]
    u._pre_physics_step = pre; acc = []; oa = u._apply_action
    def app_a():
        oa(); acc.append(u.robot.data.applied_torque.torch[:, u.hand_idx].clone() / 1.125)
    u._apply_action = app_a; u.set_eval(True)
    alive, i2, q = torch.ones(N, dtype=torch.bool, device=dev), [], []
    with torch.inference_mode():
        env.reset(); act = torch.zeros(N, int(cfg.action_space), device=dev); all_ids = torch.arange(N, device=dev)
        p, r = u.pip.data.root_pos_w.torch.clone(), u.pip.data.root_quat_w.torch.clone(); jf = torch.full((N, 20), float("nan"), device=dev)
        for i, (rot, mv, f) in enumerate(CO.values()):
            s = slice(i * M, (i + 1) * M); z = torch.tensor([0., 0., 1.], device=dev).expand(M, 3)
            p[s] += quat_apply(r[s], torch.tensor(mv, dtype=torch.float32, device=dev).expand(M, 3) / 1e3)
            r[s] = quat_mul(r[s], quat_from_angle_axis(torch.full((M,), np.radians(rot), dtype=torch.float32, device=dev), z))
            if f: u.robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=torch.full((M, 20), f, device=dev), joint_dynamic_friction_coeff=torch.full((M, 20), f * .8, device=dev), joint_ids=u.hand_idx, env_ids=all_ids[s])
        u.pip.write_root_pose_to_sim_index(root_pose=torch.cat([p, r], -1), env_ids=all_ids)
        for k in range(100):
            k0[0] = k; acc.clear(); env.step(act)
            if k > 2: alive &= ~(u.episode_length_buf <= u.k_start + 1)
            i2.append((torch.stack(acc) ** 2).mean(0).cpu().numpy()); q.append(u.hand_q.cpu().numpy().copy())
    i2, q, al = np.stack(i2, 1), np.stack(q, 1), alive.cpu().numpy(); np.savez("logs/rg/replay_1228.npz", i2=i2, q=q, alive=al, real_q=Q, real_c=C, names=list(CO))
    fg = lambda h: np.round(h.reshape(5, 4).sum(1), 3)  # noqa: E731
    h = (C ** 2).mean((0, 1)); print("[r28] 실기      발열 %.3f 손가락 %s 새2 %.4f 새2각 %s" % (h.sum(), fg(h), h[17], np.degrees(Q.mean(0)[[10, 20, 40, 80], 17]).round()))
    for i, n in enumerate(CO):
        s = np.zeros(N, bool); s[i * M:(i + 1) * M] = True; a = s & al
        if not a.any(): print("[r28]", n, "전부 놓침"); continue
        h = i2[a].mean((0, 1)); e = np.degrees(np.abs(q[a] - Q[np.where(a)[0] % 5])).mean((0, 1))
        print("[r28] %-8s 안 놓침 %3.0f %% 발열 %.3f 손가락 %s 새2 %.4f 새2각 %s 실기와 관절 차 %.2f 도" % (n, 100 * al[s].mean(), h.sum(), fg(h), h[17], np.degrees(q[a].mean(0)[[10, 20, 40, 80], 17]).round(), e.mean()))

main(); app.close()
