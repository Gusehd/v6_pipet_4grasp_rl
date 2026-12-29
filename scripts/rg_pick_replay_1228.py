"""12-28: sim 에서 성공한 RGSd 재파지 모션 (손 목표 100 step) 을 반응 없이 여러 시작 상태에 그대로 재생해, 잘 쥐는 모션 5 개를 고른다.
저장 deploy/replay/rg_sim_1228.npz: tgt_rad [5, 100, 20] (sim rad, 실행기가 deg_per_rad 로 바꾼다), hold / conn (재생 때 안 놓침·연결 성공 비율), heat (1 초당 A2)"""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--num_envs", type=int, default=2048); ap.add_argument("--out", default="deploy/replay/rg_sim_1228.npz")
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args).app
import os  # noqa: E402
import gymnasium as gym, numpy as np, torch  # noqa: E402,E401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
import pipet_regrasp.tasks  # noqa: E402,F401

def main():
    cfg = parse_env_cfg("Pipet-RG2-Direct-v0", device=args.device, num_envs=args.num_envs); cfg.seed = 0
    env = gym.make("Pipet-RG2-Direct-v0", cfg=cfg); u = env.unwrapped; N, dev = u.num_envs, u.device
    z = np.load("logs/rg/rb_RGSd_delay0_traj.npz"); ok = np.where((z["success"] > .5) & (z["fail"] < .5))[0]
    S = torch.tensor(z["tgt"][1:101][:, ok].transpose(1, 0, 2), dtype=torch.float32, device=dev); m = torch.arange(N, device=dev) % len(ok)
    step, orig = [0], u._pre_physics_step
    def pre(act):
        orig(act)
        if step[0] < 100: u.hand_target[:] = S[m, step[0]]
    u._pre_physics_step = pre; u.set_eval(True)
    done = torch.zeros(N, dtype=torch.bool, device=dev); hold, conn, heat = (torch.zeros(N, device=dev) for _ in range(3))
    od = u._get_dones
    def dones():
        t, o = od(); e = (t | o) & ~done; hold[e], conn[e] = (~u.failed[e]).float(), u.success[e].float(); done.__ior__(e); return t, o
    u._get_dones = dones
    with torch.inference_mode():
        env.reset(); done[:] = False; act = torch.zeros(N, int(cfg.action_space), device=dev)
        for k in range(290):
            step[0] = k; env.step(act)
            if k < 100: heat += (u.robot.data.applied_torque.torch[:, u.hand_idx] / 1.125).square().sum(-1) / 100
            if bool(done.all()): break
    f = lambda x: np.array([x[m == i].mean().item() for i in range(len(ok))])  # noqa: E731
    h, c, w = f(hold), f(conn), f(heat); o = np.argsort(-(c + h))[:5]
    print("[pick] 모션 %d 개 x 시작 %d, 끝난 env %.0f %%, 전체 안 놓침 %.0f %% 연결 %.0f %%" % (len(ok), N // len(ok), 100 * done.float().mean(), 100 * h.mean(), 100 * c.mean()))
    for i in o: print("[pick] 모션 %d: 안 놓침 %.0f %% 연결 %.0f %% 1초당 발열 %.3f" % (ok[i], 100 * h[i], 100 * c[i], w[i]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, tgt_rad=S[torch.tensor(o.copy(), device=dev)].cpu().numpy(), hold=h[o], conn=c[o], heat=w[o], src=ok[o], bundle="RGSd")

main(); app.close()
