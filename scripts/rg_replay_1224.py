"""12-24: 실기에서 나간 손 목표 (RGSd 16 회, goal_deg / goal_ma) 를 sim 재파지 시작 상태에 그대로 넣어 전류를 비교한다.
조건 (env 를 넷으로 나눔): real = 실기 목표, real_sm = 실기 목표를 0.35 s 이동 평균 (떨림 제거), sim = sim 정책 (RGSd) 이 낸 목표 재생, rule = 5 s 기준 동작 (행동 0)
전류 = |applied_torque| / 1.125. 같은 식으로 실기 cur_ma 와 비교. 저장 logs/rg/replay_1224.npz"""
import argparse, glob
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--num_envs", type=int, default=1024); ap.add_argument("--out", default="logs/rg/replay_1224.npz"); ap.add_argument("--set", nargs="*", default=[])
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args).app
import ast  # noqa: E402
import gymnasium as gym, numpy as np, pandas as pd, torch  # noqa: E402,E401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
import pipet_regrasp.tasks  # noqa: E402,F401

def main():
    cfg = parse_env_cfg("Pipet-RG2-Direct-v0", device=args.device, num_envs=args.num_envs); cfg.seed = 0
    for kv in args.set:
        k, v = kv.split("=", 1); assert hasattr(cfg, k), k; setattr(cfg, k, ast.literal_eval(v))
    env = gym.make("Pipet-RG2-Direct-v0", cfg=cfg); u = env.unwrapped; N, dev = u.num_envs, u.device
    import json
    DPR = np.array(json.load(open("deploy/bundles/RGSd/bundle.json"))["deg_per_rad"])   # 12-28: 실기 손의 도 단위는 관절마다 다르다 (57.3 이 아님)
    G, M, Q, C = [], [], [], []
    for f in sorted(glob.glob("deploy/logs/push_tip_20261223_155236/regrasp_*.csv")):
        x = pd.read_csv(f); x = x[x.phase == "재파지"].head(100); g = lambda c: x[[f"{c}_{i}" for i in range(20)]].to_numpy(float)  # noqa: E731,B023
        G.append(g("goal_deg") / DPR); M.append(g("goal_ma")); Q.append(g("q_deg") / DPR); C.append(np.abs(g("cur_ma")))
    G, M, Q, C = map(np.array, (G, M, Q, C))                              # [16, 100, 20]
    z = np.load("logs/rg/rb_RGSd_delay0_traj.npz"); ok = np.where(z["fail"] < .5)[0]
    S = z["tgt"][1:101][:, ok].transpose(1, 0, 2)                         # tgt[k] 는 step 전 값 -> step k 에서 쓴 목표는 tgt[k+1]
    P = np.pad(G, ((0, 0), (3, 3), (0, 0)), "edge"); Gs = np.stack([P[:, i:i + 100] for i in range(7)]).mean(0)
    n = N // 4; grp = torch.arange(N, device=dev) // n; grp.clamp_(max=3); T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    tgt = torch.zeros(N, 100, 20, device=dev); ma = torch.full((N, 100, 20), float("nan"), device=dev); i = torch.arange(N, device=dev)
    for a, (g, m) in enumerate(((G, M), (Gs, M), (S, None))):
        s = grp == a; tgt[s] = T(g)[i[s] % len(g)]
        if m is not None: ma[s] = T(m)[i[s] % len(m)]
    step, orig = [0], u._pre_physics_step
    def pre(act):
        orig(act); k = step[0]
        if k < 100:
            s = grp < 3; u.hand_target[s] = tgt[s, k]; mm = ma[:, k]; u.goal_ma[:] = torch.where(torch.isnan(mm), u.goal_ma, mm.to(u.goal_ma.dtype))
    u._pre_physics_step = pre; u.set_eval(True); acc = []
    oa = u._apply_action
    def app_a():
        oa(); acc[-1].append(u.robot.data.applied_torque.torch[:, u.hand_idx].abs().clone())
    u._apply_action = app_a
    alive, cur, i2, q = torch.ones(N, dtype=torch.bool, device=dev), [], [], []
    with torch.inference_mode():
        env.reset(); act = torch.zeros(N, int(cfg.action_space), device=dev)
        for k in range(100):
            step[0] = k; acc.append([]); env.step(act); t = torch.stack(acc[-1]) / 1.125; acc[-1] = None
            alive &= ~(u.episode_length_buf <= u.k_start + 1) if k > 2 else alive
            cur.append(t.mean(0).cpu().numpy()); i2.append((t ** 2).mean(0).cpu().numpy()); q.append(u.hand_q.cpu().numpy().copy())
    cur, i2, q, al, gp = np.stack(cur, 1), np.stack(i2, 1), np.stack(q, 1), alive.cpu().numpy(), grp.cpu().numpy()
    np.savez(args.out, cur=cur, i2=i2, q=q, alive=al, grp=gp, real_q=Q, real_cur=C, real_goal=G)
    fin = lambda c: [int(c[..., 4 * f:4 * f + 4].sum(-1).mean()) for f in range(5)]  # noqa: E731
    print("[replay] 실기 잰 값: 전류합 %.0f mA, 1초당 발열 %.3f A2, 손가락 %s" % (C.sum(-1).mean(), ((C / 1e3) ** 2).sum(-1).mean(), fin(C)))
    for a, nm in enumerate(("실기 목표", "실기 목표 부드럽게", "sim 정책 목표", "규칙 5 s")):
        s = (gp == a) & al; c = cur[s] * 1e3
        e = "" if a else ", 관절각 차 sim-실기 중앙 %.2f deg" % np.degrees(np.median(np.abs(q[s] - Q[np.where(s)[0] % 16])))
        print("[replay] %s: 안 놓침 %.0f %% (n %d), 전류합 %.0f mA, 1초당 발열 %.3f A2, 손가락 %s%s" % (nm, 100 * al[gp == a].mean(), (gp == a).sum(), c.sum(-1).mean(), i2[s].sum(-1).mean(), fin(c), e))

main(); app.close()
