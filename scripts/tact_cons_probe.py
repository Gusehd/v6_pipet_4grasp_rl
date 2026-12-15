"""보수적 촉각이 왜 꺼지는지 채널별로 잰다 (2026-12-10). 행동 0 (기준 동작 그대로) 으로 한 에피소드.
피펫 접촉이 있는 step 중 (1) 힘 > 문턱, (2) 패드 중앙 (rho < r_frac), (3) 수직 (cone 안), 셋 다 (= 보수적 1), 예전 net 모델 1 의 비율.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/tact_cons_probe.py --headless --num_envs 128
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp4Press-P4GT-Direct-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--r_frac", type=float, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401

LAB = ["엄지끝", "엄지P2", "엄지P3", "검지끝", "검지P2", "검지P3", "중지끝", "중지P2", "중지P3",
       "약지끝", "약지P2", "약지P3", "소지끝", "소지P2", "소지P3", "손바닥1", "손바닥2", "손바닥3"]


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.r_frac is not None:
        cfg.tact_r_frac = args.r_frac
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    N, dev, c = u.num_envs, u.device, u.cfg
    env.reset()
    zero = torch.zeros(N, int(u.cfg.action_space), device=dev)
    T = int(u.max_episode_length) - 2
    K = 18
    cnt = {k: torch.zeros(2, K, device=dev) for k in ("cont", "thr", "center", "cone", "cons", "net")}
    rho_l, cos_l, fn_l = [[] for _ in range(K)], [[] for _ in range(K)], [[] for _ in range(K)]
    for t in range(T):
        env.step(zero)
        ph = 1 if int(u.episode_length_buf[0]) >= u.n_policy else 0     # 0 = 기다림, 1 = 엄지 누르기
        fm = torch.stack([s.data.force_matrix_w.torch[:, 0] for s in u._pc_tact], 1)
        cp = torch.stack([s.data.contact_pos_w.torch[:, 0] for s in u._pc_tact], 1)
        bp = torch.stack([s.data.pos_w.torch[:, 0] for s in u._pc_tact], 1)
        bq = torch.stack([s.data.quat_w.torch[:, 0] for s in u._pc_tact], 1)
        w = fm.norm(dim=-1)
        ws = w.sum(-1)
        pw = (torch.nan_to_num(cp) * w[..., None]).sum(2) / ws[..., None].clamp(min=1e-9)
        n, k = bp.shape[:2]
        pl = quat_apply_inverse(bq.reshape(-1, 4), (pw - bp).reshape(-1, 3)).reshape(n, k, 3) - u._pad_c
        fl = quat_apply_inverse(bq.reshape(-1, 4), fm.sum(2).reshape(-1, 3)).reshape(n, k, 3)
        ar = torch.arange(k, device=dev)
        rho = torch.sqrt((pl[:, ar, u._pad_u] / u._pad_h[:, 0]).square() + (pl[:, ar, u._pad_v] / u._pad_h[:, 1]).square())
        fn = (fl * u._pad_n).sum(-1)
        cos = fn / fl.norm(dim=-1).clamp(min=1e-9)
        thr = u.tactile_thr[None]
        cont = ws > 0.1
        net = u.contact.data.net_forces_w.torch.norm(dim=-1)[:, u.cs_sensor] > thr
        a_thr = cont & (fl.norm(dim=-1) > thr)
        a_cen = cont & (rho < c.tact_r_frac)
        a_cone = cont & (cos > u._pad_cos)
        cons = cont & a_cen & a_cone & (fn > thr)
        for key, m in (("cont", cont), ("thr", a_thr), ("center", a_cen), ("cone", a_cone), ("cons", cons), ("net", net)):
            cnt[key][ph] += m.float().sum(0)
        if ph == 1:
            for j in range(K):
                m = cont[:, j]
                if m.any():
                    rho_l[j].append(rho[m, j]); cos_l[j].append(cos[m, j]); fn_l[j].append(fl[m, j].norm(dim=-1))
    print("문턱 [N] 손가락 %.2f, 손바닥 %s" % (float(u.tactile_thr[0]), [round(float(x), 2) for x in u.tactile_thr[15:]]))
    for ph, name in ((0, "기다림 2 s"), (1, "엄지 누르기 4 s")):
        print("== %s: 피펫 접촉 step 중 비율 [%%] (접촉 step 수)" % name)
        print("%-7s %7s %6s %6s %6s %7s %7s" % ("채널", "접촉수", "힘>문턱", "중앙", "수직", "보수적1", "net1"))
        for j in range(K):
            n_c = float(cnt["cont"][ph, j])
            if n_c < 1:
                continue
            p = lambda key: 100.0 * float(cnt[key][ph, j]) / n_c     # noqa: E731
            print("%-7s %7d %6.0f %6.0f %6.0f %7.0f %7.0f" % (LAB[j], n_c, p("thr"), p("center"), p("cone"), p("cons"), p("net")))
    print("== 누르기 구간, 접촉 시 중앙값: rho (중앙 기준 %.2f), cos (기준 %.2f), 힘 [N]" % (c.tact_r_frac, float(u._pad_cos)))
    for j in range(K):
        if rho_l[j]:
            r, cs, f = torch.cat(rho_l[j]), torch.cat(cos_l[j]), torch.cat(fn_l[j])
            print("%-7s rho %.2f  cos %.2f  힘 %.2f" % (LAB[j], float(r.median()), float(cs.median()), float(f.median())))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
