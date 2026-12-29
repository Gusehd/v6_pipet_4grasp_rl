"""12-29: 팁 끼우기처럼 피펫을 긴 축 위쪽으로 밀어서 (물리로) 밀린 시작 상태를 만든다. snap_shift_1228.py (순간이동) 는 손가락과 겹쳐 튀어서 못 쓴다.
규칙 자세 (행동 0) 로 쥔 채: 1 초 동안 피펫을 위로 0 -> D mm (env 마다 0..dmax 고르게) 스프링으로 끌고 (옆·기울기도 스프링으로 붙잡음 = 랙에 꽂힌 팁), 놓고 0.9 초 가라앉힌 뒤 저장. 미는 것은 시작 상태를 만들 때만.
(처음엔 힘 0-30 N 으로 계속 밀었는데 5 N 넘으면 피펫이 손에서 빠져나가 버렸다. 실제는 팔이 내려간 만큼만 밀린다)
한계: 실제 끼우기는 고리 쥐기 (grasp4) 로 하는데 여기서는 누르기 준비 자세에서 민다. 실제로 몇 mm 밀리는지도 모른다.
    isaaclab.sh -p scripts/push_snap_1229.py --headless --num_envs 1024 --dmax 12 --out logs/p4/snap_push_1229.pt"""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--num_envs", type=int, default=1024); ap.add_argument("--dmax", type=float, default=12.0)
ap.add_argument("--snap", default="logs/p4/snap_r2s_1215.pt"); ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); app = AppLauncher(args).app
import gymnasium as gym, os, torch  # noqa: E401,E402
import pipet_regrasp.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pipet_regrasp.click import pipette_in_palm, quat_apply, quat_conj  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.env_h2 import SNAP_BUF  # noqa: E402
T = "Pipet-Grasp4Press-P4Ht3c-Direct-v0"
cfg = parse_env_cfg(T, device=args.device, num_envs=args.num_envs); cfg.h2_snapshot = os.path.abspath(args.snap)
env = gym.make(T, cfg=cfg); u = env.unwrapped; N = args.num_envs; UP, HOLD = 20, 18
D = torch.rand(N, device=u.device) * args.dmax * 1e-3; F = torch.zeros(N, device=u.device); KP, KD, KR, CR = 400.0, 8.0, 1.0, 0.03; ez = torch.tensor([[0., 0., 1.]], device=u.device).expand(N, 3)
u._sample_wrench = lambda ids: None                                         # 임의 외란은 끔. 아래에서 직접 준다
with torch.inference_mode():
    obs, _ = env.reset(); k0 = u.episode_length_buf.clone(); p0, q0 = (x.clone() for x in pipette_in_palm(u)); sid = u.snap_id.clone(); jump = None
    act = torch.zeros(N, int(u.cfg.action_space), device=u.device)
    pw0 = u.pip.data.root_pose_w.torch.clone(); axw = quat_apply(pw0[:, 3:], ez); st = {"n": 0}; apply0 = u._apply_action
    nsub = UP * u.cfg.decimation; print("[push] 물리 dt %.4f s, 피펫 무게 %.3f kg" % (u.physics_dt, float(u.pip.data.body_mass.torch[0].sum())))
    def hook():                                                             # 물리 step 마다: 목표 (시작 자리 + 축 방향 D) 로 당기는 스프링. 돌림 (축 둘레) 은 자유
        apply0(); st["n"] += 1
        if st["n"] <= nsub:
            pose, vel = u.pip.data.root_pose_w.torch, u.pip.data.root_vel_w.torch; w = min(1.0, st["n"] / (0.7 * nsub))
            f = KP * (pw0[:, :3] + axw * (D * w)[:, None] - pose[:, :3]) - KD * vel[:, :3]; n = f.norm(dim=-1, keepdim=True); f = f * (40.0 / n.clamp(min=40.0))
            a = quat_apply(pose[:, 3:], ez); t = KR * torch.linalg.cross(a, axw) - CR * (vel[:, 3:] - (vel[:, 3:] * a).sum(-1, keepdim=True) * a)
            u.w_force[:] = f; u.w_torque[:] = t; F[:] = torch.maximum(F, (f * axw).sum(-1))
        else: u.w_force[:] = 0.0; u.w_torque[:] = 0.0
        u._apply_wrench()
    u._apply_action = hook
    for i in range(UP + HOLD):
        obs, _, _, _, _ = env.step(act)
        if i == UP - 1: pk = pipette_in_palm(u)[0].clone()
    m = u.episode_length_buf == k0 + UP + HOLD; p, q = pipette_in_palm(u); org = u.scene.env_origins; o = obs
    R, P = u.robot.data, u.pip.data
    d = {"joint_pos": R.joint_pos.torch, "joint_vel": R.joint_vel.torch, "joint_tgt": R.joint_pos_target.torch,
         "root_pose": torch.cat([R.root_pose_w.torch[:, :3] - org, R.root_pose_w.torch[:, 3:]], -1), "pip_root_pose": torch.cat([P.root_pose_w.torch[:, :3] - org, P.root_pose_w.torch[:, 3:]], -1),
         "pip_root_vel": P.root_vel_w.torch, "pip_joint_pos": P.joint_pos.torch, "pip_joint_vel": P.joint_vel.torch, "tau_obs": o["policy"][:, 60:80], "tact_obs": o["policy"][:, 80:80 + u.n_tact]}
    for k in SNAP_BUF: d[k] = getattr(u, k)
    for k, v in u.dr.items(): d["dr_" + k] = v
    ax = quat_apply(q0, ez); dp = (p - p0) * 1e3; al = (dp * ax).sum(-1)
    d.update(finger_force=u.finger_force(), btn_m=u.button_pos()[:, u.press_idx], push_n=F, push_mm=D * 1e3, shift_ax=al, shift_side=(dp - al[:, None] * ax).norm(dim=-1), peak_ax=((pk - p0) * 1e3 * ax).sum(-1),
             tilt_deg=torch.rad2deg(2 * torch.acos((q * q0).sum(-1).abs().clamp(max=1))), src_id=sid)
    S = {k: v[m].detach().clone().cpu() for k, v in d.items()}
S["k"] = int(k0[0]); torch.save(S, args.out); f, al, sd, tl, ff = S["push_mm"], S["shift_ax"], S["shift_side"], S["tilt_deg"], S["finger_force"]
print("[push] 저장 %s: %d / %d (시작 step %d)" % (args.out, len(f), N, S["k"]))
for a in range(0, int(args.dmax), 2):
    s = (f >= a) & (f < a + 2); g = lambda x: "%.1f/%.1f/%.1f" % tuple(torch.quantile(x[s].float(), torch.tensor([.1, .5, .9])).tolist())
    if s.any(): print("[push] 민 거리 %2d-%2d mm (%d): 미는 동안 위로 %s mm, 힘 최대 %s N -> 놓은 뒤 위로 %s mm, 옆 %s mm, 기울기 %s deg | 중지 힘 %s N, 손가락 접촉 수 %.1f" % (a, a + 2, s.sum(), g(S['peak_ax']), g(S['push_n']), g(al), g(sd), g(tl), g(ff[:, 2]), (ff[s, 1:] > .1).float().sum(-1).mean()))
print("[push] 끝", flush=True); env.close(); app.close()
