"""P0-a (2026-12-09): P4F 에서 패들이 ~5 mm 에서 멈추는 원인 찾기.

P4F env 를 행동 0 (규칙 4지 자세) 으로 돌리고 env 마다 버튼 외력 크기를 다르게 (원뿔 0, 작용점 고정) 준다.
step 마다 버튼 깊이, 손가락별 이젝터 접촉력 (엄지..소지), 이젝터 관절 강성·한계를 기록해 힘-깊이 곡선과 '누가 막나' 를 본다.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0a_paddle_probe.py --headless --num_envs 64 --out logs/p4/p0a/probe.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp4Press-P4F-Direct-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--forces", default="0,2,4,6,8,10,12,14,16,20")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.p4f_cone_deg, cfg.p4f_len_mm, cfg.p4f_wid_mm, cfg.p4f_onset_s, cfg.p4f_grid = 0.0, 0.0, 0.0, (0.0, 0.0), 0
    cfg.dr_btn_k = (1.0, 1.0)
    from isaaclab.sensors import ContactSensorCfg
    cfg.scene.ej_net = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Pipette/Geometry/base_link/ejector_link", track_contact_points=False)
    cfg.scene.pb_net = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Pipette/Geometry/base_link")
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    N, dev = u.num_envs, u.device
    F = torch.tensor([float(x) for x in args.forces.split(",")], device=dev)
    fid = torch.arange(N, device=dev) % len(F)
    u.set_eval(True) if hasattr(u, "set_eval") else None
    env.reset()
    u.f_mag[:] = F[fid]
    jn = list(u.pip.joint_names)
    bi = u.pip_btn_idx[u.press_idx] if isinstance(u.pip_btn_idx, list) else int(torch.as_tensor(u.pip_btn_idx)[u.press_idx])
    print("[p0a] 피펫 관절", jn, "누르는 관절", jn[bi])
    print("[p0a] 강성", u.pip.data.joint_stiffness.torch[0, bi].item(), "감쇠", u.pip.data.joint_damping.torch[0, bi].item(),
          "한계", u.pip.data.joint_pos_limits.torch[0, bi].tolist(), "목표", u.pip.data.joint_pos_target.torch[0, bi].item())
    for a in ("joint_friction_coeff", "joint_dynamic_friction_coeff", "joint_viscous_friction_coeff", "joint_armature"):
        if hasattr(u.pip.data, a):
            v = getattr(u.pip.data, a); v = v.torch if hasattr(v, "torch") else v
            print("[p0a]", a, v[0].tolist())
    zero = torch.zeros(N, int(u.cfg.action_space), device=dev)
    rec = {"ejn": [], "pbn": [], "btn": [], "ef": [], "k": [], "fmag": [], "alive": []}
    T = int(u.max_episode_length - u.episode_length_buf[0].item()) - 1
    with torch.inference_mode():
        for t in range(T):
            env.step(zero)
            u.f_mag[:] = F[fid]                                          # 리셋된 env 도 같은 크기
            rec["ejn"].append(u.scene["ej_net"].data.net_forces_w.torch[:, 0].cpu().numpy())
            rec["pbn"].append(u.scene["pb_net"].data.net_forces_w.torch[:, 0].cpu().numpy())
            rec["btn"].append(u.pip.data.joint_pos.torch[:, bi].cpu().numpy())
            rec["ef"].append(u.ejector_force().cpu().numpy())
            rec["k"].append(u.episode_length_buf.cpu().numpy())
            rec["fmag"].append((u.f_mag * ((u.episode_length_buf.float() - u.n_policy - u.f_on) / u._ramp).clamp(0, 1)).cpu().numpy())
            rec["alive"].append((u.fail_reason == 0).cpu().numpy() if hasattr(u, "fail_reason") else np.ones(N, bool))
    out = {k: np.stack(v) for k, v in rec.items()}
    out["F"], out["fid"], out["n_policy"] = F.cpu().numpy(), fid.cpu().numpy(), u.n_policy
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)
    b, ef = out["btn"], out["ef"]
    print("[p0a] 크기 N | 최대 깊이 mm | 끝 깊이 mm | 끝 이젝터 접촉력 엄지/검지/중지/약지/소지 N")
    for i, f in enumerate(out["F"]):
        m = out["fid"] == i
        print("[p0a] %5.1f | %6.2f | %6.2f | %s" % (f, 1e3 * np.abs(b[:, m]).max(0).mean(), 1e3 * np.abs(b[-1, m]).mean(),
                                                  " ".join("%.2f" % x for x in ef[-1, m].mean(0))),
              "| 이젝터 net 접촉 %s N, 본체 net %s N" % (np.round(out["ejn"][-1, m].mean(0), 2), np.round(out["pbn"][-1, m].mean(0), 2)))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
