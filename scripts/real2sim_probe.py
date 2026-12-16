"""real2sim (2026-12-13, docs/real2sim_1214.md 2 단계): rdy_push_tip 저장본 시작 (k_start) 에서 손을 가만히 두고 (행동 0 = 참조 목표 그대로)
실기와 같은 항목을 같은 순서로 잰다 -> 실기 기록과 나란히 비교, 보정 손잡이를 바꿔 가며 '손 가만히 판정 시험' 을 돌린다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/real2sim_probe.py --headless --num_envs 256 --secs 4 --out logs/p4/r2s_base.npz
    # 보정 손잡이 (학습 없이 바로):
    #   --set start_push3_deg=10           env_cfg 값 바꾸기 (여러 개 가능)
    #   --push F04_J02=5,F04_J03=5         관절별 목표 더 밀기 [deg] (행동으로 넣음, 잔차 한계 안에서)
    #   --effort 0.5                       손 관절 힘 상한 [N·m] (모든 손 관절)
    #   --real real.npz --real_q           실기 q (평균) 로 sim 손 자세를 덮어쓰고 목표도 그 자세로 (그 뒤 안정화)
    #   --real real.npz                    비교표만 (실기 기록과 sim 을 관절별·패드별로 나란히)

실기 기록 형식 (npz 또는 csv 헤더): q (T, 20) rad, target (T, 20) rad, current (T, 20) mA, tactile (T, 18) hPa.
채널 순서 = deploy/policy_runner.py 와 같다: 관절 HAND_DOFS (엄지 F01 J01..J04, 검지 F02 .., 소지 F05), 촉각 TACTILE18 (손가락마다 끝 Link05·S 2f·S 2f-1, 손바닥 3).
판정 (합격 기준, 실기처럼): 놓침 ~ 0 %, 손 안 회전 < 5°, 촉각 접촉 패턴과 전류가 실기와 비슷.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Pipet-Grasp4Press-P4Hd2-Direct-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--secs", type=float, default=4.0, help="손 가만히 둘 시간 (대기 구간 ~2 s 를 넘으면 딸깍 구간도 행동 0 으로)")
parser.add_argument("--set", nargs="*", default=[], help="env_cfg 값: 이름=값")
parser.add_argument("--push", default="", help="관절별 목표 더 밀기 [deg]: F04_J02=5,F05_J03=3 (rh_ 생략)")
parser.add_argument("--effort", type=float, default=None, help="손 관절 힘 상한 [N·m]")
parser.add_argument("--real", default=None, help="실기 기록 (npz 또는 csv)")
parser.add_argument("--real_q", action="store_true", help="실기 q 평균으로 sim 손 자세·목표를 덮어씀")
parser.add_argument("--out", default=None, help="sim 기록 npz")
parser.add_argument("--pip_shift", default="", help="피펫을 손바닥 좌표에서 x,y,z mm 옮겨 시작 (12-14: 기하 갭 sweep)")
parser.add_argument("--pip_grid", default=None, help="12-15: npy (M, 4) = dx, dy, dz [mm 손바닥], roll [deg 피펫 축]. env i 는 행 i % M (한 번에 M 개 자세)")
parser.add_argument("--pip_roll", type=float, default=0.0, help="12-15: 피펫을 자기 축 (root z) 둘레로 이만큼 돌려 시작 [deg]")
parser.add_argument("--rule_push", action="store_true", help="12-15: 2 s 뒤 엄지를 실기 규칙처럼 push_tip 목표로 (800 mA 는 env 딸깍 구간 그대로). 실기 규칙 = 4/4 딸깍, 피펫 거의 안 움직임")
parser.add_argument("--h3", type=float, default=0.0, help="몸통 외란 (팔 흔들림 흉내) 켤 확률. 0 = 끔 (시작 파지만), 학습 설정은 0.7")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pipet_regrasp.tasks  # noqa: E402,F401
from pipet_regrasp.click import pipette_in_palm  # noqa: E402
from pipet_regrasp.scene_cfg import HAND_DOFS, LAB, TACTILE18  # noqa: E402

KT = 1.125   # 토크 상수 N·m/A (upstream, env 와 같음)
FINGER = ["엄지", "검지", "중지", "약지", "소지"]


def load_real(path):
    if path.endswith(".npz"):
        d = np.load(path)
        return {k: np.asarray(d[k], dtype=np.float64) for k in ("q", "target", "current", "tactile") if k in d}
    import csv
    rows = list(csv.DictReader(open(path)))
    out = {}
    for key, n in (("q", 20), ("target", 20), ("current", 20), ("tactile", 18)):
        cols = [f"{key}{i}" for i in range(n)]
        if all(c in rows[0] for c in cols):
            out[key] = np.array([[float(r[c]) for c in cols] for r in rows])
    return out


def set_cfg(cfg, kv):
    for s in kv:
        k, v = s.split("=", 1)
        old = getattr(cfg, k)
        val = type(old)(v) if old is not None and not isinstance(old, bool) else (v.lower() in ("1", "true") if isinstance(old, bool) else float(v))
        setattr(cfg, k, val)
        print(f"[r2s] cfg.{k} = {val} (전 {old})")


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.p4f_force_n = (0.0, 0.0)          # 버튼 외력·몸통 외란 끔: 시작 파지만 본다
    cfg.h3_on_prob = args.h3
    set_cfg(cfg, args.set)
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    N, dev = u.num_envs, u.device
    real = load_real(args.real) if args.real else {}

    if args.effort is not None:
        lim = torch.full((N, len(u.hand_idx)), args.effort, device=dev)
        u.robot.write_joint_effort_limit_to_sim_index(limits=lim, joint_ids=u.hand_idx)
        print(f"[r2s] 손 관절 힘 상한 {args.effort} N·m")

    env.reset()
    assert int(u.cfg.action_space) == 20 and not u.cfg.warp_max, "행동 20 = 손 관절 잔차 (HAND_DOFS 순서) 인 task 만"
    act = torch.zeros(N, 20, device=dev)
    rmax = float(u.cfg.residual_max_rad) * u._rscale                    # 관절별 잔차 한계 [rad] (대기 구간)
    off = torch.zeros(20, device=dev)                       # 관절별 목표 더하기 [rad]
    for s in filter(None, args.push.split(",")):
        j, d = s.split("=")
        off[HAND_DOFS.index("rh_" + j if not j.startswith("rh_") else j)] += math.radians(float(d))
    if args.real_q:
        assert "q" in real, "--real_q 는 --real 에 q 가 있어야 한다"
        qr = torch.tensor(real["q"].mean(0), dtype=torch.float32, device=dev)
        u.robot.write_joint_position_to_sim_index(position=qr.expand(N, 20).contiguous(), joint_ids=u.hand_idx)
        u.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(N, 20, device=dev), joint_ids=u.hand_idx)
        # 목표도 실기 목표 (없으면 실기 q) 로: 참조 목표와의 차이를 행동으로 (잔차 한계 안에서). 참조 목표 = 행동 0 한 step 뒤의 관절 목표
        env.step(torch.zeros(N, 20, device=dev))
        tr = torch.tensor((real.get("target", real["q"])).mean(0), dtype=torch.float32, device=dev)
        off += tr - u.robot.data.joint_pos_target.torch[0, u.hand_idx]
        print(f"[r2s] 실기 q 로 덮어씀 (목표 차이 최대 {math.degrees(float(off.abs().max())):.1f}°)")
    if off.abs().max() > 0:
        if (off.abs() > rmax).any():
            print(f"[r2s] 경고: 잔차 한계를 넘는 관절은 잘림: " + ", ".join(HAND_DOFS[j][3:] for j in torch.nonzero(off.abs() > rmax).flatten().tolist()))
        act[:] = (off / rmax).clamp(-1, 1)                    # 행동 20 칸 = 손 관절 잔차 (env 순서 = HAND_DOFS). 딸깍 구간은 잔차 한계가 달라 크기가 바뀜

    if args.pip_grid:
        from pipet_regrasp.click import quat_apply, quat_mul
        G = torch.tensor(np.load(args.pip_grid), dtype=torch.float32, device=dev)
        g = G[torch.arange(N, device=dev) % G.shape[0]]
        h = torch.deg2rad(g[:, 3]) / 2
        rz = torch.stack([torch.zeros_like(h), torch.zeros_like(h), torch.sin(h), torch.cos(h)], -1)
        rp = u.pip.data.root_pose_w.torch.clone()
        rp[:, 3:] = quat_mul(rp[:, 3:], rz)
        rp[:, :3] += quat_apply(u.body_quat(u.palm_body), g[:, :3] * 1e-3)
        u.pip.write_root_pose_to_sim_index(root_pose=rp)
        u.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        for _ in range(4):
            env.step(act)
        print(f"[r2s] 피펫 자세 격자 {G.shape[0]} 개 (env 당 {N // G.shape[0]})")
    if args.pip_roll:
        from pipet_regrasp.click import quat_mul
        h = math.radians(args.pip_roll) / 2
        rz = torch.tensor([0.0, 0.0, math.sin(h), math.cos(h)], device=dev).expand(N, 4)   # xyzw, 피펫 자기 z 둘레
        rp = u.pip.data.root_pose_w.torch.clone()
        rp[:, 3:] = quat_mul(rp[:, 3:], rz)
        u.pip.write_root_pose_to_sim_index(root_pose=rp)
        u.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        for _ in range(4):
            env.step(act)
        print(f"[r2s] 피펫 자기 축 둘레 {args.pip_roll}° 돌림 (정착 4 step)")
    if args.pip_shift:
        from pipet_regrasp.click import quat_apply
        dv = torch.tensor([float(v) for v in args.pip_shift.split(",")], device=dev) * 1e-3
        pq = u.body_quat(u.palm_body)
        rp = u.pip.data.root_pose_w.torch.clone()
        rp[:, :3] += quat_apply(pq, dv.expand(N, 3))
        u.pip.write_root_pose_to_sim_index(root_pose=rp)
        u.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        for _ in range(4):
            env.step(act)
        print(f"[r2s] 피펫 손바닥 좌표 {args.pip_shift} mm 옮김 (정착 4 step)")
    p0, q0 = pipette_in_palm(u)
    tc = LAB["tactile"]
    nf = 15
    idle = torch.tensor([tc["idle_hpa"]["finger"]] * nf + [tc["idle_hpa"]["palm"]] * 3, device=dev)
    rise = torch.tensor(tc["contact_abs_hpa"], device=dev) - idle
    T = int(round(args.secs / u.step_dt))
    rec = {k: [] for k in ("q", "target", "current", "tactile", "finger_n", "slip_mm", "slip_deg", "btn_mm")}
    gone = torch.zeros(N, dtype=torch.bool, device=dev)
    if args.rule_push:
        import json as _json
        push4 = torch.tensor(_json.load(open("deploy/bundles/P4G_a_S/bundle.json"))["push_tip_rad"][:4], device=dev)
        t_click = int(round(2.0 / u.step_dt))
        fd = float(u.cfg.free_delta_rad)
        assert 0 in getattr(u.cfg, "free_joints", ()), "--rule_push 는 엄지가 자유 관절인 task (P4H) 만"
    for t in range(T):
        if args.rule_push and t >= t_click:                              # 엄지 목표를 push_tip 쪽으로 (step 당 최대 free_delta)
            act[:, :4] = ((push4 - u.hand_target[:, :4]) / fd).clamp(-1, 1)
        _, _, term, trunc, _ = env.step(act)
        d = u.robot.data
        rec["q"].append(d.joint_pos.torch[:, u.hand_idx].clone())
        rec["target"].append(d.joint_pos_target.torch[:, u.hand_idx].clone())
        rec["current"].append(d.applied_torque.torch[:, u.hand_idx].abs() / KT * 1e3)
        f_t = u.tact_force_conservative() if u.tact_cons else u.contact.data.net_forces_w.torch.norm(dim=-1)[:, u.cs_sensor]
        rec["tactile"].append(idle + rise * f_t / u.tactile_thr)          # 패드 전체 고르게 눌린다고 보고 hPa 로 (env 문턱과 같은 가정)
        rec["finger_n"].append(u.finger_force())
        p, q = pipette_in_palm(u)
        rec["slip_mm"].append((p - p0).norm(dim=-1) * 1e3)
        rec["slip_deg"].append(torch.rad2deg(2.0 * torch.acos((q * q0).sum(-1).abs().clamp(max=1.0))))
        rec["btn_mm"].append(u.button_pos()[:, u.press_idx] * 1e3)
        gone |= (term | trunc).bool() & ~u.success.bool()
        if bool((term | trunc).all()):
            break
    S = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}        # (T, N, ...)
    S["gone"] = gone.cpu().numpy()
    S["dt"] = u.step_dt

    # ---------- 요약 ----------
    tt = np.arange(S["q"].shape[0]) * u.step_dt
    print(f"\n[r2s] 손 가만히 {tt[-1] + u.step_dt:.1f} s, env {N}: 놓침 {S['gone'].mean() * 100:.1f} %")
    for ts in (0.5, 1.0, 2.0, args.secs):
        i = min(int(round(ts / u.step_dt)) - 1, len(tt) - 1)
        fn = np.median(S["finger_n"][i], 0)
        print(f"  t={ts:.1f}s 손 안 밀림 중앙 {np.median(S['slip_mm'][i]):.1f} mm / {np.median(S['slip_deg'][i]):.1f}°, 90% {np.percentile(S['slip_deg'][i], 90):.1f}° | "
              f"손가락 힘 중앙 " + " ".join(f"{FINGER[f]} {fn[f]:.2f}" for f in range(5)) + " N | 버튼 " + f"{np.median(S['btn_mm'][i]):.1f} mm")
    if args.rule_push:
        i2 = int(round(2.0 / u.step_dt))
        bmax = S["btn_mm"][i2:].max(0)
        smax, dmax = S["slip_mm"][i2:].max(0) - S["slip_mm"][i2 - 1], S["slip_deg"][i2:].max(0) - S["slip_deg"][i2 - 1]
        alive = ~S["gone"]
        print(f"[r2s] 규칙 누르기: 버튼 최대 중앙 {np.median(bmax):.1f} mm, 10 mm 이상 {np.mean(bmax >= 10) * 100:.1f} % | "
              f"누르는 동안 더 밀림 중앙 {np.median(smax[alive]):.1f} mm / {np.median(dmax[alive]):.1f}°, 5 mm·5° 안 {np.mean((smax < 5) & (dmax < 5) & alive) * 100:.1f} %")
        qth = np.degrees(S["q"][:, :, 2])
        print(f"[r2s] 엄지 J03 (굽힘) 시작 {np.median(qth[i2 - 1]):.1f}° -> 끝 {np.median(qth[-1]):.1f}° (실기: 딸깍 때 J2 ≈ 57°, 막힘)")
    w = slice(0, min(int(round(2.0 / u.step_dt)), len(tt)))              # 실기 기록 2 s 와 같은 창
    sim_q = S["q"][w].mean((0, 1)); sim_tg = S["target"][w].mean((0, 1)); sim_c = S["current"][w].mean((0, 1)); sim_t = S["tactile"][w].mean((0, 1))
    sim_on = (S["tactile"][w] >= tc["contact_abs_hpa"]).mean((0, 1)) * 100
    rq = real.get("q"); rt = real.get("target"); rc = real.get("current"); rtac = real.get("tactile")
    print("\n관절 (처음 2 s 평균) | sim q / 목표-q / 전류 mA" + (" || 실기 q / 목표-q / 전류 mA | 차이 q" if rq is not None else ""))
    for j, n in enumerate(HAND_DOFS):
        line = f"  {n[3:]:9s} {math.degrees(sim_q[j]):7.1f}° {math.degrees(sim_tg[j] - sim_q[j]):6.1f}° {sim_c[j]:6.0f}"
        if rq is not None:
            dq = math.degrees(sim_q[j] - rq[:, j].mean())
            lag = math.degrees((rt[:, j] - rq[:, j]).mean()) if rt is not None else float("nan")
            cur = rc[:, j].mean() if rc is not None else float("nan")
            line += f" || {math.degrees(rq[:, j].mean()):7.1f}° {lag:6.1f}° {cur:6.0f} | {dq:+6.1f}°" + ("  <-- 5° 넘게 다름" if abs(dq) > 5 else "")
        print(line)
    print("\n촉각 패드 (처음 2 s) | sim hPa 평균 / 접촉 비율" + (" || 실기 hPa 평균 / 접촉 비율" if rtac is not None else ""))
    for k, n in enumerate(TACTILE18):
        line = f"  {n[3:]:16s} {sim_t[k]:7.1f} {sim_on[k]:5.0f} %"
        if rtac is not None:
            ron = (rtac[:, k] >= tc["contact_abs_hpa"]).mean() * 100
            line += f" || {rtac[:, k].mean():7.1f} {ron:5.0f} %" + ("  <-- 접촉 다름" if (ron >= 50) != (sim_on[k] >= 50) else "")
        print(line)
    if args.out:
        np.savez_compressed(args.out, joints=np.array(HAND_DOFS), pads=np.array(TACTILE18), args=str(vars(args)), p0_palm=p0.cpu().numpy(), q0_palm=q0.cpu().numpy(), **S)   # p0, q0: 정착 뒤 손 안 피펫 자세 (12-15, 시작 상태 만들기용)
        print(f"\n[r2s] 저장 {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
