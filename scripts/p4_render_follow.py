"""(2026-12-09 p4_render.py 복사: 카메라가 매 프레임 피펫을 따라감 = 집기부터 전체 규칙 동작용)
P4 (4지 파지 + 규칙 엄지 누르기) 평가 궤적 하나를 다시 그려 영상으로 (2026-12-08).

궤적 = eval_policy.py 를 RECORD_POSE=1 로 돌리면 남는 <run>/p4_traj_<N>[_tag].npz (첫 에피소드, env 마다).
regrasp_render.py 를 복사해 고쳤다. 패널: 전체 장면 | 엄지·버튼 가까이 | 촉각 0/1 (정책이 보는 값) + 버튼 깊이·손 안 피펫 자세 오차 그래프.
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz <run>/p4_traj_1024_P4_S1.npz --kind succ --out <run>/video/succ.mp4
--kind: succ / fail / any (--rank 로 같은 종류의 몇 번째), --env 를 주면 그 env.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", required=True)
parser.add_argument("--env", type=int, default=None)
parser.add_argument("--kind", default="succ", choices=("succ", "fail", "any"))
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--title", default="")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pipet_regrasp.click import PRESS_FACE, quat_apply  # noqa: E402
from pipet_regrasp.rec_cam import RecCam  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

d = np.load(args.npz)
DT = float(d["step_dt"])
F = lambda s: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", s)     # noqa: E731
TLAB = ["손가락%d %s" % (f, p) for f in range(1, 6) for p in ("P1 끝", "P2", "P3")] + ["손바닥 P1", "손바닥 P2", "손바닥 P3"]
FAIL = {0: "누르기 안 됨", 1: "놓침", 2: "기울기", 3: "힘 초과"}


def pick():
    ok = d["success"] > 0.5
    print("[render] 궤적 %d env, 누르기 성공 %.1f %%" % (len(ok), 100 * ok.mean()))
    if args.env is not None:
        return args.env
    idx = np.arange(len(ok))
    c = idx[ok] if args.kind == "succ" else (idx[~ok] if args.kind == "fail" else idx)
    if len(c) == 0:
        c = idx
    return int(c[min(args.rank, len(c) - 1)])


def quat_angle_deg(q, q0):
    return np.degrees(2 * np.arccos(np.clip(np.abs((q * q0).sum(-1)), 0, 1)))


def main():
    e = pick()
    live = np.isfinite(d["jq"][:, e, 0])
    NS = int(live.sum())
    ok = bool(d["success"][e] > 0.5)
    btn = d["btn"][:NS, e] / float(d["pressed_m"])                      # 성공 기준 깊이 대비
    pe = np.linalg.norm(d["p"][:NS, e] - d["tp"][e], axis=-1) * 1e3
    pd = quat_angle_deg(d["q"][:NS, e], d["tq"][e])
    k = d["k"][:NS, e]
    npol = int(d["n_policy"])
    print("[render] env %d, %s %s, %d step, 버튼 최대 %.0f %%, 자세 오차 처음 %.1f mm / %.1f deg, 끝 %.1f / %.1f"
          % (e, "성공" if ok else "실패", FAIL.get(int(d["fail"][e]), ""), NS, 100 * btn.max(), pe[0], pd[0], pe[-1], pd[-1]), flush=True)
    sc = PipetSim(num_envs=1, device=args.device, render=True)
    dev, org = sc.device, sc.origins
    p0 = d["pp"][0, e, :3] + org[0].cpu().numpy()
    W, H, PW = 960, 720, 420
    wide = RecCam("wide", (p0[0] + 0.45, p0[1] + 0.40, p0[2] + 0.25), (p0[0], p0[1], p0[2]), W, H, focal=20.0)
    # 가까이: 이젝터 누르는 점 (피펫 root = 노즐 끝에서 위로 약 20 cm, 2026-12-08 고침: 전에는 노즐 끝을 봐서 엄지·버튼이 안 보였다)
    q0 = torch.as_tensor(d["pp"][0, e, 3:7], dtype=torch.float32)[None]
    f0 = p0 + quat_apply(q0, torch.tensor(PRESS_FACE["ejector_joint"][0], dtype=torch.float32)[None])[0].numpy()
    near = RecCam("near", (f0[0] + 0.10, f0[1] - 0.08, f0[2] + 0.06), (f0[0], f0[1], f0[2]), 480, 360, focal=18.0)
    T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=dev)[None]     # noqa: E731
    wr = imageio.get_writer(args.out, fps=int(round(1 / DT)), quality=8, macro_block_size=8)
    for i in range(NS):
        q = T(d["jq"][i, e])
        for _ in range(2 if i == 0 else 1):
            rp = T(d["rp"][i, e]); rp[:, :3] += org
            sc.robot.write_root_pose_to_sim_index(root_pose=rp)
            sc.robot.write_joint_position_to_sim_index(position=q)
            sc.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            sc.robot.set_joint_position_target_index(target=q)
            pp = T(d["pp"][i, e]); pp[:, :3] += org
            sc.pip.write_root_pose_to_sim_index(root_pose=pp)
            sc.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
            sc.pip.write_joint_position_to_sim_index(position=T(d["pj"][i, e]))
            sc.scene.write_data_to_sim()
            sc.sim.step(render=True)
            sc.scene.update(sc.dt)
        pc = d["pp"][i, e, :3] + org[0].cpu().numpy()
        qc = torch.as_tensor(d["pp"][i, e, 3:7], dtype=torch.float32)[None]
        fc = pc + quat_apply(qc, torch.tensor(PRESS_FACE["ejector_joint"][0], dtype=torch.float32)[None])[0].numpy()
        wide.move((fc[0] + 0.40, fc[1] + 0.36, fc[2] + 0.18), (fc[0], fc[1], fc[2] - 0.05))
        near.move((fc[0] + 0.10, fc[1] - 0.08, fc[2] + 0.06), (fc[0], fc[1], fc[2]))
        im = Image.new("RGB", (W + 480 + PW, H), (24, 26, 30))
        im.paste(Image.fromarray(wide.rgb()), (0, 0))
        im.paste(Image.fromarray(near.rgb()), (W, 0))
        g = ImageDraw.Draw(im)
        # 아래 가운데: 손가락 접촉력 막대
        x0, y0 = W + 20, 380
        g.text((x0, y0), "손가락 피펫 접촉력 [N]", font=F(18), fill=(235, 235, 235))
        for f, nm in enumerate(("엄지", "검지", "중지", "약지", "소지")):
            v = float(np.nan_to_num(d["ff"][i, e, f]))
            yy = y0 + 34 + f * 52
            g.text((x0, yy), nm, font=F(16), fill=(235, 235, 235))
            g.rectangle([x0 + 50, yy + 4, x0 + 440, yy + 22], fill=(40, 42, 48))
            g.rectangle([x0 + 50, yy + 4, x0 + 50 + 390 * min(v / 8.0, 1.0), yy + 22], fill=(255, 170, 60) if f == 0 else (90, 200, 255))
            g.text((x0 + 380, yy + 24), "%.2f" % v, font=F(13), fill=(200, 200, 200))
        # 오른쪽: 촉각 + 그래프
        X0 = W + 480
        g.text((X0 + 14, 8), "촉각 (정책이 보는 0/1)", font=F(20), fill=(235, 235, 235))
        for j, lab in enumerate(TLAB):
            yy = 40 + j * 18 + (4 if j >= 15 else 0)
            on = d["tact"][i, e, j] > 0.5
            g.ellipse([X0 + 14, yy + 3, X0 + 26, yy + 15], fill=(90, 220, 120) if on else (60, 62, 70))
            g.text((X0 + 34, yy - 1), lab, font=F(13), fill=(235, 235, 235) if on else (130, 130, 135))
            h = d["tact"][: i + 1, e, j]
            hx0, hx1 = X0 + 150, X0 + PW - 14
            g.rectangle([hx0, yy + 4, hx1, yy + 14], fill=(40, 42, 48))
            for xx in hx0 + (hx1 - hx0) * np.nonzero(h > 0.5)[0] / NS:
                g.line([xx, yy + 4, xx, yy + 14], fill=(70, 170, 100))
        gy = 40 + 18 * 18 + 16
        g.text((X0 + 14, gy), "버튼 깊이 % (주황) · 자세 오차 mm (노랑) · deg (하늘)", font=F(14), fill=(235, 235, 235))
        px0, px1, py0, py1 = X0 + 36, X0 + PW - 14, gy + 26, H - 40
        X = lambda s: px0 + (px1 - px0) * s / NS                          # noqa: E731
        Y = lambda v, m: py1 - (py1 - py0) * min(max(v, 0.0), m) / m      # noqa: E731
        g.rectangle([px0, py0, px1, py1], fill=(34, 36, 42), outline=(90, 90, 90))
        ck = np.nonzero(k > npol)[0]
        if len(ck):
            g.rectangle([X(ck[0]), py0 + 1, px1 - 1, py1 - 1], fill=(44, 44, 58))
            g.text((X(ck[0]) + 3, py0 + 2), "누르기", font=F(13), fill=(160, 160, 200))
        g.line([px0, Y(1.0, 1.2), px1, Y(1.0, 1.2)], fill=(90, 220, 120), width=1)
        if i > 0:
            g.line([(X(s), Y(float(btn[s]), 1.2)) for s in range(i + 1)], fill=(255, 150, 60), width=3)
            g.line([(X(s), Y(float(pe[s]), 30.0)) for s in range(i + 1)], fill=(255, 220, 60), width=2)
            g.line([(X(s), Y(float(pd[s]), 30.0)) for s in range(i + 1)], fill=(120, 200, 255), width=2)
        g.text((X0 + 14, H - 24), "버튼 %.0f %%   자세 %.1f mm %.1f deg" % (100 * btn[i], pe[i], pd[i]), font=F(15), fill=(255, 230, 120))
        g.rectangle((0, 0, W, 46), fill=(0, 0, 0))
        ph = "누르기" if k[i] > npol else "대기 (누르기 준비 자세)"
        g.text((12, 6), "%4.1f s  %s  %s  env %d (%s%s)  %s" % ((i + 1) * DT, ph, "4지 파지 + 엄지", e, "성공" if ok else "실패",
                                                                         "" if ok else " " + FAIL.get(int(d["fail"][e]), ""), args.title),
               font=F(22), fill=(255, 230, 80))
        wr.append_data(np.asarray(im))
        if i % 40 == 0:
            print("[render] %d / %d" % (i, NS), flush=True)
    wr.close()
    print("[render] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
