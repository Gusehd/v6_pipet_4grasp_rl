"""rg_eval.py --traj 로 저장한 재파지 (RG) 궤적을 다시 그려 영상으로 (2026-12-23, insert_render.py 를 고쳐 씀).

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rg_render.py --headless --npz logs/rg/rb_RGSa_base_traj.npz --kind mid --out logs/rg/video/RGSa_mid.mp4
패널: 전체 장면 | 손 가까이 | 손가락별 접촉력·손 전류 제곱합·노즐 거리. 팁은 그림일 뿐 (충돌 없음). 정책 입력에 촉각은 없다 -> 접촉력은 sim 값.
--kind: mid (성공, 끝 노즐 거리 중앙) / worst (성공 가운데 노즐 거리 가장 큰) / fail / --env N
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", required=True)
parser.add_argument("--env", type=int, default=None)
parser.add_argument("--kind", default="mid", choices=("mid", "worst", "fail"))
parser.add_argument("--still", type=float, nargs="*", default=None, help="이 시각 [s] 만 png")
parser.add_argument("--title", default="")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import os  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pipet_regrasp.rec_cam import RecCam  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

d = np.load(args.npz)
DT, K0, KP, KR, KE = float(d["dt"]), int(d["k_start"]), int(d["k_pol"]), int(d["k_ready"]), int(d["k_end"])
F = lambda s: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", s)     # noqa: E731
COL = [(255, 200, 60), (90, 220, 120), (100, 170, 255), (240, 120, 200), (170, 170, 180)]
FN = ["엄지", "검지", "중지", "약지", "새끼"]


def pick():
    ok, ids = d["success"] > 0.5, np.arange(len(d["success"]))
    if args.env is not None:
        return args.env
    if args.kind == "fail":
        assert (~ok).any(), "실패한 env 가 없다"
        return int(ids[~ok][0])
    o = np.argsort(d["noz_e"][ok])
    return int(ids[ok][o[len(o) // 2] if args.kind == "mid" else o[-1]])


def graph(g, box, ys, n, i, title, ymax, cols, line=None):
    x0, y0, x1, y1 = box
    g.text((x0, y0 - 24), title, font=F(16), fill=(235, 235, 235))
    g.rectangle(box, fill=(34, 36, 42), outline=(90, 90, 90))
    X, Y = (lambda k: x0 + (x1 - x0) * k / max(1, n - 1)), (lambda v: y1 - (y1 - y0) * min(max(float(v), 0.0), ymax) / ymax)
    g.line((X(KP - K0), y0, X(KP - K0), y1), fill=(200, 80, 80), width=1)
    if line is not None:
        g.line((x0, Y(line), x1, Y(line)), fill=(60, 220, 90), width=1)
    g.text((x0 + 3, y0 + 1), "%g" % ymax, font=F(12), fill=(150, 150, 155))
    for y, c in zip(ys, cols):
        if i > 0:
            g.line([(X(k), Y(y[k])) for k in range(i + 1)], fill=c, width=2)


def main():
    e = pick()
    n = min(len(d["q"]), KE - K0)
    if d["success"][e] < 0.5:                                            # 실패한 env 는 자동 리셋된 뒤를 자른다
        kk = d["k"][:, e]
        cut = np.nonzero(np.diff(kk) < 0)[0]
        n = min(n, int(cut[0]) + 1) if len(cut) else n
    print("[render] env %d, 성공 %d, 끝 노즐 거리 %.1f mm, step %d" % (e, d["success"][e], d["noz_e"][e], n))
    c = d["center"]
    dist = np.linalg.norm(d["noz"][:n, e, :2] - c, axis=-1) * 1e3
    i2 = ((d["tau"][:n, e] / 1.125) ** 2).sum(-1)
    ff = np.nan_to_num(d["ff"][:n, e])
    sc = PipetSim(num_envs=1, device=args.device, render=True)
    W, H = 960, 720
    p0 = d["noz"][0, e]
    wide = RecCam("wide", (0.41 + 0.80, 0.21 + 0.72, 0.62), (0.45, 0.10, 0.28), W, H, focal=20.0)
    near = RecCam("near", (p0[0] + 0.32, p0[1] + 0.30, p0[2] + 0.26), (p0[0], p0[1], p0[2] + 0.12), 480, 360, focal=20.0)
    dev, org = sc.device, sc.origins
    T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=dev)[None]     # noqa: E731
    steps = range(n) if not args.still else [min(n - 1, int(round(t / DT))) for t in args.still]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wr = None if args.still else imageio.get_writer(args.out, fps=int(round(1 / DT)), quality=8, macro_block_size=8)
    for i in steps:
        q, noz = T(d["q"][i, e]), d["noz"][i, e]
        eye = np.array([noz[0] + 0.32, noz[1] + 0.30, noz[2] + 0.26])
        near.move(eye, (noz[0], noz[1], noz[2] + 0.12))
        for _ in range(2 if args.still else 1):
            rp = sc.robot.data.default_root_pose.torch.clone()
            rp[:, :3] += org
            sc.robot.write_root_pose_to_sim_index(root_pose=rp)
            sc.robot.write_joint_position_to_sim_index(position=q)
            sc.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            sc.robot.set_joint_position_target_index(target=q)
            pp = T(np.concatenate([noz, d["nozq"][i, e]]))
            pp[:, :3] += org
            sc.pip.write_root_pose_to_sim_index(root_pose=pp)
            sc.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
            sc.pip.write_joint_position_to_sim_index(position=T(d["pipj"][i, e]))
            sc.scene.write_data_to_sim()
            sc.sim.step(render=True)
            sc.scene.update(sc.dt)
        im = Image.new("RGB", (W + 480, H), (24, 26, 30))
        im.paste(Image.fromarray(wide.rgb()), (0, 0))
        im.paste(Image.fromarray(near.rgb()), (W, 0))
        g = ImageDraw.Draw(im)
        t, tp = i * DT, (KP - K0) * DT
        k = K0 + i
        txt = "정책 재파지 %.1f / %.1f s" % (t, tp) if k <= KP else ("규칙: 팁 위로 이동 · 다시 쥐기" if k <= KR else "규칙: 팁 위에서 멈춤 (연결 판정)")
        g.rectangle((0, 0, W, 46), fill=(0, 0, 0))
        g.text((12, 6), "%4.1f s   %s   %s" % (t, txt, args.title), font=F(24), fill=(255, 230, 80) if k <= KP else (150, 210, 255))
        x0, x1 = W + 14, W + 466
        graph(g, (x0, 392, x1, 480), [ff[:, j] for j in range(5)], n, i, "손가락 접촉력 [N] (sim, 정책 입력 아님)", 15.0, COL)
        for j in range(5):
            g.text((x0 + 60 + 80 * j, 482), FN[j], font=F(14), fill=COL[j])
        graph(g, (x0, 530, x1, 600), [i2], n, i, "손 전류 제곱합 ΣI² [A²]  지금 %.2f" % i2[i], 0.6, [(255, 140, 80)])
        graph(g, (x0, 632, x1, 706), [dist], n, i, "노즐 - 팁 중심 xy [mm]  지금 %.1f (초록 = 5 mm)" % dist[i], 20.0, [(255, 230, 120)], line=5.0)
        fr = np.asarray(im)
        if args.still:
            imageio.imwrite(args.out.replace(".mp4", "_%05.2f.png" % t), fr)
        else:
            wr.append_data(fr)
    if wr:
        wr.close()
    print("[render] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
