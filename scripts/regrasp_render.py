"""regrasp_eval.py --traj 로 저장한 궤적 (traj_r5.npz) 하나를 다시 그려 영상으로.

insert_render.py (규칙 동작용) 를 복사해 재파지용으로 고쳤다 (2026-12-07).
패널: 전체 장면 | 노즐 가까이 + 위에서 본 (노즐 - 목표) xy | 촉각 0/1 (관측값) + 거리·기울기 그래프.
팁·랙은 그림일 뿐이다 (sim 팁은 충돌 없음). 목표 = 그 env 의 g_tgt (팔 끝 고정, 목표 원을 xy 로 옮김).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/regrasp_render.py --headless --npz <run>/traj_r5.npz --kind succ --out <run>/video/succ0.mp4
--kind: succ (성공, 시작 거리가 큰 쪽) / mid (성공, 시작 거리 중앙) / fail (실패) / any. --rank 로 같은 종류의 몇 번째를 고른다. --env 를 주면 그 env.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", required=True)
parser.add_argument("--env", type=int, default=None)
parser.add_argument("--kind", default="mid", choices=("succ", "mid", "fail", "any"))
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--tol_mm", type=float, default=2.0)
parser.add_argument("--tol_deg", type=float, default=5.0)
parser.add_argument("--hold_s", type=float, default=1.0)
parser.add_argument("--still", type=int, nargs="*", default=None, help="이 step 들만 png 로 (확인용)")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pipet_regrasp.rec_cam import RecCam  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

d = np.load(args.npz)
DT = float(d["dt"])
NS = len(d["q"])
NH = int(round(args.hold_s / DT))
F = lambda s: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", s)     # noqa: E731
# 촉각 18 = scene_cfg.TACTILE18 순서: 손가락 1..5 마다 (손끝 P1, 바깥 마디 P2, 안쪽 마디 P3) + 손바닥 P1..P3
TLAB = ["손가락%d %s" % (f, p) for f in range(1, 6) for p in ("P1 끝", "P2", "P3")] + ["손바닥 P1", "손바닥 P2", "손바닥 P3"]


def ok_mask():
    inr = (d["e"] < args.tol_mm) & (d["th"] < args.tol_deg)                  # (step, env)
    return inr[-NH:].all(0)


def pick():
    ok, e0 = ok_mask(), d["e"][0]
    print("[render] 궤적 %d env, 성공 (끝 %.1f s 동안 %g mm·%g deg 안) %.1f %%" % (len(ok), args.hold_s, args.tol_mm, args.tol_deg, 100 * ok.mean()))
    if args.env is not None:
        return args.env
    idx = np.arange(len(ok))
    if args.kind == "succ":
        c = idx[ok][np.argsort(np.abs(e0[ok] - np.percentile(e0[ok], 90)))]   # 시작 거리가 큰 쪽 (p90 근처, 끝값 이상치는 피함)
    elif args.kind == "mid":
        c = idx[ok][np.argsort(np.abs(e0[ok] - np.median(e0[ok])))]
    elif args.kind == "fail":
        f = idx[~ok] if (~ok).any() else idx
        c = f[np.argsort(-d["e"][-1][f])]                                     # 끝 거리가 큰 (크게 실패한) 쪽부터
    else:
        c = idx
    return int(c[min(args.rank, len(c) - 1)])


def add_rack(tgt):
    """팁 랙 그림 (충돌 없음). 목표 팁 = 초록, 나머지 = 회색 구멍."""
    import omni.usd
    from pxr import Gf, UsdGeom
    st = omni.usd.get_context().get_stage()

    def prim(cls, name, pos, color, rotz=None, **kw):
        p = cls.Define(st, "/World/Rack/" + name)
        for k, v in kw.items():
            getattr(p, "Create%sAttr" % k)(v)
        x = UsdGeom.XformCommonAPI(p)
        x.SetTranslate(Gf.Vec3d(*map(float, pos)))
        if rotz is not None:
            x.SetRotate(Gf.Vec3f(0, 0, rotz))
        p.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return p
    top = tgt[2]
    c, plate = np.array(tgt[:2]), top - 0.018
    b = prim(UsdGeom.Cube, "box", (c[0], c[1], plate / 2), (0.85, 0.85, 0.88), rotz=45.0, Size=1.0)
    UsdGeom.XformCommonAPI(b).SetScale(Gf.Vec3f(0.085, 0.120, float(plate)))
    u, v = np.array([1.0, -1.0]) / 2 ** 0.5 * 0.009, np.array([1.0, 1.0]) / 2 ** 0.5 * 0.009
    for i in range(-3, 4):
        for j in range(-5, 6):
            q = c - i * v + j * u
            if (i, j) == (0, 0):
                prim(UsdGeom.Cylinder, "tip", (q[0], q[1], plate + 0.009), (0.1, 0.8, 0.2), Radius=0.0042, Height=0.018)
                prim(UsdGeom.Sphere, "dot", (q[0], q[1], top), (1.0, 0.05, 0.05), Radius=0.0016)
            else:
                prim(UsdGeom.Cylinder, "h%d_%d" % (i + 3, j + 5), (q[0], q[1], plate + 0.0003), (0.15, 0.15, 0.2), Radius=0.003, Height=0.001)


def plot_xy(size, noz, tgt, hist, start):
    """위에서 본 xy. 가운데 = 목표 (팁 중심), 초록 = 성공 반경, 회색 = 팁 안쪽 4.2 mm, 점 = 노즐 끝. ± 12 mm."""
    S, sc, cy = size, size / 24.0, size * 0.5
    im = Image.new("RGB", (S, S), (20, 22, 28))
    dr = ImageDraw.Draw(im)
    for g in range(-12, 13, 2):
        col = (48, 52, 62)
        dr.line((S / 2 + g * sc, 0, S / 2 + g * sc, S), fill=col)
        dr.line((0, cy + g * sc, S, cy + g * sc), fill=col)
    dr.ellipse((S / 2 - 4.2 * sc, cy - 4.2 * sc, S / 2 + 4.2 * sc, cy + 4.2 * sc), outline=(110, 110, 120), width=2)
    r = args.tol_mm
    dr.ellipse((S / 2 - r * sc, cy - r * sc, S / 2 + r * sc, cy + r * sc), outline=(60, 220, 90), width=3)
    dr.ellipse((S / 2 - 3, cy - 3, S / 2 + 3, cy + 3), fill=(255, 60, 60))
    px = lambda p: (S / 2 + (p[0] - tgt[0]) * 1e3 * sc, cy - (p[1] - tgt[1]) * 1e3 * sc)    # noqa: E731
    x0, y0 = px(start)
    dr.ellipse((x0 - 5, y0 - 5, x0 + 5, y0 + 5), outline=(200, 200, 210), width=2)
    if len(hist) > 1:
        dr.line([px(h) for h in hist], fill=(120, 150, 220), width=2)
    x, y = px(noz)
    dr.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 200, 60))
    e = (np.array(noz[:2]) - tgt[:2]) * 1e3
    dr.text((10, 6), "위에서 본 노즐 (칸 2 mm)   거리 %.2f mm" % np.hypot(*e), font=F(18), fill=(255, 230, 120))
    dr.text((10, S - 26), "빈 원 = 시작, 초록 = 성공 %g mm, 회색 = 팁 안 4.2 mm" % r, font=F(14), fill=(170, 170, 180))
    return np.asarray(im)


def panel(W, H, i, e):
    """촉각 0/1 (정책이 보는 값) + 거리·기울기 시간 그래프."""
    im = Image.new("RGB", (W, H), (24, 26, 30))
    g = ImageDraw.Draw(im)
    g.text((14, 8), "촉각 (관측 0/1)", font=F(22), fill=(235, 235, 235))
    tact, row, y0 = d["tact"][i, e], 19, 44
    for k, lab in enumerate(TLAB):
        yy = y0 + k * row + (4 if k >= 15 else 0)
        on = tact[k] > 0.5
        g.ellipse([14, yy + 3, 26, yy + 15], fill=(90, 220, 120) if on else (60, 62, 70))
        g.text((34, yy - 1), lab, font=F(14), fill=(235, 235, 235) if on else (130, 130, 135))
        # 지금까지 켜진 이력 (가로 = 시간)
        hx0, hx1 = 150, W - 14
        g.rectangle([hx0, yy + 4, hx1, yy + 14], fill=(40, 42, 48))
        h = d["tact"][: i + 1, e, k]
        xs = hx0 + (hx1 - hx0) * np.nonzero(h > 0.5)[0] / NS
        for x in xs:
            g.line([x, yy + 4, x, yy + 14], fill=(70, 170, 100))
    # 그래프
    gy = y0 + 18 * row + 22
    g.text((14, gy), "거리 [mm] (노랑) · 기울기 [deg] (하늘)", font=F(17), fill=(235, 235, 235))
    px0, px1, py0, py1 = 40, W - 14, gy + 30, H - 40
    ymax = max(6.0, float(np.nanmax(d["e"][:, e].clip(max=20))) * 1.1)
    X = lambda k: px0 + (px1 - px0) * k / NS                              # noqa: E731
    Y = lambda v: py1 - (py1 - py0) * min(max(v, 0.0), ymax) / ymax      # noqa: E731
    g.rectangle([px0, py0, px1, py1], fill=(34, 36, 42), outline=(90, 90, 90))
    g.rectangle([X(NS - NH), py0 + 1, px1 - 1, py1 - 1], fill=(44, 44, 58))
    g.text((X(NS - NH) + 3, py0 + 2), "유지 구간", font=F(13), fill=(160, 160, 200))
    for v in range(0, int(ymax) + 1, 2):
        g.line([px0, Y(v), px1, Y(v)], fill=(60, 62, 70))
        g.text((px0 - 22, Y(v) - 8), "%d" % v, font=F(13), fill=(170, 170, 170))
    for xx in range(px0, px1, 10):
        g.line([xx, Y(args.tol_mm), xx + 5, Y(args.tol_mm)], fill=(90, 220, 120), width=2)
        g.line([xx, Y(args.tol_deg), xx + 3, Y(args.tol_deg)], fill=(80, 160, 200), width=1)
    if i > 0:
        g.line([(X(k), Y(float(d["e"][k, e]))) for k in range(i + 1)], fill=(255, 200, 60), width=3)
        g.line([(X(k), Y(float(d["th"][k, e]))) for k in range(i + 1)], fill=(120, 200, 255), width=2)
    g.text((px0, py1 + 4), "0 s", font=F(13), fill=(170, 170, 170))
    g.text((px1 - 40, py1 + 4), "%.1f s" % (NS * DT), font=F(13), fill=(170, 170, 170))
    g.text((14, H - 22), "거리 %.2f mm   기울기 %.2f deg" % (d["e"][i, e], d["th"][i, e]), font=F(15), fill=(255, 230, 120))
    return im


def main():
    e = pick()
    ok = ok_mask()[e]
    tgt2 = d["tgt"][0, e]
    z0 = float(d["noz"][0, e, 2])
    tgt = np.array([tgt2[0], tgt2[1], z0 - 0.004])                       # 팁 꼭대기를 노즐 끝 4 mm 아래에 그린다
    print("[render] env %d, %s, 시작 거리 %.2f mm, 끝 %.2f mm, 최소 %.2f mm, 끝 기울기 %.2f deg"
          % (e, "성공" if ok else "실패", d["e"][0, e], d["e"][-1, e], d["e"][:, e].min(), d["th"][-1, e]), flush=True)
    sc = PipetSim(num_envs=1, device=args.device, render=True)
    add_rack(tgt)
    W, H, PW = 960, 720, 400
    wide = RecCam("wide", (tgt[0] + 0.55, tgt[1] + 0.50, tgt[2] + 0.35), (tgt[0], tgt[1], tgt[2] + 0.08), W, H, focal=20.0)
    near = RecCam("near", (tgt[0] + 0.10, tgt[1] + 0.10, tgt[2] + 0.07), (tgt[0], tgt[1], tgt[2] + 0.012), 480, 360, focal=22.0)
    dev = sc.device
    T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=dev)[None]     # noqa: E731
    steps = args.still if args.still else range(NS)
    wr = None if args.still else imageio.get_writer(args.out, fps=int(round(1 / DT)), quality=8, macro_block_size=8)
    hist, org = [], sc.origins
    for n, i in enumerate(steps):
        q = T(d["q"][i, e])
        for _ in range(2 if (args.still or n == 0) else 1):
            rp = sc.robot.data.default_root_pose.torch.clone()
            rp[:, :3] += org
            sc.robot.write_root_pose_to_sim_index(root_pose=rp)
            sc.robot.write_joint_position_to_sim_index(position=q)
            sc.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            sc.robot.set_joint_position_target_index(target=q)
            pp = T(np.concatenate([d["noz"][i, e], d["nozq"][i, e]]))
            pp[:, :3] += org
            sc.pip.write_root_pose_to_sim_index(root_pose=pp)
            sc.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
            sc.pip.write_joint_position_to_sim_index(position=T(d["pipj"][i, e]))
            sc.scene.write_data_to_sim()
            sc.sim.step(render=True)
            sc.scene.update(sc.dt)
        a, b = wide.rgb(), near.rgb()
        noz = d["noz"][i, e]
        hist.append(noz.copy())
        im = Image.new("RGB", (W + 480 + PW, H))
        im.paste(Image.fromarray(a), (0, 0))
        im.paste(Image.fromarray(b), (W, 0))
        im.paste(Image.fromarray(plot_xy(480, noz, tgt, hist, d["noz"][0, e])).crop((0, 60, 480, 420)), (W, 360))
        im.paste(panel(PW, H, i, e), (W + 480, 0))
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, W, 46), fill=(0, 0, 0))
        inr = d["e"][i, e] < args.tol_mm and d["th"][i, e] < args.tol_deg
        dr.text((12, 6), "%4.1f s   손 안에서 고쳐 쥐어 노즐을 팁 중심으로   env %d (%s)" % ((i + 1) * DT, e, "성공" if ok else "실패"),
                font=F(24), fill=(255, 230, 80))
        if inr:
            dr.text((W - 150, 54), "범위 안", font=F(26), fill=(90, 220, 120))
        fr = np.asarray(im)
        if args.still:
            imageio.imwrite(args.out.replace(".mp4", "_%03d.png" % i), fr)
        else:
            wr.append_data(fr)
        if n % 60 == 0:
            print("[render] %d / %d" % (n, len(steps)), flush=True)
    if wr:
        wr.close()
    print("[render] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
