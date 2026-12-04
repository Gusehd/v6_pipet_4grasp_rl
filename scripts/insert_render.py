"""insert_rollout.py 의 궤적 하나를 다시 그려 영상으로: 전체 장면 + 노즐 가까이 + 위에서 본 (노즐 끝 - 목표) xy.

팁·랙은 그림일 뿐이다 (충돌 없음). 목표 = 잘 쥔 env 들의 'down' 시각 노즐 xy 중앙 (명목 쥐기로 갔을 때 노즐이 오는 자리).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/insert_render.py --headless --enable_cameras --env 12 --out logs/insert/a.mp4
--env 를 안 주면 어긋남이 중앙값에 가까운 env 를 고른다.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", default="logs/insert/rollout.npz")
parser.add_argument("--env", type=int, default=None)
parser.add_argument("--off_mm", type=float, default=None, help="어긋남이 이 값에 가까운 env 를 고른다")
parser.add_argument("--t0", type=float, default=0.0, help="시작 시각 [s] (에피소드 시작부터)")
parser.add_argument("--every", type=int, default=1)
parser.add_argument("--still", type=float, nargs="*", default=None, help="이 시각들만 그려 png 로 (확인용)")
parser.add_argument("--out", default="logs/insert/insert.mp4")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from pipet_regrasp.rec_cam import RecCam  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402
from pipet_regrasp.tasks.grasp3_press.insert_path import phase_at, schedule  # noqa: E402

d = np.load(args.npz)
DT, TA = float(d["dt"]), float(d["t_app"])
M = {k[5:]: float(d[k]) for k in d.files if k.startswith("mark_")}
KI = lambda t: min(int(round((t + TA) / DT)) - 1, len(d["noz"]) - 1)    # noqa: E731


def pick():
    i0, i1 = KI(M["ready"]), KI(M["end"])
    tilt = np.degrees(np.arccos(np.clip(R.from_quat(d["nozq"][i0]).apply([0, 0, 1])[:, 2], -1, 1)))
    ok = (np.linalg.norm(d["palm_p"][i0:i1 + 1], axis=-1) < 0.30).all(0) & (tilt < 20)
    n = d["noz"][KI(M["down"])]
    tgt = np.median(n[ok], 0)
    off = np.linalg.norm(n[:, :2] - tgt[:2], axis=-1) * 1e3
    want = np.median(off[ok]) if args.off_mm is None else args.off_mm
    e = args.env if args.env is not None else int(np.argmin(np.where(ok, np.abs(off - want), 1e9)))
    print("[render] env %d, 어긋남 %.1f mm (잘 쥔 %d 개 중앙 %.1f), 기울기 %.1f deg, 목표 %s" % (e, off[e], ok.sum(), np.median(off[ok]), tilt[e], np.round(tgt * 1e3, 1)))
    return e, tgt


def add_rack(tgt):
    """팁 랙 그림 (충돌 없음). 목표 팁 = 초록, 나머지 = 파랑. 9 mm 간격 격자는 CES 줄·열 방향 (로봇 base 에서 대각선)."""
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
    top = tgt[2] - 0.001                                                 # 'down' 때 노즐 끝 바로 밑 = 팁 꼭대기
    c, plate = np.array(tgt[:2]), top - 0.018                            # 어깨 18 mm 가 판 위로
    b = prim(UsdGeom.Cube, "box", (c[0], c[1], plate / 2), (0.85, 0.85, 0.88), rotz=45.0, Size=1.0)
    UsdGeom.XformCommonAPI(b).SetScale(Gf.Vec3f(0.085, 0.120, float(plate)))
    u, v = np.array([1.0, -1.0]) / 2 ** 0.5 * 0.009, np.array([1.0, 1.0]) / 2 ** 0.5 * 0.009
    for i in range(-3, 4):
        for j in range(-5, 6):
            q = c + i * v + j * u if False else c + i * (-v) + j * u
            if (i, j) == (0, 0):
                prim(UsdGeom.Cylinder, "tip", (q[0], q[1], plate + 0.009), (0.1, 0.8, 0.2), Radius=0.0042, Height=0.018)
                prim(UsdGeom.Sphere, "dot", (q[0], q[1], top), (1.0, 0.05, 0.05), Radius=0.0016)
            else:
                prim(UsdGeom.Cylinder, "h%d_%d" % (i + 3, j + 5), (q[0], q[1], plate + 0.0003), (0.15, 0.15, 0.2), Radius=0.003, Height=0.001)


F = lambda s: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", s)     # noqa: E731


def plot(size, noz, tgt, hist, near):
    """위에서 본 xy (로봇 받침 기준 = 랙 기준). 가운데 = 팁 중심, 초록 원 = 팁 안쪽 (반지름 약 4 mm), 점 = 노즐 끝."""
    S, sc, cy = size, size / 60.0, size * 0.375                           # 가로 ± 30 mm, 세로는 위 360 px 만 쓴다 (가운데 cy)
    im = Image.new("RGB", (S, S), (20, 22, 28))
    dr = ImageDraw.Draw(im)
    for g in range(-25, 30, 5):
        col = (48, 52, 62)
        dr.line((S / 2 + g * sc, 0, S / 2 + g * sc, S), fill=col)
        dr.line((0, cy + g * sc, S, cy + g * sc), fill=col)
    dr.ellipse((S / 2 - 4.2 * sc, cy - 4.2 * sc, S / 2 + 4.2 * sc, cy + 4.2 * sc), outline=(60, 220, 90), width=3)
    dr.ellipse((S / 2 - 3, cy - 3, S / 2 + 3, cy + 3), fill=(255, 60, 60))
    px = lambda p: (S / 2 + (p[0] - tgt[0]) * 1e3 * sc, cy - (p[1] - tgt[1]) * 1e3 * sc)    # noqa: E731
    if near:
        if len(hist) > 1:
            dr.line([px(h) for h in hist], fill=(120, 150, 220), width=2)
        x, y = px(noz)
        dr.line((S / 2, cy, x, y), fill=(255, 200, 60), width=2)
        dr.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 200, 60))
        e = (np.array(noz[:2]) - tgt[:2]) * 1e3
        dr.text((10, 8), "노즐 - 팁 중심:  x %+.1f  y %+.1f mm   거리 %.1f mm" % (e[0], e[1], np.hypot(*e)), font=F(19), fill=(255, 230, 120))
        dr.text((10, 34), "높이 차 %+.0f mm" % ((noz[2] - tgt[2]) * 1e3), font=F(17), fill=(200, 200, 210))
    else:
        dr.text((10, 8), "위에서 본 노즐과 팁 중심 (칸 5 mm)", font=F(19), fill=(200, 200, 210))
    return np.asarray(im)


def main():
    e, tgt = pick()
    segs, hand, _ = schedule()
    sc = PipetSim(num_envs=1, device=args.device, render=True)
    # 궤적을 받침 기본 자리로 옮겨 그린다 (랜덤화로 옮긴 받침을 되돌림) -> 목표가 로봇에 고정
    add_rack(tgt)
    W, H = 960, 720
    wide = RecCam("wide", (tgt[0] + 0.80, tgt[1] + 0.72, 0.58), (0.50, 0.12, 0.24), W, H, focal=20.0)
    near = RecCam("near", (tgt[0] + 0.13, tgt[1] + 0.13, tgt[2] + 0.09), (tgt[0], tgt[1], tgt[2] + 0.01), 480, 360, focal=22.0)
    dev = sc.device
    T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32, device=dev)[None]     # noqa: E731
    steps = range(int(args.t0 / DT), len(d["q"]), args.every)
    if args.still:
        steps = [KI(t) for t in args.still]
    wr = None if args.still else imageio.get_writer(args.out, fps=int(round(1 / DT)), quality=8, macro_block_size=8)
    hist = []
    hand_t = [(0.0, "ready")] + [(1.5, "grasp0"), (4.9, "grasp1"), (5.6, "grasp2"), (7.3, "index_out"), (8.0, "index_out2"), (9.7, "pick"), (16.2, "up"), (17.9, "grasp3"), (19.6, "grasp4")]
    ko = {"movec": "원을 그리며 더듬음 (팔)", "rdy_tip_insert": "손목을 끼우기 방향으로 돌림", "tip_down": "내려감", "tip_deep": "눌러 끼움", "move_tip": "팁 위로 이동"}
    org = sc.origins
    for n, i in enumerate(steps):
        t = (i + 1) * DT - TA
        q = T(d["q"][i, e])
        for _ in range(2 if args.still else 1):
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
        is_near = t > M["ready"] - 0.5
        if is_near:
            hist.append(noz.copy())
        seg = phase_at(segs, M, t)
        if t < 0:
            txt = "피펫으로 내려감"
        elif t < 4.2:
            txt = "집어서 들어 올림"
        elif t < 19.6:
            txt = "손 안에서 고쳐 잡음 (%s)" % next((nm for tt, nm in hand_t if t <= tt), "grasp4")
        elif M["above"] <= t < M["ready"]:
            txt = "팁 위에서 살짝 풀었다 다시 쥠"
        elif t > M["deep"] - 0.1:
            txt = "다시 들어 올림"
        else:
            txt = next((v for k, v in ko.items() if k in seg), "잠깐 멈춤")
        im = Image.new("RGB", (W + 480, H))
        im.paste(Image.fromarray(a), (0, 0))
        im.paste(Image.fromarray(b), (W, 0))
        im.paste(Image.fromarray(plot(480, noz, tgt, hist, is_near)).crop((0, 0, 480, 360)), (W, 360))
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, W, 46), fill=(0, 0, 0))
        dr.text((12, 6), "%5.1f s   %s" % (t + TA, txt), font=F(26), fill=(255, 230, 80))
        fr = np.asarray(im)
        if args.still:
            imageio.imwrite(args.out.replace(".mp4", "_%05.1f.png" % t), fr)
        else:
            wr.append_data(fr)
        if n % 200 == 0:
            print("[render] %d / %d" % (n, len(steps)), flush=True)
    if wr:
        wr.close()
    print("[render] 저장", args.out)


if __name__ == "__main__":
    main()
    app.close()
