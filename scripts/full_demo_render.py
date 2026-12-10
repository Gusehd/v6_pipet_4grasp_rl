"""실기 전체 순서 (upstream reference/demo_1.yaml = CES_2027 motion_sequence 순서) 를 물리 포함으로 재생하고 영상으로 (2026-12-09).

집기 -> 고쳐 잡기 -> 팁 꽂기 (빙글) -> 흡입 (검지) -> 분주 (검지) -> 팁 버리기 (엄지) -> 내려놓기.
소품 (팁 랙·튜브 A/B·쓰레기통) 은 보기용 (충돌 없음). 자리 = 1 차 재생 (--probe) 에서 각 '내려간' 자세에 도착했을 때 노즐 위치.
팁도 보기용: tip_deep 부터 push_tip 까지 노즐에 붙어 있고, 그 뒤 쓰레기통에 놓인다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/full_demo_render.py --headless --probe logs/p4/full_demo/probe.json
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/full_demo_render.py --headless --props logs/p4/full_demo/probe.json --out logs/p4/full_demo/full_demo.mp4
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--probe", default=None, help="1 차: 영상 없이 재생하고 노즐 위치를 json 으로")
parser.add_argument("--props", default=None, help="2 차: 소품 자리 json")
parser.add_argument("--out", default=None)
parser.add_argument("--fps", type=float, default=30.0)
parser.add_argument("--until", default=None)
parser.add_argument("--pin", type=int, default=1, help="1 = 팁 꽂기 준비 (팔 rdy_tip_insert) 부터 back 전까지 피펫을 손에 붙여 둠 (보기용: sim 재생은 흡입 누르기에서 피펫을 떨어뜨린다)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.probe:
    args.enable_cameras = True
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402

import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pipet_regrasp.demo import Demo  # noqa: E402
from pipet_regrasp.replay import DemoPlayer  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402

PROBE_AT = {"tip_deep": "tip", "suction_down": "tube_a", "ejection_down": "tube_b", "remove_tip_down": "trash"}
STAGE = [  # (첫 동작 이름, 단계 이름)
    ("approach", "1 집기"), ("index_out", "2 손 안 고쳐 잡기"), ("rdy_tip_insert", "3 팁 꽂기 준비 (손목 회전)"),
    ("tip_down", "4 팁 꽂기 (빙글)"), ("move_suction", "5 흡입 (검지 버튼)"), ("move_ejection", "6 분주 (검지 버튼)"),
    ("move_remove_tip", "7 팁 버리기 준비"), ("rdy_push_tip", "7 팁 버리기 준비 (rdy_push_tip)"),
    ("push_tip", "8 팁 버리기 (엄지 push_tip) = RL 로 바꿀 구간"), ("lifting", "9 내려놓기"),
]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def font(n):
    try:
        return ImageFont.truetype(FONT, n)
    except OSError:
        return ImageFont.load_default()


def nozzle(sc):
    p, q = sc.pipette_pose()
    return (p[0] + sc.origins[0]).cpu().numpy(), q[0].cpu().numpy()    # world, xyzw


def main():
    demo = Demo()
    sc = PipetSim(num_envs=1, device=args.device, render=not args.probe)
    if args.probe:
        got = {}

        def on_step(pl):
            for k, v in PROBE_AT.items():
                if k in pl.label and v not in got:
                    got.setdefault("_" + v, 0)
                    got["_" + v] += 1
            pl._last = pl.label

        pl = DemoPlayer(sc, demo, on_step)
        orig_movel = pl.movel

        org = sc.origins[0].cpu().numpy()

        def movel(name, vel):                                       # 그 자세에 도착한 순간의 노즐 (손에 있으면) / 손 기준 노즐 자리 (떨어졌으면)
            orig_movel(name, vel)
            p, q = nozzle(sc)
            pf, rf = sc.flange_world()
            rel = rf.inv().apply(p - org - pf)
            if "off" not in got and name == "tip_deep":
                got["off"] = [float(x) for x in rel]
            print("[probe] %-16s 노즐 %s  플랜지 기준 %s" % (name, p.round(3), rel.round(3)), flush=True)
            if name in PROBE_AT:
                if "off" in got:
                    pw, rw = demo.flange_world_rot(name)
                    p = pw + rw.apply(np.array(got["off"])) + org
                got[PROBE_AT[name]] = [float(x) for x in p]
        pl.movel = movel
        pl.run(until=args.until)
        got["pip0"] = [float(x) for x in nozzle(sc)[0]]
        got = {k: v for k, v in got.items() if not k.startswith("_")}
        os.makedirs(os.path.dirname(os.path.abspath(args.probe)), exist_ok=True)
        json.dump(got, open(args.probe, "w"), indent=1)
        print("[probe] 저장", args.probe, got, flush=True)
        return

    from pxr import Gf, UsdGeom
    import omni.usd
    from pipet_regrasp.rec_cam import RecCam
    stage = omni.usd.get_context().get_stage()
    props = json.load(open(args.props)) if args.props else {}

    def color(prim, rgb):
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*rgb)])

    def cyl(path, c, r, h, rgb):
        g = UsdGeom.Cylinder.Define(stage, path)
        g.CreateRadiusAttr(r), g.CreateHeightAttr(h), g.CreateAxisAttr("Z")
        UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
        color(g.GetPrim(), rgb)
        return g

    def box(path, c, s, rgb):
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(g)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, s)))
        color(g.GetPrim(), rgb)

    TIP_L = 0.055                                                       # 보기용 팁 길이 [m]
    if "tip" in props:                                                  # 팁 랙: 꽂을 팁 윗면 = 노즐 (tip_deep)
        x, y, z = props["tip"]
        box("/World/Props/rack", (x, y, z - TIP_L - 0.01), (0.09, 0.07, 0.02), (0.2, 0.45, 0.85))
        for i in range(-2, 3):
            for j in range(-1, 2):
                if i or j:
                    cyl("/World/Props/rtip_%d_%d" % (i + 2, j + 1), (x + 0.016 * i, y + 0.016 * j, z - TIP_L / 2), 0.0035, TIP_L, (0.95, 0.85, 0.3))
    for k, rgb in (("tube_a", (0.85, 0.3, 0.3)), ("tube_b", (0.3, 0.75, 0.4))):
        if k in props:                                                  # 튜브: 팁 끝이 튜브 안 2 cm
            x, y, z = props[k]
            zt = z - TIP_L
            cyl("/World/Props/" + k, (x, y, zt - 0.02 + 0.035 - 0.06), 0.014, 0.12, rgb)
            cyl("/World/Props/" + k + "_water", (x, y, zt - 0.06), 0.012, 0.06, (0.4, 0.6, 1.0))
    if "trash" in props:
        x, y, z = props["trash"]
        cyl("/World/Props/trash", (x, y, z - TIP_L - 0.10), 0.05, 0.12, (0.35, 0.35, 0.35))
    tip = UsdGeom.Cylinder.Define(stage, "/World/Props/tip")           # 노즐에 붙는 팁 (보기용)
    tip.CreateRadiusAttr(0.0035), tip.CreateHeightAttr(TIP_L), tip.CreateAxisAttr("Z")
    color(tip.GetPrim(), (0.95, 0.85, 0.3))
    txf = UsdGeom.Xformable(tip)
    t_op = txf.AddTransformOp()
    UsdGeom.Imageable(tip).MakeInvisible()

    W, H = 960, 720
    p0 = np.array(props.get("pip0", nozzle(sc)[0]))
    over = RecCam("over", (p0[0] + 0.15, p0[1] + 1.25, p0[2] + 0.75), (p0[0] + 0.25, p0[1] - 0.35, p0[2] + 0.05), W, H, focal=16.0)
    near = RecCam("near", (p0[0] + 0.3, p0[1] + 0.3, p0[2] + 0.2), tuple(p0), W, H, focal=24.0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wr = imageio.get_writer(args.out, fps=int(args.fps), quality=7, macro_block_size=8)
    every = max(1, int(round(1.0 / (args.fps * sc.dt))))
    st = {"k": 0, "stage": "0 시작", "tip": "none", "tip_trash": None, "cam": None}

    def on_step(pl):
        st["k"] += 1
        lab = pl.label
        act = lab.split(":")[-1].split("->")[0]                         # 지금 동작 이름 (hand:push_tip -> push_tip)
        for key, name in STAGE:
            if key == "lifting" and not st["stage"].startswith("8"):  # 처음 들기의 lifting 은 '내려놓기' 가 아님
                continue
            if act == key and st["stage"] != name:
                st["stage"] = name
                print("[stage] %6.1f s  %s  (%s)" % (pl.t, name, lab), flush=True)
        if "tip_deep" in lab:
            st["tip"] = "on"
        if "hand:push_tip" in lab and st["tip"] == "on":
            st["tip"] = "drop"
        if args.pin:                                                    # 손에 붙이기: 처음 붙인 순간의 플랜지 기준 피펫 자세를 유지
            from scipy.spatial.transform import Rotation as Rot
            pf, rf = sc.flange_world()
            if st.get("rel") is None and "arm:movel:rdy_tip_insert" in lab:
                pp, pq = sc.pipette_pose()
                st["rel"] = (rf.inv().apply(pp[0].cpu().numpy() - pf), rf.inv() * Rot.from_quat(pq[0].cpu().numpy()))
            if st.get("rel") is not None and "back" not in lab and lab != "끝":
                rp = pf + rf.apply(st["rel"][0]) + sc.origins[0].cpu().numpy()
                rq = (rf * st["rel"][1]).as_quat()
                sc.pin_pipette = torch.tensor([list(rp) + list(rq)], dtype=torch.float32, device=sc.device)
            else:
                sc.pin_pipette = None
        if st["k"] % every:
            return
        p, q = nozzle(sc)
        rot = Gf.Rotation(Gf.Quatd(float(q[3]), Gf.Vec3d(float(q[0]), float(q[1]), float(q[2]))))
        ax = np.array(rot.TransformDir(Gf.Vec3d(0, 0, 1)))
        if st["tip"] == "on":
            UsdGeom.Imageable(tip).MakeVisible()
            c = p - ax * TIP_L / 2
            m = Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, c)))
            t_op.Set(m)
        elif st["tip"] == "drop" and "trash" in props:
            x, y, z = props["trash"]
            t_op.Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 80)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z - TIP_L - 0.035)))
        c = p + ax * 0.12                                               # 손 근처
        tgt = c if st["cam"] is None else 0.85 * st["cam"] + 0.15 * c
        st["cam"] = tgt
        near.move((tgt[0] + 0.28, tgt[1] + 0.26, tgt[2] + 0.14), tuple(tgt))
        im = Image.new("RGB", (2 * W, H + 60), (20, 22, 26))
        im.paste(Image.fromarray(over.rgb()), (0, 60))
        im.paste(Image.fromarray(near.rgb()), (W, 60))
        g = ImageDraw.Draw(im)
        hot = "RL" in st["stage"]
        g.text((14, 12), "%5.1f s   %s" % (pl.t, st["stage"]), font=font(30), fill=(255, 120, 80) if hot else (255, 230, 80))
        g.text((1100, 18), lab, font=font(22), fill=(200, 200, 200))
        wr.append_data(np.asarray(im))

    pl = DemoPlayer(sc, demo, on_step)
    pl.run(until=args.until)
    pl.label = "끝"
    pl.wait(1.0)
    wr.close()
    print("[full] 저장", args.out, "%.1f s" % pl.t, flush=True)


if __name__ == "__main__":
    main()
    app.close()
