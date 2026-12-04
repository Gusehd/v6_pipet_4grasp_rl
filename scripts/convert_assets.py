"""팀원 URDF (upstream/pipet_rl) -> Isaac Lab USD 변환 + 결과 확인.

  로봇: upstream/pipet_rl/pipet_rl/assets/generated/fr5_v6_force_r.urdf -> assets/usd/robot/
        fix_base, merge_fixed_joints=False (힘 센서 link 13 개를 강체로 남긴다)
  피펫: upstream/pipet_rl/pipet_rl/assets/generated/pipette.urdf -> assets/usd/pipette/
        fix_base=False, 버튼 prismatic 2 개 유지

URDF 의 메시 경로가 상대 경로라 스냅샷 위치에서 그대로 읽는다 (복사하지 않는다).
관절 구동 값 (강성·감쇠) 은 여기서 정하지 않는다 - env 의 actuator 설정이 덮어쓴다.
USD 는 생성물이다. 손으로 고치지 말고 이 스크립트를 고쳐 다시 만든다.

실행: ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/convert_assets.py --headless
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="팀원 URDF -> USD")
parser.add_argument("--only", default=None, help="하나만 변환: robot, robot_v6fr, pipette, pipette_<변형> (sim_lab.yaml pipette_variants)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import glob  # noqa: E402
import os  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

from pxr import Usd, UsdPhysics  # noqa: E402

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "upstream", "pipet_rl", "pipet_rl", "assets", "generated")
OUT = os.path.join(ROOT, "assets", "usd")

# 힘 센서 link (upstream envs/scene.py 와 같다): 손가락당 2 개 + 손바닥 3 개
SENSOR_LINKS = ["rh_Finger01_S01", "rh_Finger01_S02", "rh_Finger02_S03", "rh_Finger02_S04",
                "rh_Finger03_S05", "rh_Finger03_S06", "rh_Finger04_S07", "rh_Finger04_S08",
                "rh_Finger05_S09", "rh_Finger05_S10", "rh_Palm_01", "rh_Palm_02", "rh_Palm_03"]

ASSETS = {
    "robot": dict(urdf="fr5_v6_force_r.urdf", fix_base=True),
    # 동료 최신 손 + FR5 (scripts/build_robot_urdf.py 가 먼저 만든다)
    # 충돌 형상 = Convex Decomposition: Convex Hull 은 손바닥 (오목) 을 덩어리로 덮어, 자기 충돌을 켜면 ready 자세에서
    # 엄지가 손바닥 껍데기에 밀려 32° 벗어났다 (2026-11-18, check_scene). 실물은 그 자세가 된다.
    "robot_v6fr": dict(urdf=os.path.join(ROOT, "assets", "generated", "fr5_v6_f_r.urdf"), fix_base=True,
                       collision_type="Convex Decomposition"),
    "pipette": dict(urdf="pipette.urdf", fix_base=False),
}
# 피펫 변형 (scripts/build_pipette_urdf.py 가 먼저 만든다, configs/sim_lab.yaml pipette_variants): --only pipette_<이름>
if args.only and args.only.startswith("pipette_"):
    ASSETS[args.only] = dict(urdf=os.path.join(ROOT, "assets", "generated", args.only + ".urdf"), fix_base=False)


def urdf_joints(path):
    """URDF 의 움직이는 관절 {이름: (종류, lower, upper)}."""
    out = {}
    for j in ET.parse(path).getroot().iter("joint"):
        if j.get("type") in ("revolute", "prismatic", "continuous"):
            lim = j.find("limit")
            lo = float(lim.get("lower", "nan")) if lim is not None else float("nan")
            hi = float(lim.get("upper", "nan")) if lim is not None else float("nan")
            out[j.get("name")] = (j.get("type"), lo, hi)
    return out


def usd_summary(usd_path):
    """USD 의 관절 {이름: (종류, lower, upper)} (revolute 는 deg -> rad), 강체 이름 목록."""
    import math

    stage = Usd.Stage.Open(usd_path)
    joints, bodies = {}, []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(prim.GetName())
        if prim.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(prim)
            joints[prim.GetName()] = ("revolute", math.radians(j.GetLowerLimitAttr().Get()),
                                      math.radians(j.GetUpperLimitAttr().Get()))
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            j = UsdPhysics.PrismaticJoint(prim)
            joints[prim.GetName()] = ("prismatic", j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get())
    return joints, bodies


PENDING_DECOMP = []


def set_hand_decomposition(usd_path):
    """URDF importer 3.0 이 collision_type 을 무시해 (모두 convexHull) 손 충돌 메시만 convexDecomposition 으로 바꾼다.
    충돌 approximation 은 payloads/instances.usda (instance prototype) 에 있다. 팔 link 는 그대로 둔다."""
    from pxr import Sdf
    layer_path = os.path.join(os.path.dirname(usd_path), "payloads", "instances.usda")
    layer = Sdf.Layer.FindOrOpen(layer_path)
    n = 0

    def visit(path):                                                     # instanceable 아래라 Usd 로는 못 고친다 -> Sdf 로 직접
        nonlocal n
        if path.IsPropertyPath() and path.name == "physics:approximation":
            spec = layer.GetAttributeAtPath(path)
            if any(k in str(path) for k in ("Palm", "Finger")) and spec.default == "convexHull":
                spec.default = "convexDecomposition"
                n += 1
    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    layer.Save()
    print("    손 충돌 메시 %d 개 -> convexDecomposition" % n)


def convert(name, spec):
    urdf = os.path.join(GEN, spec["urdf"])
    out_dir = os.path.join(OUT, name)
    # importer 는 출력 폴더가 이미 있으면 <이름>_1, _2 ... 새 폴더에 쓴다 (2026-11-19 발견: 쓰는 쪽은 옛 폴더 그대로였다).
    # 옛 변환 결과를 logs/old_usd/ 로 옮겨 두고 (지우지 않음) 같은 이름에 새로 쓴다
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        import shutil
        import time
        bak = os.path.join(ROOT, "logs", "old_usd", "%s_%s" % (name, time.strftime("%Y%m%d_%H%M%S")))
        os.makedirs(os.path.dirname(bak), exist_ok=True)
        shutil.move(out_dir, bak)
        print("    옛 변환 결과 ->", os.path.relpath(bak, ROOT))
    cfg = UrdfConverterCfg(
        asset_path=urdf,
        usd_dir=out_dir,
        fix_base=spec["fix_base"],
        merge_fixed_joints=False,
        force_usd_conversion=True,
        collision_type=spec.get("collision_type", "Convex Hull"),
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None), target_type="position"),
    )
    conv = UrdfConverter(cfg)
    usd_path = conv.usd_path
    if spec.get("collision_type") == "Convex Decomposition":
        PENDING_DECOMP.append(usd_path)                                  # Kit 이 끝날 때 layer 를 다시 써서, 종료 뒤에 고친다
    print("\n=== %s: %s\n    -> %s" % (name, urdf, usd_path))

    # 확인: 관절 이름·한계가 URDF 와 같은지
    uj = urdf_joints(urdf)
    sj, bodies = usd_summary(usd_path)
    missing = sorted(set(uj) - set(sj))
    extra = sorted(set(sj) - set(uj))
    bad = []
    for n, (t, lo, hi) in uj.items():
        if n in sj:
            t2, lo2, hi2 = sj[n]
            if t != t2 or abs(lo - lo2) > 1e-4 or abs(hi - hi2) > 1e-4:
                bad.append((n, (t, lo, hi), sj[n]))
    print("    움직이는 관절: URDF %d, USD %d" % (len(uj), len(sj)))
    print("    USD 에 없는 관절: %s" % (missing or "없음"))
    print("    URDF 에 없는 관절: %s" % (extra or "없음"))
    print("    한계 다른 관절: %s" % (bad or "없음"))
    print("    강체 %d 개" % len(bodies))
    if name.startswith("robot"):
        lost = [s for s in SENSOR_LINKS if s not in bodies]
        print("    힘 센서 link: %d / %d 남음%s" % (len(SENSOR_LINKS) - len(lost), len(SENSOR_LINKS),
                                             (" - 없음: %s" % lost) if lost else ""))
    ok = not missing and not extra and not bad and (not name.startswith("robot") or not lost)
    print("    결과: %s" % ("OK" if ok else "확인 필요"))
    return ok


def main():
    res = {}
    assert args.only is None or args.only in ASSETS, "모르는 이름: %s" % args.only
    for name, spec in ASSETS.items():
        if args.only and args.only != name:
            continue
        res[name] = convert(name, spec)
    print("\n요약:", res)
    for f in sorted(glob.glob(os.path.join(OUT, "*", "*.usd*"))):
        print("  ", os.path.relpath(f, ROOT))


if __name__ == "__main__":
    main()
    app.close()
    for p in PENDING_DECOMP:
        set_hand_decomposition(p)
