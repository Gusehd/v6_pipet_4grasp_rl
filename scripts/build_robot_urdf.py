"""FR5 + 새 손 (동료 V6_F_R, 2026-11-18) URDF 를 만든다.

왜: 팀원 URDF (upstream generated/fr5_v6_force_r.urdf) 의 엄지 관절 위치가 실물 손과 다르다
    (같은 관절각에서 엄지 끝이 10–27 mm 다른 곳, 엄지 메시가 관절과 어긋나 떠 보임. docs/hand_model.md).
    검지–소지·손바닥·센서는 두 모델이 같고 관절 축·범위 (각도 기준) 도 같다 -> 손만 바꾼다.

하는 일:
  1. 새 손 USD (assets/usd/V6_F_R/payloads/geometries.usd) 에서 link 메시를 OBJ 로 꺼낸다
     (URDF 가 가리키는 ../meshes_r/ 폴더가 없어서. 받으면 같은지 비교만 하면 된다).
  2. 팀원 URDF 에서 손 (rh_*) 을 지우고 새 손 link·joint 를 이름만 지금 규칙 (rh_F0x_J0y, rh_Finger0x_Link0y,
     rh_Finger0x_Sxx, rh_Palm_0x) 으로 바꿔 넣는다. 팔·손 장착 joint (j6_Link -> rh_Palm, z 126 mm) 는 그대로.
  -> assets/generated/fr5_v6_f_r.urdf, assets/generated/v6_f_r_meshes/*.obj  (생성물, git 제외)

    source ~/env_isaaclab/bin/activate && python scripts/build_robot_urdf.py
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_URDF = os.path.join(ROOT, "assets", "usd", "V6_F_R", "V6_F_R.urdf")
HAND_GEOM = os.path.join(ROOT, "assets", "usd", "V6_F_R", "payloads", "geometries.usd")
ROBOT_URDF = os.path.join(ROOT, "upstream", "pipet_rl", "pipet_rl", "assets", "generated", "fr5_v6_force_r.urdf")
UPSTREAM_MESH = os.path.join(ROOT, "upstream", "pipet_rl", "pipet_rl", "assets", "hands", "V6_Force_R", "meshes")
OUT_DIR = os.path.join(ROOT, "assets", "generated")
MESH_DIR = os.path.join(OUT_DIR, "v6_f_r_meshes")
OUT_URDF = os.path.join(OUT_DIR, "fr5_v6_f_r.urdf")
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def name_maps():
    """새 손 이름 -> 지금 규칙 이름."""
    links, joints = {"base_link": "rh_Palm"}, {}
    for f, fn in enumerate(FINGERS, start=1):
        for k in range(4):
            links[f"{fn}_{k}"] = f"rh_Finger0{f}_Link0{k + 1}"
            joints[f"joint{f - 1}{k}"] = f"rh_F0{f}_J0{k + 1}"
        links[f"{fn}_s3"] = f"rh_Finger0{f}_Link05"                       # 손끝 (fixed)
        joints[f"joint{f - 1}s3"] = f"rh_F0{f}_J05"
        links[f"{fn}_s1"] = "rh_Finger0%d_S%02d" % (f, 2 * f - 1)        # 센서: 팀원 URDF 와 같은 부모 link (확인함)
        links[f"{fn}_s2"] = "rh_Finger0%d_S%02d" % (f, 2 * f)
    for i in range(1, 4):
        links[f"palm_s{i}"] = f"rh_Palm_0{i}"
    return links, joints


def export_meshes():
    """geometries.usd 의 /Geometries/<이름>/<이름> 메시를 link 좌표 그대로 OBJ 로."""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(HAND_GEOM)
    os.makedirs(MESH_DIR, exist_ok=True)
    out = {}
    for p in st.Traverse(Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        name = p.GetName()
        if name.endswith("_1"):                                          # _1 = 같은 메시의 두 번째 사본 (visual/collision)
            name = name[:-2]
        if name in out:
            continue
        m = UsdGeom.Mesh(p)
        xf = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pts = np.array([list(xf.Transform(tuple(map(float, v)))) for v in m.GetPointsAttr().Get()])
        counts, idx = list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
        path = os.path.join(MESH_DIR, name + ".obj")
        with open(path, "w") as f:
            f.write(f"# {name} from {os.path.relpath(HAND_GEOM, ROOT)}\n")
            for v in pts:
                f.write("v %.7f %.7f %.7f\n" % tuple(v))
            i = 0
            for c in counts:                                             # 다각형 -> 삼각형 (fan)
                face = idx[i:i + c]
                for t in range(1, c - 1):
                    f.write("f %d %d %d\n" % (face[0] + 1, face[t] + 1, face[t + 1] + 1))
                i += c
        out[name] = path
    return out


def main():
    meshes = export_meshes()
    print("메시", len(meshes), "->", os.path.relpath(MESH_DIR, ROOT))
    lmap, jmap = name_maps()
    hand = ET.parse(HAND_URDF).getroot()
    robot_tree = ET.parse(ROBOT_URDF)
    robot = robot_tree.getroot()

    # 팀원 URDF: 손 link·joint 제거 (장착 joint 는 남김), 센서 joint 이름은 재사용
    old_sensor_joint = {}
    mount = None
    for el in list(robot):
        if el.tag == "link" and el.get("name", "").startswith("rh_"):
            robot.remove(el)
        elif el.tag == "joint":
            parent, child = el.find("parent").get("link"), el.find("child").get("link")
            if child == "rh_Palm" and not parent.startswith("rh_"):
                mount = el
            elif child.startswith("rh_"):
                if el.get("type") == "fixed":
                    old_sensor_joint[child] = el.get("name")
                robot.remove(el)
    assert mount is not None, "팔-손 장착 joint 를 못 찾음"

    # 남은 팔 link 메시 경로: 팀원 URDF 기준 상대 경로 -> 새 URDF (OUT_DIR) 기준. 2026-11-19 까지 이걸 안 해서 팔 메시가 없었다
    # (팔 모양·충돌 없음, 관절만 움직임)
    src_dir = os.path.dirname(ROBOT_URDF)
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        if not fn.startswith(("package://", "/")):
            path = os.path.normpath(os.path.join(src_dir, fn))
            assert os.path.exists(path), path
            mesh.set("filename", os.path.relpath(path, OUT_DIR))

    # 새 손 link·joint 추가 (이름 변경, 메시 경로 변경)
    n_l = n_j = 0
    for el in hand:
        if el.tag == "link":
            el.set("name", lmap[el.get("name")])
            for mesh in el.iter("mesh"):
                base = os.path.splitext(os.path.basename(mesh.get("filename")))[0]
                if base not in meshes:
                    # USD 가 같은 모양을 공유해 빠진 메시 (검지–소지 센서 S03/05/07/09, Finger03_Link05).
                    # 검지–소지·손끝·센서 메시는 팀원 STL 과 같음을 확인했다 -> 팀원 STL. 엄지 Link02–04 는 다르므로 금지
                    assert base not in ("Finger01_Link02", "Finger01_Link03", "Finger01_Link04"), base
                    meshes[base] = os.path.join(UPSTREAM_MESH, base + ".STL")
                    print("  팀원 STL 사용:", base)
                mesh.set("filename", os.path.relpath(meshes[base], OUT_DIR))
            robot.append(el)
            n_l += 1
        elif el.tag == "joint":
            child = lmap[el.find("child").get("link")]
            el.find("parent").set("link", lmap[el.find("parent").get("link")])
            el.find("child").set("link", child)
            el.set("name", jmap.get(el.get("name")) or old_sensor_joint.get(child) or ("rh_" + el.get("name")))
            robot.append(el)
            n_j += 1
    robot.set("name", "fr5_v6_f_r")
    os.makedirs(OUT_DIR, exist_ok=True)
    ET.indent(robot_tree, space="  ")
    robot_tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    print("손 link %d, joint %d -> %s" % (n_l, n_j, os.path.relpath(OUT_URDF, ROOT)))


if __name__ == "__main__":
    main()
