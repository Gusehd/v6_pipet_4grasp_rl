"""거치대·피펫·손 배치를 Isaac 없이 그림으로 확인 (2026-11-23 사용자: 모델링 확인은 Isaac 을 띄우지 않아도 된다).
URDF FK + mesh 를 CPU 에서 그린다 (삼각형을 먼 것부터 칠함). 물리는 없다 — 겹침·간격·기울기만 본다. 학습 중에도 돌려도 된다.

    source ~/env_isaaclab/bin/activate && HOLDER_MODEL=cup python scripts/render_holder.py out.png
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "pipet_regrasp"))
from pipet_regrasp.demo import ARM_DOFS, BASE_TO_WORLD, HAND_DOFS, Demo  # noqa: E402
from pipet_regrasp.kinematics import ROBOT_URDF, ik_world, urdf_link_poses  # noqa: E402
from pipet_regrasp.layout import holder_fixtures, holder_model, pipette_home, pipette_start  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PIP_URDF = os.path.join(REPO, "upstream", "pipet_rl", "pipet_rl", "assets", "generated", "pipette.urdf")
PIP_COL = {"dark": (70, 74, 84), "light": (235, 235, 238), "black": (25, 25, 28), "blue": (60, 150, 230), "cone": (225, 225, 228), "white": (250, 250, 250)}


def robot_tris(hand_pose):
    d = Demo()
    p, r = d.flange_world_rot("approach")
    q_arm, _, _ = ik_world(p, r, d.arm_joint_rad("home"))
    q = dict(zip(ARM_DOFS, q_arm))
    q.update(zip(HAND_DOFS, d.hand_rad(hand_pose)))
    poses = urdf_link_poses(q)
    out = []
    for link in ET.parse(ROBOT_URDF).getroot().iter("link"):
        name = link.get("name")
        if name not in poses or not (name.startswith("rh_") or name in ("j5_Link", "j6_Link")):
            continue
        for v in link.iter("visual"):
            m = v.find("geometry/mesh")
            if m is None:
                continue
            mesh = trimesh.load(os.path.join(os.path.dirname(ROBOT_URDF), m.get("filename")), force="mesh")
            if len(mesh.faces) > 4000:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=4000)
                except Exception:
                    pass
            o = v.find("origin")
            xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            sc = [float(x) for x in m.get("scale", "1 1 1").split()]
            vv = R.from_euler("xyz", rpy).apply(mesh.vertices * sc) + xyz
            pl, rl = poses[name]
            vw = BASE_TO_WORLD.apply(rl.apply(vv) + pl)
            out.append((vw[mesh.faces], (150, 152, 158)))
    return out


def pipette_tris():
    pos, q = pipette_start()
    r = R.from_quat(q)
    txt = open(PIP_URDF).read()
    base = txt[txt.index('<link name="base_link">'):txt.index("</link>")]
    out = []
    for f, mat in re.findall(r'<visual>\s*<geometry><mesh filename="([^"]+)" /></geometry>\s*<material name="(\w+)"', base):
        mesh = trimesh.load(os.path.join(os.path.dirname(PIP_URDF), f), force="mesh")
        out.append((r.apply(mesh.vertices)[mesh.faces] + pos, PIP_COL.get(mat, (200, 200, 200))))
    # 충돌 모양의 걸이 (빨강): 거치대가 받치는 곳
    mesh = trimesh.load(os.path.join(REPO, "upstream", "pipet_rl", "reference", "novus_pipette", "meshes", "collision_hook.stl"), force="mesh")
    out.append((r.apply(mesh.vertices)[mesh.faces] + pos, (220, 70, 60)))
    return out


def holder_tris():
    out = []
    for f in holder_fixtures():
        b = trimesh.creation.box(extents=f["size"])
        out.append((R.from_quat(f["rot"]).apply(b.vertices)[b.faces] + np.array(f["pos"]), (120, 170, 150)))
    return out


def render(groups, eye_dir, up=(0, 0, 1), center=None, half=0.17, size=640, title=""):
    """정사영. eye_dir = 물체에서 카메라 쪽 방향."""
    e = np.array(eye_dir, float) / np.linalg.norm(eye_dir)
    xa = np.cross(up, e); xa /= np.linalg.norm(xa)
    ya = np.cross(e, xa)
    img = Image.new("RGB", (size, size), (246, 246, 244))
    dr = ImageDraw.Draw(img)
    tris, cols = [], []
    light = np.array([0.3, -0.4, 0.85]); light /= np.linalg.norm(light)
    for t, c in groups:
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        sh = 0.45 + 0.55 * np.abs(n @ light)
        tris.append(t); cols.append(np.clip(np.array(c)[None] * sh[:, None], 0, 255))
    t, c = np.concatenate(tris), np.concatenate(cols).astype(int)
    rel = t - center
    u, v, dep = rel @ xa, rel @ ya, (rel @ e).mean(1)
    px = (u / half * 0.5 + 0.5) * size
    py = (0.5 - v / half * 0.5) * size
    for i in np.argsort(dep):
        dr.polygon([(px[i, k], py[i, k]) for k in range(3)], fill=tuple(c[i]))
    dr.text((8, 6), title, fill=(20, 20, 20))
    return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "holder.png"
    pos, _, yaw = pipette_home()
    rz = R.from_euler("z", yaw)
    center = pos + np.array([0.0, 0.0, 0.10])
    fixed = pipette_tris() + holder_tris()
    views = [("side (-y)", rz.apply([0, -1, 0.15])), ("hook side (+x)", rz.apply([1, -0.25, 0.2])), ("back (-x)", rz.apply([-1, -0.35, 0.25])), ("top", rz.apply([0.05, -0.2, 1]))]
    rows = []
    for label, tr in (("no hand", []), ("hand: ready", robot_tris("ready")), ("hand: direct_goal (closed)", robot_tris("direct_goal"))):
        rows.append(np.concatenate([np.asarray(render(fixed + tr, e, center=center, title="%s | %s | %s" % (holder_model(), label, n))) for n, e in views], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out)
    p1, q1 = pipette_start()
    print("그림:", out, "| 피펫 기울기 %.1f deg" % np.degrees(np.arccos(R.from_quat(q1).apply([0, 0, 1])[2])))
