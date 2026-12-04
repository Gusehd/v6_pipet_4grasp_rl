"""손이 거치대·피펫을 뚫는지 Isaac 없이 확인 (2026-11-23 사용자: 그림에서 손가락이 거치대·피펫을 투과해 보임, 충돌이 중요).
URDF FK 로 손 link 의 충돌 mesh 를 world 에 놓고, 그 꼭짓점이 거치대 상자·피펫 충돌 모양 (볼록 조각) 안에 얼마나 들어갔는지 잰다.
팔 경로: demo_1 home (movej 끝) -> approach (movel). 손 자세: ready (펴짐), 그리고 approach 에서 닫은 참조 자세.
물리가 아니다 — '이 자세가 기하적으로 가능한가' 만 본다 (실제로는 밀려나거나 걸린다).

    source ~/env_isaaclab/bin/activate && HOLDER_MODEL=cup python scripts/check_holder_collision.py
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "pipet_regrasp"))
from pipet_regrasp.demo import ARM_DOFS, BASE_TO_WORLD, HAND_DOFS, Demo  # noqa: E402
from pipet_regrasp.kinematics import ROBOT_URDF, fk_world, ik_world, urdf_link_poses  # noqa: E402
from pipet_regrasp.layout import holder_fixtures, holder_model, pipette_start  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PIP_URDF = os.path.join(REPO, "upstream", "pipet_rl", "pipet_rl", "assets", "generated", "pipette.urdf")


def hand_points():
    """{link: 충돌 mesh 꼭짓점 (link 좌표)}. 충돌 mesh 가 없으면 visual."""
    out = {}
    for link in ET.parse(ROBOT_URDF).getroot().iter("link"):
        name = link.get("name")
        if not name.startswith("rh_"):
            continue
        pts = []
        for tag in ("collision", "visual"):
            for v in link.iter(tag):
                g = v.find("geometry")
                m = g.find("mesh")
                if m is not None:
                    mesh = trimesh.load(os.path.join(os.path.dirname(ROBOT_URDF), m.get("filename")), force="mesh")
                    p = mesh.vertices * [float(x) for x in m.get("scale", "1 1 1").split()]
                    if len(p) > 3000:
                        p = p[np.random.default_rng(0).choice(len(p), 3000, replace=False)]
                elif g.find("box") is not None:
                    p = trimesh.creation.box(extents=[float(x) for x in g.find("box").get("size").split()]).subdivide().subdivide().vertices
                else:
                    continue
                o = v.find("origin")
                xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                pts.append(R.from_euler("xyz", rpy).apply(p) + xyz)
            if pts:
                break
        if pts:
            out[name] = np.concatenate(pts)
    return out


def obstacles():
    """[(이름, 볼록 mesh world)]: 거치대 상자 + 피펫 충돌 모양."""
    obs = []
    for f in holder_fixtures():
        b = trimesh.creation.box(extents=f["size"])
        b.apply_transform(trimesh.transformations.translation_matrix(f["pos"]) @ np.block([[R.from_quat(f["rot"]).as_matrix(), np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))
        obs.append(("거치대 " + f["name"], b))
    pos, q = pipette_start()
    T = np.eye(4); T[:3, :3] = R.from_quat(q).as_matrix(); T[:3, 3] = pos
    txt = open(PIP_URDF).read()
    base = txt[txt.index('<link name="base_link">'):txt.index("</link>")]
    for c in re.findall(r"<collision>.*?</collision>", base, flags=re.S):
        o = re.search(r'<origin xyz="([^"]+)" rpy="([^"]+)"', c)
        L = np.eye(4)
        if o:
            L[:3, :3] = R.from_euler("xyz", [float(x) for x in o.group(2).split()]).as_matrix(); L[:3, 3] = [float(x) for x in o.group(1).split()]
        m = re.search(r'mesh filename="([^"]+)"', c)
        if m:
            g, nm = trimesh.load(os.path.join(os.path.dirname(PIP_URDF), m.group(1)), force="mesh").convex_hull, os.path.basename(m.group(1))[10:-4]
        elif "box" in c:
            g, nm = trimesh.creation.box(extents=[float(x) for x in re.search(r'box size="([^"]+)"', c).group(1).split()]), "box"
        else:
            cy = re.search(r'cylinder radius="([^"]+)" length="([^"]+)"', c)
            g, nm = trimesh.creation.cylinder(radius=float(cy.group(1)), height=float(cy.group(2)), sections=24), "cyl r%.0fmm" % (1000 * float(cy.group(1)))
        g = g.copy(); g.apply_transform(T @ L)
        obs.append(("피펫 " + nm, g))
    return obs


def depth_inside(mesh, pts):
    """볼록 mesh 안으로 들어간 깊이 (밖이면 0) [m]: 모든 면 평면에서의 최소 거리."""
    n, o = mesh.face_normals, mesh.triangles[:, 0]
    d = (pts[:, None, :] - o[None]) @ n.T if False else np.einsum("pfk,fk->pf", pts[:, None, :] - o[None], n)
    return np.clip(-d.max(1), 0.0, None)


def check(q_arm, q_hand, hp, obs, thr=0.001):
    q = dict(zip(ARM_DOFS, q_arm)); q.update(zip(HAND_DOFS, q_hand))
    poses = urdf_link_poses(q)
    hits = {}
    for name, p in hp.items():
        pl, rl = poses[name]
        w = BASE_TO_WORLD.apply(rl.apply(p) + pl)
        for on, om in obs:
            lo, hi = om.bounds
            near = w[np.all((w > lo - 0.002) & (w < hi + 0.002), axis=1)]
            if len(near):
                d = depth_inside(om, near).max()
                if d > thr:
                    hits[(name[3:], on)] = d
    return hits


if __name__ == "__main__":
    d = Demo()
    hp, obs = hand_points(), obstacles()
    from pipet_regrasp.layout import approach_offset, grasp_tilt, tilt_pose
    rt, _ = grasp_tilt(d)
    axis = rt.apply([0.0, 0.0, 1.0])
    pa, ra = tilt_pose(*d.flange_world_rot("approach"), d)               # env._arm_path 와 같다: 기운 피펫에 맞춘 approach
    q_app, ep, _ = ik_world(pa, ra, d.arm_joint_rad("home"), iters=200)
    print("거치대:", holder_model(), "| 손 link", len(hp), "| 장애물", len(obs), "| 기운 approach IK 오차 %.1e m, 축 %s" % (ep, np.round(axis, 3)))
    print("\n[1] 내려오기 (env_cfg R8 기본: 옆으로 (-40, -15) mm 떨어져 28 cm 내려온 뒤 옆으로 붙음), 손 ready. 겹침:")
    q = q_app
    for u in np.linspace(0, 1, 21):
        off = approach_offset(u, 0.28, (-0.04, -0.015), 0.35, d)
        q, ep, er = ik_world(pa + off, ra, q)
        h = check(q, d.hand_rad("ready"), hp, obs)
        print("  진행 %3.0f %%  오프셋 %5.0f mm  %s" % (100 * u, 1000 * np.linalg.norm(off), ", ".join("%s<->%s %.1f mm" % (a, b, 1000 * v) for (a, b), v in sorted(h.items(), key=lambda kv: -kv[1])[:5]) or "겹침 없음"))
    for pose in ("ready", "direct_goal"):
        h = check(q_app, d.hand_rad(pose), hp, obs)
        print("\n[2] approach 에서 손 %s: %d 쌍" % (pose, len(h)))
        for (a, b), v in sorted(h.items(), key=lambda kv: -kv[1])[:12]:
            print("  %-22s <-> %-22s %.1f mm" % (a, b, 1000 * v))
