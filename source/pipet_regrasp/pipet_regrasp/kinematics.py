"""FR5 팔 FK / IK (numpy, Isaac 무관). 관절 원점·축은 upstream 결합 URDF (j1-j6) 에서 읽는다.

팀원 코드는 sim 안에서 매 step DLS IK 로 팔을 움직였다. 이 레포는 팔 경로가 approach -> lifting 직선
하나라 (PLAN: 팔은 스크립트), 리셋 자세·경로 관절각을 여기서 미리 푼다.
좌표: 로봇 base frame. sim world 로 바꾸려면 demo.BASE_TO_WORLD 를 곱한다.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

from pipet_regrasp.demo import ARM_DOFS, BASE_TO_WORLD, robot_files

ROBOT_URDF = robot_files()[0]     # configs/sim_lab.yaml hand_model (팔 j1-j6 은 두 모델이 같다)


def _arm_chain(urdf=ROBOT_URDF):
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().iter("joint")}
    chain = []
    for n in ARM_DOFS:
        j = joints[n]
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        lim = j.find("limit")
        chain.append(dict(xyz=xyz, rot=R.from_euler("xyz", rpy), axis=axis,
                          lower=float(lim.get("lower")), upper=float(lim.get("upper"))))
    return chain


CHAIN = _arm_chain()
LOWER = np.array([c["lower"] for c in CHAIN])
UPPER = np.array([c["upper"] for c in CHAIN])


def fk_base(q):
    """관절각 6 개 -> (j6_Link 원점 위치, Rotation), base frame. 관절별 (원점, 축) 도 같이."""
    p, r = np.zeros(3), R.identity()
    frames = []
    for c, qi in zip(CHAIN, q):
        p = p + r.apply(c["xyz"])
        r = r * c["rot"]
        frames.append((p.copy(), r.apply(c["axis"])))
        r = r * R.from_rotvec(c["axis"] * qi)
    return p, r, frames


def fk_world(q):
    p, r, _ = fk_base(q)
    return BASE_TO_WORLD.apply(p), BASE_TO_WORLD * r


def ik_world(p_target, r_target, q0, iters=500, lam=0.01, tol=1e-6):
    """sim world 목표 (j6_Link 위치, Rotation) -> 관절각. DLS, 기하 Jacobian. (q, 위치 오차 m, 자세 오차 rad)."""
    pt = BASE_TO_WORLD.inv().apply(p_target)
    rt = BASE_TO_WORLD.inv() * r_target
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        p, r, frames = fk_base(q)
        e = np.concatenate([pt - p, (rt * r.inv()).as_rotvec()])
        if np.linalg.norm(e) < tol:
            break
        J = np.stack([np.concatenate([np.cross(a, p - o), a]) for o, a in frames], axis=1)
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        q = np.clip(q + dq, LOWER, UPPER)
    p, r, _ = fk_base(q)
    return q, float(np.linalg.norm(pt - p)), float(np.linalg.norm((rt * r.inv()).as_rotvec()))


def urdf_link_poses(q, urdf=ROBOT_URDF):
    """URDF 전체 트리 FK: {관절 이름: rad} -> {link 이름: (위치, Rotation)}, base frame.
    USD 변환이 축·부호를 바꾸지 않았는지 sim 결과와 대조하는 용도 (L1)."""
    root = ET.parse(urdf).getroot()
    kids = {}
    for j in root.iter("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    out = {"base_link": (np.zeros(3), R.identity())}
    stack = ["base_link"]
    while stack:
        parent = stack.pop()
        p0, r0 = out[parent]
        for j in kids.get(parent, []):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            p, r = p0 + r0.apply(xyz), r0 * R.from_euler("xyz", rpy)
            if j.get("type") in ("revolute", "continuous"):
                axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
                r = r * R.from_rotvec(axis * q.get(j.get("name"), 0.0))
            child = j.find("child").get("link")
            out[child] = (p, r)
            stack.append(child)
    return out


if __name__ == "__main__":
    from pipet_regrasp.demo import Demo

    np.set_printoptions(precision=4, suppress=True)
    d = Demo()
    q = d.arm_joint_rad("home")
    for name in ("approach", "lifting"):
        p, r = d.flange_world_rot(name)
        q, ep, er = ik_world(p, r, q)
        print(name, "q deg", np.degrees(q), "오차 %.2e m, %.2e rad" % (ep, er))
