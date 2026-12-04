"""엄지 기하 (URDF FK, numpy): 엄지 끝 위치·굽힘 방향, 누름 면에 맞는 엄지 4 관절 탐색. L3 검증·탐색용."""
import itertools
import math

import numpy as np
from scipy.optimize import minimize

from pipet_regrasp.demo import HAND_DOFS
from pipet_regrasp.kinematics import urdf_link_poses


def thumb_geom(qd, thumb, push_palm=None):
    """qd: {관절: rad} 전체, thumb: 엄지 4 관절 -> (끝 위치 palm, 굽힘 방향 palm, 누름 방향과 각도 rad 또는 None)."""
    d = dict(qd)
    d.update(zip(HAND_DOFS[:4], thumb))
    L = urdf_link_poses(d)
    p0, r0 = L["rh_Palm"]

    def loc(n):
        return r0.inv().apply(L[n][0] - p0)

    tip = loc("rh_Finger01_Link05")
    vel = np.zeros(3)
    for n in ("rh_Finger01_Link03", "rh_Finger01_Link04"):          # 결합 URDF 손 관절 축 = child link +z
        vel += np.cross((r0.inv() * L[n][1]).apply([0.0, 0.0, 1.0]), tip - loc(n))
    ang = None
    if push_palm is not None:
        ang = math.acos(np.clip(vel @ push_palm / (np.linalg.norm(vel) * np.linalg.norm(push_palm) + 1e-12), -1, 1))
    return tip, vel, ang


def search_thumb(qd, goal_palm, push_palm, lo, hi, n_starts=20, w_deg=0.3):
    """엄지 끝을 goal_palm 에, 굽힘 방향을 push_palm 에 맞추는 엄지 4 관절. (비용, 관절, 거리 mm, 각도 deg) 목록 (좋은 순)."""
    def cost(th):
        tip, _, ang = thumb_geom(qd, th, push_palm)
        return np.linalg.norm(tip - goal_palm) * 1e3 + w_deg * math.degrees(ang)

    grid = [np.linspace(a, b, 5) for a, b in zip(lo, hi)]
    starts = sorted(itertools.product(*grid), key=cost)[:n_starts]
    sols = []
    for s0 in starts:
        r = minimize(cost, np.array(s0), method="L-BFGS-B", bounds=list(zip(lo, hi)))
        tip, _, ang = thumb_geom(qd, r.x, push_palm)
        sols.append((float(r.fun), r.x, float(np.linalg.norm(tip - goal_palm) * 1e3), math.degrees(ang)))
    return sorted(sols, key=lambda x: x[0])
