"""demo_1 참조 값 -> 시뮬레이션 단위. upstream/pipet_rl/pipet_rl/demo.py 이식 (Isaac 무관).

쿼터니언은 (x, y, z, w). Isaac Lab 3.0 은 WXYZ -> XYZW 로 바뀌었다 (Lab 2.x 는 wxyz) - upstream·scipy 와 같은 순서.
데이터 (reference/demo_1.yaml, configs/*.yaml) 는 upstream 스냅샷에서 그대로 읽는다.

좌표
  - demo_1 팔 TCP: 컨트롤러 base frame, mm / deg, 방향 rx ry rz = scipy 'xyz' (외재 회전).
    TCP (tool 0) = 플랜지 면 = j6_Link 원점 + R·(0, 0, FLANGE_Z).
  - sim world (= env 원점 기준): 로봇 base 를 yaw 180° 돌려 놓는다 -> world = Rz(180°)·base.
  - demo_1 손: deg 20 개 [엄지 J0-3, 검지, 중지, 약지, 소지] -> URDF rad = deg·4096/360 / scale.
"""
import math
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
UPSTREAM = os.path.join(REPO, "upstream", "pipet_rl")
FLANGE_Z = 0.101                       # [m] j6_Link 원점 -> 플랜지 면
BASE_TO_WORLD = R.from_euler("z", 180.0, degrees=True)
ROBOT_ROT_XYZW = (0.0, 0.0, 1.0, 0.0)  # 로봇 root 의 yaw 180° (x, y, z, w)
ARM_DOFS = ["j%d" % i for i in range(1, 7)]
HAND_JOINTS = ["F%02d_J%02d" % (f, k) for f in range(1, 6) for k in range(1, 5)]
HAND_DOFS = ["rh_" + n for n in HAND_JOINTS]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def load_yaml(*parts):
    """upstream 스냅샷 기준 경로의 yaml."""
    with open(os.path.join(UPSTREAM, *parts), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _own_poses():
    p = os.path.join(REPO, "configs", "hand_poses.yaml")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def lab_yaml():
    """이 레포에서 upstream 과 다르게 쓰는 값 (configs/sim_lab.yaml)."""
    with open(os.path.join(REPO, "configs", "sim_lab.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def robot_files(hand_model=None):
    """손 모델 -> (URDF, USD). v6_f_r = 동료 최신 손 (scripts/build_robot_urdf.py), v6_force_r = 팀원 URDF."""
    hm = hand_model or lab_yaml().get("hand_model", "v6_force_r")
    if hm == "v6_f_r":
        return (os.path.join(REPO, "assets", "generated", "fr5_v6_f_r.urdf"),
                os.path.join(REPO, "assets", "usd", "robot_v6fr", "fr5_v6_f_r", "fr5_v6_f_r.usda"))
    if hm == "v6_force_r":
        return (os.path.join(UPSTREAM, "pipet_rl", "assets", "generated", "fr5_v6_force_r.urdf"),
                os.path.join(REPO, "assets", "usd", "robot", "fr5_v6_force_r", "fr5_v6_force_r.usda"))
    raise ValueError(hm)


def xyzw(r):
    """scipy Rotation -> (x, y, z, w) (Isaac Lab 3.0 규약)."""
    return r.as_quat()


class Demo:
    def __init__(self):
        self.data = load_yaml("reference", "demo_1.yaml")
        self.hand_cfg = load_yaml("configs", "hand_v6_force.yaml")
        j = self.hand_cfg["joints"]
        self.scale = np.array([j[n]["scale"] for n in HAND_JOINTS])
        self.lower = np.array([j[n]["lower"] for n in HAND_JOINTS])
        self.upper = np.array([j[n]["upper"] for n in HAND_JOINTS])
        self.sequence = self.data["sequence"]

    def hand_rad(self, name, clip=True):
        """손 자세 이름 -> URDF rad 20 개 (HAND_DOFS 순서). clip=False 면 관절 한계를 넘는 값도 그대로.
        이 레포에서 정한 자세 (configs/hand_poses.yaml, URDF deg) 를 먼저 찾고, 없으면 demo_1 (서보 단위)."""
        own = _own_poses()
        if name in own:
            q = np.radians(np.array(own[name], dtype=float))
            return np.clip(q, self.lower, self.upper) if clip else q
        deg = np.array(self.data["hand_poses"][name], dtype=float)
        q = deg * (4096.0 / 360.0) / self.scale
        return np.clip(q, self.lower, self.upper) if clip else q

    def arm_joint_rad(self, name):
        return np.radians(self.data["arm_poses"][name])

    def tcp_base(self, name):
        """(위치 m, Rotation) - 컨트롤러 base frame 의 TCP."""
        p = self.data["arm_tcp_poses"][name]
        return np.array(p[:3]) / 1000.0, R.from_euler("xyz", p[3:], degrees=True)

    def flange_world_rot(self, name):
        """(j6_Link 원점 위치 m, Rotation) - sim world."""
        return tcp_to_flange_world(*self.tcp_base(name))

    def flange_world(self, name):
        """(j6_Link 원점 위치 m, quat xyzw) - sim world. IK 목표로 쓴다."""
        p, r = self.flange_world_rot(name)
        return p, xyzw(r)


def tcp_to_flange_world(p_base, r_base):
    """컨트롤러 base frame TCP (m, Rotation) -> sim world j6_Link (위치, Rotation)."""
    rw = BASE_TO_WORLD * r_base
    return BASE_TO_WORLD.apply(p_base) - rw.apply([0.0, 0.0, FLANGE_Z]), rw


def flange_world_to_tcp(p_world, r_world):
    """sim 의 j6_Link (위치, Rotation) -> 컨트롤러 base frame TCP [x y z (m), rx ry rz (deg)]."""
    p = BASE_TO_WORLD.inv().apply(np.asarray(p_world) + r_world.apply([0.0, 0.0, FLANGE_Z]))
    e = (BASE_TO_WORLD.inv() * r_world).as_euler("xyz", degrees=True)
    return np.concatenate([p, e])


def circle_through(p0, p1, p2):
    """세 점을 지나는 원호 위의 점을 주는 함수 f(t), t 0..1 (p0 -> p1 -> p2). 한 직선이면 직선."""
    ab, ac = p1 - p0, p2 - p0
    n = np.cross(ab, ac)
    nn = float(n @ n)
    if nn < 1e-14:
        return lambda t: p0 + (p2 - p0) * t
    c = p0 + (float(ac @ ac) * np.cross(n, ab) + float(ab @ ab) * np.cross(ac, n)) / (2.0 * nn)
    r = float(np.linalg.norm(p0 - c))
    u = (p0 - c) / r
    v = np.cross(n / math.sqrt(nn), u)

    def ang(p):
        return math.atan2(float((p - c) @ v), float((p - c) @ u)) % (2.0 * math.pi)

    a1, a2 = ang(p1), ang(p2)
    sweep = a2 if a1 < a2 else a2 - 2.0 * math.pi
    return lambda t: c + r * (math.cos(sweep * t) * u + math.sin(sweep * t) * v)


def smooth(t):
    """0..1 -> 0..1, 5 차 곡선 (demo_1 손 램프와 같은 모양)."""
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
