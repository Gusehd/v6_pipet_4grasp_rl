"""피펫 변형 (이젝터 패들 길이·폭·방향) - configs/sim_lab.yaml pipette_model / pipette_variants (2026-11-21).

upstream = 팀원 pipette.urdf 그대로 (패들 14 x 20 x 6 mm, -x 방향). 그 밖의 이름은 pipette_variants 의 치수로
scripts/build_pipette_urdf.py 가 URDF 를 다시 만든다 (-> assets/usd/pipette_<이름>). 치수는 모두 assumed.

패들 좌표: ejector_link 원점 = 패들 뿌리 (헤드 옆면), 패들은 link 의 -x 로 length, 아래로 20° 처짐 (upstream build_pipette.py).
yaw_deg = 패들 (ejector_joint 틀) 을 피펫 축 (+z) 둘레로 돌린 각. 0 = upstream (-x). 음수 = 엄지가 내려오는 쪽 (+y) 으로.
뿌리는 헤드 상자 (28 x 30 mm) 옆면에서 upstream 과 같은 틈 (1.8 mm) 만큼 밖에 둔다.

실험 때는 환경변수 PIPET_MODEL 이 sim_lab.yaml 값보다 먼저다 (yaml 을 안 고치고 변형을 바꿔 돌리려고).
무거운 모듈은 import 하지 않는다.
"""
from __future__ import annotations

import math
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DROOP_DEG = 20.0                    # upstream EJ_DROOP
ROOT_Z = 0.236                      # upstream ejector_joint 원점 높이
HEAD_HALF = (0.014, 0.015)          # upstream 헤드 충돌 상자 반폭 (x, y)
ROOT_GAP = 0.0018                   # upstream: 뿌리 15.8 mm - 헤드 14 mm
# xy_scale: 손잡이·헤드 (z 95 mm 위: 그립, 걸이, 헤드, 버튼·패들 뿌리 위치) 를 피펫 축 둘레로 키우는 배율. 높이는 그대로 (2026-11-23 사용자:
#           피펫이 작아 들어 올릴 때 손 안에서 흔들리고 틀어진다 -> 키운다). 노즐 축·플레어는 그대로
UPSTREAM = {"length_m": 0.014, "width_m": 0.020, "thickness_m": 0.006, "yaw_deg": 0.0, "press_from_tip_m": 0.007, "xy_scale": 1.0}


def load(name: str | None = None) -> dict:
    """변형 dict: name, usd_name, length_m, width_m, thickness_m, yaw_deg, press_from_tip_m."""
    with open(os.path.join(REPO, "configs", "sim_lab.yaml"), encoding="utf-8") as f:
        lab = yaml.safe_load(f)
    name = name or os.environ.get("PIPET_MODEL") or lab.get("pipette_model", "upstream")
    if name == "upstream":
        v = dict(UPSTREAM)
    elif name.startswith("real_s"):                                      # 형상 랜덤화용 변형 (scripts/build_pipette_real.py --shapes): real 값 + 캡 길이·폭
        v = dict(UPSTREAM, **{k: (float(x) if isinstance(x, (int, float)) else x) for k, x in lab["pipette_variants"]["real"].items()})
        row = shape_rows()[int(name[len("real_s"):])]
        v["length_m"], v["width_m"] = float(row["length_m"]), float(row["width_m"])
    else:
        v = dict(UPSTREAM, **{k: (float(x) if isinstance(x, (int, float)) else x) for k, x in lab["pipette_variants"][name].items()})
    v["name"] = name
    v["usd_name"] = "pipette" if name == "upstream" else "pipette_" + name
    return v


def shape_rows() -> list:
    """형상 랜덤화용 변형 목록 (assets/generated/pipette_real_shapes.json). 없으면 빈 목록."""
    import json
    path = os.path.join(REPO, "assets", "generated", "pipette_real_shapes.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def root_xy(yaw_deg: float, xy_scale: float = 1.0, v: dict | None = None):
    """패들 뿌리 (ejector_joint 원점) 의 피펫 좌표 (x, y). 변형에 root_x_m 이 있으면 그 값 (실물 사진 모델 real)."""
    if v is not None and "root_x_m" in v:
        return v["root_x_m"], 0.0
    a = math.radians(yaw_deg)
    dx, dy = -math.cos(a), -math.sin(a)                                  # 패들이 뻗는 방향
    r = min(HEAD_HALF[0] * xy_scale / max(abs(dx), 1e-9), HEAD_HALF[1] * xy_scale / max(abs(dy), 1e-9)) + ROOT_GAP
    return r * dx, r * dy


def paddle_center(length: float, thick: float):
    """패들 상자 중심 (ejector_link 좌표), pitch [rad]."""
    th = math.radians(-DROOP_DEG)
    c, s = math.cos(th), math.sin(th)
    x, z = -length / 2.0, thick / 2.0
    return (c * x + s * z, 0.0, -s * x + c * z), th


def press_face(v: dict | None = None):
    """엄지가 누르는 점 (피펫 base_link 좌표): 패들 윗면, 바깥 끝에서 press_from_tip_m 안쪽."""
    v = v or load()
    th = math.radians(-DROOP_DEG)
    c, s = math.cos(th), math.sin(th)
    x, z = -max(0.0, v["length_m"] - v["press_from_tip_m"]), v["thickness_m"]       # 패들 좌표 (윗면)
    lx, lz = c * x + s * z, -s * x + c * z                                # ejector_link 좌표
    a = math.radians(v["yaw_deg"])
    rx, ry = root_xy(v["yaw_deg"], v.get("xy_scale", 1.0), v)
    return (rx + math.cos(a) * lx, ry + math.sin(a) * lx, v.get("root_z_m", ROOT_Z) + lz)
