"""기운 컵 거치대 (configs/sim_lab.yaml holder_cup) 를 3D 프린터용 STL 로 내보낸다 (2026-11-23 사용자).
sim 의 상자들을 그대로 합친 것이라 sim 과 실물 배치가 같다. 단위 mm, 바닥판 밑면 = z 0, 원점 = 수직일 때 피펫 축의 바닥 위치,
+x = 걸이 쪽. 피펫 치수가 추정값이라 걸이 받침 (맨 윗부분) 이 실물 피펫에 맞는지는 뽑기 전에 재 봐야 한다 (assumed).

    (합집합에는 manifold3d 가 필요하다. venv 에 없으면: pip install --target <폴더> manifold3d 뒤 PYTHONPATH=<폴더>)
    source ~/env_isaaclab/bin/activate && python scripts/export_holder_stl.py assets/print/holder_cup.stl
"""
import os
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

os.environ.setdefault("HOLDER_MODEL", "back")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "pipet_regrasp"))
from pipet_regrasp.layout import holder_fixtures, pipette_home  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "holder_cup.stl"
pos, _, yaw = pipette_home()
rz = R.from_euler("z", yaw)
parts = []
for f in holder_fixtures():
    b = trimesh.creation.box(extents=f["size"])
    v = R.from_quat(f["rot"]).apply(b.vertices) + np.array(f["pos"])
    v = rz.inv().apply(v - np.array([pos[0], pos[1], 0.0])) * 1000.0     # 거치대 좌표 [mm]
    parts.append(trimesh.Trimesh(v, b.faces))
try:
    mesh = trimesh.boolean.union(parts, engine="manifold")
    how = "합집합"
except Exception as e:                                                   # 합집합 엔진이 없으면 겹친 상자 그대로 (슬라이서가 합쳐 준다)
    mesh = trimesh.util.concatenate(parts)
    how = "상자 겹침 그대로 (%s)" % type(e).__name__
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
mesh.export(out)
lo, hi = mesh.bounds
bodies = len(mesh.split(only_watertight=False))
print("STL:", out, "|", how, "| 덩어리 %d 개 (1 이어야 통째로 뽑힌다)" % bodies, "| watertight", mesh.is_watertight, "| 크기 [mm] %.0f x %.0f x %.0f" % tuple(hi - lo),
      "| 부피 %.0f cm3" % (abs(mesh.volume) / 1000.0), "| 삼각형", len(mesh.faces))
