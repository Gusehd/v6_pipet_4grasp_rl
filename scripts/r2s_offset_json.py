"""sim 평균 손 안 피펫 자세 + 오프셋 (손바닥 dx,dy,dz mm, 피펫 축 돌림 deg) -> p0d_make_snap.py --inhand_json 용 json (quat xyzw).
real2sim_probe.py --pip_grid 와 같은 정의: 위치는 손바닥 좌표로 더하고, 회전은 피펫 자기 z 둘레 (q_new = q_ref * Rz).
    python scripts/r2s_offset_json.py dx dy dz roll out.json"""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

dx, dy, dz, roll = (float(v) for v in sys.argv[1:5])
ref = json.load(open("logs/p4/sim_inhand_ref.json"))
q = (R.from_quat(ref["inhand_q_xyzw"]) * R.from_euler("z", roll, degrees=True)).as_quat()
p = np.array(ref["inhand_p_m"]) + np.array([dx, dy, dz]) * 1e-3
json.dump({"src": f"sim_inhand_ref + 손바닥 ({dx}, {dy}, {dz}) mm, 피펫 축 {roll}° (12-15 격자 판정)", "inhand_p_m": p.tolist(), "inhand_q_xyzw": q.tolist()},
          open(sys.argv[5], "w"), indent=1)
print(sys.argv[5], (p * 1e3).round(1), np.round(q, 4))
