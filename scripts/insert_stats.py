"""insert_rollout.py 결과: 단계마다 들고 있는 비율, 노즐 (받침 기준) 퍼짐, 피펫 기울기."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

d = np.load(sys.argv[1] if len(sys.argv) > 1 else "logs/insert/rollout.npz")
dt, ta = float(d["dt"]), float(d["t_app"])
k = lambda t: min(int(round((t + ta) / dt)) - 1, len(d["noz"]) - 1)     # noqa: E731
tilt = np.degrees(np.arccos(np.clip(R.from_quat(d["nozq"].reshape(-1, 4)).apply([0, 0, 1])[:, 2], -1, 1))).reshape(d["nozq"].shape[:2])
z = d["pip"][..., 2]
# 들고 있음: 손바닥에서 피펫 root 까지 거리가 정상 범위이고 그 뒤로도 떨어지지 않음 (떨어지면 손바닥에서 멀어진다)
dist = np.linalg.norm(d["palm_p"], axis=-1)
marks = [("lift", 4.2), ("grasp2", 5.6), ("pick", 9.7), ("up", 16.2), ("grasp4", 19.6)] + [(m, float(d["mark_" + m])) for m in ("above", "ready", "down", "circle_end", "deep", "up", "end")]
print("단계  들고있음%  기울기p10/50/90  손바닥거리p50  노즐 x,y,z 중앙[mm]  xy 퍼짐 (중앙에서 p50/p90)  손가락 접촉력 중앙")
held_all = None
for n, t in marks:
    i = k(t)
    h = dist[i] < 0.30
    c = np.median(d["noz"][i][h], 0)
    r = np.linalg.norm(d["noz"][i][h][:, :2] - c[:2], axis=-1) * 1e3
    print("%-10s %5.1f  %4.0f/%4.0f/%4.0f  %.3f  %s  %.1f/%.1f  %s" % (n, 100 * h.mean(), *np.percentile(tilt[i][h], [10, 50, 90]), np.median(dist[i][h]),
          np.round(c * 1e3, 1), *np.percentile(r, [50, 90]), np.round(np.median(d["ff"][i][h], 0), 1)))
i0, i1 = k(float(d["mark_ready"])), k(float(d["mark_end"]))
h = (dist[i0:i1 + 1] < 0.30).all(0)
print("ready 부터 끝까지 들고 있음 %d / %d" % (h.sum(), len(h)))
for nm, m in (("기울기 < 10", tilt[i0] < 10), ("< 20", tilt[i0] < 20), ("< 30", tilt[i0] < 30), ("< 45", tilt[i0] < 45)):
    m = m & h
    if m.sum() > 3:
        x = d["noz"][i0][m] * 1e3
        c = np.median(x, 0)
        print("ready 에서 %s deg: %d 개, 노즐 중앙 %s, x/y/z 표준편차 %s, 중앙에서 거리 p50/p90 %s mm" % (nm, m.sum(), np.round(c, 1), np.round(x.std(0), 1),
              np.round(np.percentile(np.linalg.norm(x[:, :2] - c[:2], axis=-1), [50, 90]), 1)))
