"""12-18: '미리 조이기' 지표 (연구 아이디어: 힘 줄 타이밍을 아는데 왜 늘 꽉?).

p4_traj_*.npz (eval_policy.py RECORD_POSE=1) 의 손가락 피펫 접촉력 ff (엄지·검지·중지·약지·소지) 로
4지 (검지~소지) 접촉력 합을 누르기 시작 (k = n_policy) 기준 구간별로 평균낸다.
  - 대기 초반 F0  = k in [k0-40, k0-20)   (누르기 2~1 s 전)
  - 직전   F1  = k in [k0-4,  k0)        (누르기 0.2 s 전)
  - 미리 조이기 = F1 - F0 (버튼이 아직 안 움직였으니 엄지 반력이 아닌 정책이 일부러 올린 힘)
  - 누르는 중 F2 = k in [k0+36, k0+80)  (수동 반력 포함)
누름/나머지 토크 비율은 수동 반력이 섞여 이 구분을 못 한다 (12-18 22:58).

사용: python scripts/pregrip_1218.py 이름=경로.npz ...
"""
import sys

import numpy as np


def pregrip(path):
    d = np.load(path)
    k = d["k"].astype(int)
    k0 = int(d["n_policy"])
    f4 = d["ff"][..., 1:].sum(-1)
    btn = d["btn"]

    def avg(a, b, x=f4):
        m = (k >= k0 + a) & (k < k0 + b)
        return float(x[m].mean())

    return {"F0": avg(-40, -20), "F1": avg(-4, 0), "F2": avg(36, 80), "btn_pre_mm": 1e3 * avg(-4, 0, btn)}


if __name__ == "__main__":
    print("%-24s %7s %7s %9s %7s %10s" % ("정책", "F0 N", "F1 N", "미리조임", "F2 N", "직전버튼mm"))
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        r = pregrip(path)
        print("%-24s %7.2f %7.2f %+9.2f %7.2f %10.2f" % (name, r["F0"], r["F1"], r["F1"] - r["F0"], r["F2"], r["btn_pre_mm"]))
