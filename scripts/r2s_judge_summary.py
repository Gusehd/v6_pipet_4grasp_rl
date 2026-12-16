"""판정 npz 요약 (12-15): 마지막 step (에피소드 끝 리셋 뒤) 은 빼고 센다. 인자: npz 여러 개."""
import sys

import numpy as np

for p in sys.argv[1:]:
    d = np.load(p)
    T = d["q"].shape[0] - 5                                              # 마지막 5 줄 뺌: 에피소드 끝 리셋 (피펫 옮기기·돌리기는 정착 4 step 때문에 4 줄 일찍)
    q, b, s, g = np.degrees(d["q"][:T, :, 2]), d["btn_mm"][:T], d["slip_mm"][:T], d["slip_deg"][:T]
    i2 = 39
    drop = s[-1] > 30
    qf = np.degrees(d["q"][T - 1, :, :4]); print(f"   엄지 4 관절 끝 중앙 {np.median(qf, 0).round(1)}")
    print(f"{p.split('/')[-1]}: 엄지 J03 {np.median(q[i2]):.1f}° -> {np.median(q[-1]):.1f}° | 버튼 최대 중앙 {np.median(b.max(0)):.1f} mm, 10 mm 이상 {np.mean(b.max(0) >= 10) * 100:.1f} % | "
          f"시작 정착 밀림 {np.median(s[i2]):.1f} mm | 누르는 동안 더 밀림 중앙 {np.median(s[i2:].max(0) - s[i2]):.1f} mm / {np.median(g[i2:].max(0) - g[i2]):.1f}°, "
          f"5 mm·5° 안 {np.mean(((s[i2:].max(0) - s[i2]) < 5) & ((g[i2:].max(0) - g[i2]) < 5)) * 100:.1f} % | 놓침 (30 mm) {np.mean(drop) * 100:.1f} %")
