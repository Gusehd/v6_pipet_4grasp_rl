"""RealSense 실시간 화면: 카메라 자리·거리 맞추기용. 색 | 깊이 나란히, 가운데 사각형의 거리 (cm) 와 깊이 채움 % 표시. q / Esc 로 끝.

    python deploy/rs_view.py                # 카메라 하나
    python deploy/rs_view.py --serial 3034  # 여러 대일 때 (번호 끝자리)
"""
import argparse
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

p = argparse.ArgumentParser()
p.add_argument("--serial", default=None)
a = p.parse_args()

cfg, pipe = rs.config(), rs.pipeline()
if a.serial:
    found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    hit = [s for s in found if s.endswith(a.serial)]
    if len(hit) != 1:
        sys.exit(f"--serial {a.serial}: 맞는 카메라 {len(hit)} 대 (연결된 것 {found})")
    cfg.enable_device(hit[0])
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
prof = pipe.start(cfg)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
win = "RealSense (q 끝) - 권장 D455 55-70 cm"
try:
    while True:
        fs = align.process(pipe.wait_for_frames())
        color = np.asanyarray(fs.get_color_frame().get_data()).copy()
        mm = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale * 1000
        h, w = mm.shape
        roi = mm[h // 3:2 * h // 3, w // 3:2 * w // 3]
        ok = roi[roi > 0]
        dist = np.median(ok) / 10 if ok.size else float("nan")
        fill = 100.0 * ok.size / roi.size
        good = 55 <= dist <= 70 and fill >= 90
        col = (0, 200, 0) if good else (0, 0, 255)
        dvis = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(mm, 0, 1500), alpha=255 / 1500), cv2.COLORMAP_JET)
        dvis[mm == 0] = 0
        for img in (color, dvis):
            cv2.rectangle(img, (w // 3, h // 3), (2 * w // 3, 2 * h // 3), col, 2)
        cv2.putText(color, f"{dist:.0f} cm  fill {fill:.0f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        cv2.imshow(win, np.hstack([color, dvis]))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
finally:
    pipe.stop()
    cv2.destroyAllWindows()
