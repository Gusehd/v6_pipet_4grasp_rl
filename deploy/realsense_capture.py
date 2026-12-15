"""12-15 실기 자료 모으기: RealSense 로 rdy_push_tip 정지 장면 (색 + 깊이) 과 누르는 동안 녹화.

    python realsense_capture.py check                                   # 카메라·거리·깊이 채움 비율 확인
    python realsense_capture.py snap --out real_data/1215 --run 1 --view thumb   # 멈춘 채 한 장 (깊이는 15 장 중앙값)
    python realsense_capture.py rec  --out real_data/1215 --run 1 --sec 12       # 누르는 동안 녹화 (.bag)

snap 이 남기는 것 (real_data/1215/run1_thumb/):
    color.png, depth_mm.png (uint16, 색에 정렬, 0 = 없음), depth_mm.npy, cloud.ply (색 점 구름, 2 칸 간격),
    intr.json (fx fy ppx ppy, 왜곡, 깊이 배율, 기기 이름·번호, 저장 시각 time.time())
rec 은 run1_push.bag (848x480 30 fps 색+깊이) + run1_push.json (시작·끝 time.time(), loop csv 와 시각 맞춤용).

쓰는 곳: sim 손 메쉬 (그 순간 실기 관절각으로 자세) 와 피펫 메쉬를 점 구름에 맞춰 (ICP) 손바닥 좌표의 피펫 자세를 얻는다.
그래서 **손과 피펫이 둘 다 한 화면에** 들어와야 하고, 카메라 위치는 몰라도 된다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 가 없다: pip install pyrealsense2")

# 기종별 권장 거리 (cm): 이보다 가까우면 깊이가 비고, 멀면 mm 정밀도가 떨어진다
RANGE_CM = {"D405": (15, 30), "D415": (35, 50), "D435": (35, 50), "D455": (55, 70)}


SERIAL = None                                                           # --serial: 카메라가 여러 대일 때 고르기 (번호 끝자리만 줘도 됨)


def pick_serial(tail):
    found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    hit = [s for s in found if s.endswith(tail)]
    if len(hit) != 1:
        sys.exit(f"--serial {tail}: 맞는 카메라 {len(hit)} 대 (연결된 것 {found})")
    return hit[0]


def _start(w, h, fps, bag=None):
    pipe, cfg = rs.pipeline(), rs.config()
    if SERIAL:
        cfg.enable_device(SERIAL)
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    if bag:
        cfg.enable_record_to_file(bag)
    prof = pipe.start(cfg)
    dev = prof.get_device()
    ds = dev.first_depth_sensor()
    if ds.supports(rs.option.emitter_enabled):
        ds.set_option(rs.option.emitter_enabled, 1)
    return pipe, prof, dev, ds.get_depth_scale()


def start(bag=None, prefer=((1280, 720), (848, 480)), fps=30):
    last = None
    for w, h, f in [(w, h, fps) for w, h in prefer] + [(640, 480, 15), (640, 480, 6)]:   # 뒤 둘 = USB 2 로 꽂혔을 때
        try:
            return _start(w, h, f, bag) + ((w, h),)
        except RuntimeError as e:                                       # 기종이 그 해상도를 못 내면 다음 것
            last = e
    raise last


def info(dev):
    g = lambda k: dev.get_info(k) if dev.supports(k) else "?"
    return {"name": g(rs.camera_info.name), "serial": g(rs.camera_info.serial_number), "fw": g(rs.camera_info.firmware_version)}


def advice(name):
    for k, (lo, hi) in RANGE_CM.items():
        if k in name:
            return k, lo, hi
    return "?", 35, 50


def grab(pipe, n, warm=30):
    align = rs.align(rs.stream.color)
    for _ in range(warm):                                               # 자동 노출 안정
        pipe.wait_for_frames()
    ds, color, intr = [], None, None
    for _ in range(n):
        fr = align.process(pipe.wait_for_frames())
        d, c = fr.get_depth_frame(), fr.get_color_frame()
        if not d or not c:
            continue
        ds.append(np.asanyarray(d.get_data()).copy())
        color = np.asanyarray(c.get_data()).copy()
        intr = c.profile.as_video_stream_profile().get_intrinsics()
    return np.stack(ds), color, intr


def median_depth(stack):
    s = stack.astype(np.float32)
    s[s == 0] = np.nan                                                 # 0 = 깊이 없음, 중앙값에서 뺀다
    with np.errstate(all="ignore"):
        m = np.nanmedian(s, axis=0)
    return np.nan_to_num(m, nan=0.0)


def save_img(path, img):
    try:
        import cv2
        cv2.imwrite(path, img)
    except ImportError:
        np.save(path.rsplit(".", 1)[0] + ".npy", img)                  # cv2 가 없으면 배열로


def save_ply(path, depth_m, color_bgr, intr, stride=2):
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = depth_m[v, u]
    ok = z > 0
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - intr.ppx) / intr.fx * z
    y = (v - intr.ppy) / intr.fy * z
    c = color_bgr[v, u][:, ::-1]
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(z)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p in zip(x, y, z, c[:, 0], c[:, 1], c[:, 2]):
            f.write("%.5f %.5f %.5f %d %d %d\n" % p)


def cmd_check(a):
    pipe, prof, dev, scale, (w, h) = start()
    try:
        stack, color, intr = grab(pipe, 10)
    finally:
        pipe.stop()
    i = info(dev)
    k, lo, hi = advice(i["name"])
    d = median_depth(stack) * scale * 100                               # cm
    cy, cx, r = h // 2, w // 2, min(w, h) // 6
    roi = d[cy - r:cy + r, cx - r:cx + r]
    fill = float((roi > 0).mean() * 100)
    med = float(np.median(roi[roi > 0])) if (roi > 0).any() else float("nan")
    print(f"[check] {i['name']} ({i['serial']}, fw {i['fw']}) {w}x{h} | 깊이 배율 {scale}")
    print(f"[check] 가운데 영역: 거리 중앙 {med:.1f} cm, 깊이 채움 {fill:.0f} %  (권장 {k}: {lo}-{hi} cm, 채움 90 % 이상)")
    if not (lo <= med <= hi):
        print("[check] ! 거리가 권장 범위 밖. 카메라를 옮긴다")
    if fill < 90:
        print("[check] ! 깊이 빈 곳 많음: 반사·검은 면·너무 가까움. 각도를 조금 틀거나 조명을 바꾼다")
    save_img(f"check_color_{a.view}.png", color)
    print(f"[check] check_color_{a.view}.png 저장 (손·피펫이 다 들어왔는지 눈으로)")


def cmd_snap(a):
    d_out = os.path.join(a.out, f"run{a.run}_{a.view}")
    os.makedirs(d_out, exist_ok=True)
    pipe, prof, dev, scale, (w, h) = start()
    try:
        stack, color, intr = grab(pipe, a.frames)
    finally:
        pipe.stop()
    dm = median_depth(stack) * scale                                    # m
    mm = np.round(dm * 1000).astype(np.uint16)
    save_img(os.path.join(d_out, "color.png"), color)
    save_img(os.path.join(d_out, "depth_mm.png"), mm)
    np.save(os.path.join(d_out, "depth_mm.npy"), mm)
    save_ply(os.path.join(d_out, "cloud.ply"), dm, color, intr)
    meta = {**info(dev), "w": w, "h": h, "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
            "model": str(intr.model), "coeffs": list(intr.coeffs), "depth_scale": scale, "frames": int(len(stack)),
            "fill_pct": float((mm > 0).mean() * 100), "time": time.time(), "run": a.run, "view": a.view, "memo": a.memo}
    json.dump(meta, open(os.path.join(d_out, "intr.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[snap] {d_out}: 깊이 {len(stack)} 장 중앙값, 채움 {meta['fill_pct']:.0f} %")


def cmd_rec(a):
    os.makedirs(a.out, exist_ok=True)
    bag = os.path.join(a.out, f"run{a.run}_push_{a.view}.db3")
    pipe, prof, dev, scale, (w, h) = start(bag=bag, prefer=((848, 480),))  # 1280x720 은 12 초에 ~1.6 GB
    t0 = time.time()
    print(f"[rec] 녹화 시작 {bag} ({a.sec} s) — 이제 누르기 재개")
    try:
        while time.time() - t0 < a.sec:
            pipe.wait_for_frames()
    finally:
        pipe.stop()
    t1 = time.time()
    json.dump({**info(dev), "bag": os.path.basename(bag), "t_start": t0, "t_end": t1, "w": w, "h": h, "depth_scale": scale,
               "run": a.run, "memo": a.memo}, open(os.path.splitext(bag)[0] + ".json", "w"), ensure_ascii=False, indent=1)
    print(f"[rec] 끝 ({t1 - t0:.1f} s), {os.path.getsize(bag) / 1e6:.0f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "snap", "rec"])
    p.add_argument("--out", default="real_data/1215")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--view", default="thumb", help="thumb / palm / top")
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--sec", type=float, default=12.0)
    p.add_argument("--memo", default="")
    p.add_argument("--serial", default=None, help="카메라 번호 (끝자리만 줘도 됨). 여러 대 연결 시 필수")
    a = p.parse_args()
    if a.serial:
        SERIAL = pick_serial(a.serial)
    {"check": cmd_check, "snap": cmd_snap, "rec": cmd_rec}[a.cmd](a)
