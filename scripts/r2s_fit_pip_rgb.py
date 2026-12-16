"""real2sim (12-15 밤): 카메라->손바닥 (r2s_fit_cam.py, 흰 팔 깊이) 을 안 뒤, 컬러 영상의 흰 피펫 머리 윤곽에 피펫 자세를 맞춘다.
보이는 머리 = 모델 머리 점 (피펫 z > head_z) 중 손 모델에 가리지 않는 점. 실기 = ROI 안 밝고 채도 낮은 화소.
비용 = 1 - IoU (두 마스크). 손 가려짐은 손 메쉬 깊이 지도로. 6 자유도 (피펫 좌표 회전·이동) 를 Nelder-Mead 여러 시작점.
    python scripts/r2s_fit_pip_rgb.py --snap real_data/1215/run1_front --q real_data/1215/run1_rdy.npz
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2s_fit_pipette as f  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--head_z", type=float, default=0.19)
    ap.add_argument("--eval", nargs="*", default=[], help="최적화 없이 이 자세들 (json: inhand_p_m, inhand_q_xyzw) 의 chamfer·IoU 만")
    ap.add_argument("--bound", type=float, default=0.0, help="> 0 이면 회전°·이동 mm 를 이 크기 안으로 (벗어나면 벌점)")
    ap.add_argument("--pad", type=int, default=70, help="sim 평균 머리 투영 상자에서 이만큼 넓힌 곳만 본다 [px]")
    a = ap.parse_args()
    S = a.snap
    meta = json.load(open(os.path.join(S, "intr.json")))
    Tpc = np.array(json.load(open(os.path.join(S, "cam.json")))["T_palm_from_cam"])
    Tc = np.linalg.inv(Tpc)                                             # 손바닥 -> 카메라
    W, H = meta["w"], meta["h"]
    img = cv2.imread(os.path.join(S, "color.png"))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    def proj(X):
        Q = X @ Tc[:3, :3].T + Tc[:3, 3]
        return Q[:, 0] / Q[:, 2] * meta["fx"] + meta["ppx"], Q[:, 1] / Q[:, 2] * meta["fy"] + meta["ppy"], Q[:, 2]

    links, joints = f.parse_urdf(f.HAND_URDF)
    T = f.fk(links, joints, "rh_Palm", dict(zip(f.JOINTS, f.load_q(a.q))))
    hand_P, _ = f.sample_link_points(links, T, f.subtree(joints, "rh_Palm"), spacing=0.0012)
    hu, hv, hz = proj(hand_P)
    hdep = np.full((H, W), np.inf)
    ok = (hu >= 0) & (hu < W) & (hv >= 0) & (hv < H)
    np.minimum.at(hdep, (hv[ok].astype(int), hu[ok].astype(int)), hz[ok])
    hdep = -cv2.dilate(-np.where(np.isinf(hdep), -1e9, hdep).astype(np.float32), np.ones((3, 3)))  # 손 깊이 구멍 메움 (최솟값 유지 근사)
    hdep = cv2.erode(np.where(hdep < -1e8, 1e9, hdep).astype(np.float32), np.ones((3, 3)))

    pip_P, _ = f.pipette_model()
    head = pip_P[pip_P[:, 2] > a.head_z]
    ref = json.load(open(f.SIM_REF))
    T_ref = f.pose_T(ref["inhand_p_m"], ref["inhand_q_xyzw"])

    def head_mask(Tp):
        X = head @ Tp[:3, :3].T + Tp[:3, 3]
        u, v, z = proj(X)
        m = np.zeros((H, W), np.uint8)
        ui, vi = u.astype(int), v.astype(int)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi, z = ui[ok], vi[ok], z[ok]
        vis = z < hdep[vi, ui] - 0.002
        m[vi[vis], ui[vis]] = 1
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    m0 = head_mask(T_ref)
    ys, xs = np.nonzero(m0)
    x0, x1, y0, y1 = max(0, xs.min() - a.pad), min(W, xs.max() + a.pad), max(0, ys.min() - a.pad), min(H, ys.max() + a.pad)
    roi = np.zeros((H, W), bool)
    roi[y0:y1, x0:x1] = True
    hand_vis = np.isfinite(hdep) & (hdep < 1e8)
    real = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60) & roi).astype(np.uint8)
    real = cv2.morphologyEx(real, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    near = cv2.dilate(m0, np.ones((51, 51), np.uint8)) > 0              # sim 머리 근처 덩어리만 (뒤 흰 의자·벽 빼기)
    n_lab, lab, st, _ = cv2.connectedComponentsWithStats(real)
    keep = np.zeros_like(real)
    for i in range(1, n_lab):
        if st[i, cv2.CC_STAT_AREA] >= 80 and (near[lab == i]).mean() > 0.8:
            keep[lab == i] = 1
    white = keep
    hull = cv2.convexHull(np.stack(np.nonzero(keep)[::-1], 1).astype(np.int32))
    real = np.zeros_like(keep)
    cv2.fillConvexPoly(real, hull, 1)                                  # 흰 테두리 사이 검은 표시창까지 머리로
    print(f"[rgb] 실기 흰 머리 화소 {int(real.sum())}, sim 평균 머리 (보이는) {int(m0.sum())}, 상자 x {x0}-{x1} y {y0}-{y1}")

    def Tof(x):
        D = np.eye(4)
        D[:3, :3] = f.Rot.from_rotvec(np.radians(x[:3])).as_matrix()
        D[:3, 3] = x[3:] * 1e-3
        return T_ref @ D

    dt_real = cv2.distanceTransform((1 - real).astype(np.uint8), cv2.DIST_L2, 3)
    ry, rx = np.nonzero(real)

    def iou(x):
        m = head_mask(Tof(x)) > 0
        r = real > 0
        return (m & r).sum() / max(1, (m | r).sum())

    def cost(x):                                                        # 대칭 chamfer [px]: 매끄러워 Nelder-Mead 가 움직인다
        m = head_mask(Tof(x))
        if m.sum() < 50:
            return 1e3
        dt_m = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3)
        return float(dt_real[m > 0].mean() + dt_m[ry, rx].mean())

    c0 = cost(np.zeros(6))
    i0 = iou(np.zeros(6))
    if a.eval:
        def score_T(Tp):
            m = head_mask(Tp)
            dt_m = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3)
            mb, r = m > 0, real > 0
            return float(dt_real[mb].mean() + dt_m[ry, rx].mean()), (mb & r).sum() / max(1, (mb | r).sum())
        print(f"[rgb] sim 평균: chamfer {c0:.1f} px, IoU {i0:.3f}")
        for e in a.eval:
            J = json.load(open(e))
            ch, io = score_T(f.pose_T(J["inhand_p_m"], J["inhand_q_xyzw"]))
            print(f"[rgb] {e}: chamfer {ch:.1f} px, IoU {io:.3f}")
        return
    if a.bound > 0:
        _c = cost
        cost = lambda x: _c(x) + 2.0 * float(np.clip(np.abs(x) - a.bound, 0, None).sum())
    best = None
    rng = np.random.default_rng(0)
    starts = [np.zeros(6)] + [np.concatenate([rng.normal(0, 6, 3), rng.normal(0, 6, 3)]) for _ in range(11)]
    for s in starts:
        simplex = np.vstack([s] + [s + 5.0 * np.eye(6)[k] for k in range(6)])   # ±5° / ±5 mm
        r = minimize(cost, s, method="Nelder-Mead", options={"xatol": 0.1, "fatol": 1e-3, "maxiter": 1500, "initial_simplex": simplex})
        if best is None or r.fun < best.fun:
            best = r
    Tf = Tof(best.x)
    c = f.compare(Tf, T_ref)
    p, q = f.T_pose(Tf)
    i1 = iou(best.x)
    print(f"[rgb] chamfer {c0:.1f} -> {best.fun:.1f} px, IoU sim 평균 {i0:.3f} -> 맞춤 {i1:.3f} | 피펫 좌표 회전 {best.x[:3].round(1)}° 이동 {best.x[3:].round(1)} mm")
    print(f"[rgb] sim 평균 대비: 이동 {c['d_pos_mm_palm']} mm (|{c['d_pos_norm_mm']:.1f}|), 축 기울기 {c['tilt_deg']:.1f}°, 축 돌림 {c['roll_deg']:.1f}°")
    out = img.copy()
    out[white > 0] = (0.5 * out[white > 0] + [0, 120, 0]).astype(np.uint8)
    cnt, _ = cv2.findContours(real, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnt, -1, (0, 255, 0), 1)
    for Tp, col in ((T_ref, (255, 0, 0)), (Tf, (0, 0, 255))):
        cnt, _ = cv2.findContours(head_mask(Tp), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, col, 1)
    crop = cv2.resize(out[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(S, "rgb_fit.png"), crop)
    json.dump({"chamfer_ref_px": c0, "chamfer_fit_px": best.fun, "iou_ref": i0, "iou_fit": i1, "x_rot_deg_trans_mm": best.x.tolist(), "inhand_p_m": p, "inhand_q_xyzw": q, "vs_sim": c},
              open(os.path.join(S, "rgb_fit.json"), "w"), indent=1)
    print(f"[rgb] {S}/rgb_fit.json, rgb_fit.png (초록 = 실기 흰 머리, 파랑 = sim 평균, 빨강 = 맞춤)")


if __name__ == "__main__":
    main()
