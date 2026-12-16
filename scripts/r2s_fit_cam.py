"""real2sim (12-15 밤): 검은 손은 RealSense 깊이가 거의 비어서, 흰 팔 (base_link..j6_Link) 을 깊이에 맞춰 카메라 -> 로봇 바닥 변환을 구한다.
그러면 팔·손 정기구학으로 카메라 좌표의 손바닥 자세가 나온다 (피펫은 다음 단계에서 컬러 영상으로).
    python scripts/r2s_fit_cam.py --snap real_data/1215/run1_front --sensor <cycle_001.csv> --q real_data/1215/run1_rdy.npz
출력 <snap>/cam.json (T_base_from_cam, T_palm_from_cam, 팔 맞춤 rmse), cam_overlay.png (팔 초록, 손 노랑, sim 평균 피펫 파랑)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2s_fit_pipette as f  # noqa: E402

ARM = ["j1", "j2", "j3", "j4", "j5", "j6"]


def arm_q_at(sensor_csv, step_key="confirm"):
    """멈춘 구간 (step 에 step_key) 의 팔 관절 중앙값 [rad]."""
    R = [r for r in csv.DictReader(open(sensor_csv, encoding="utf-8")) if step_key in r["step"]]
    a = np.array([[float(r[f"arm_J{i}_deg"]) for i in range(1, 7)] for r in R])
    return np.radians(np.median(a, 0)), len(R)


def model(arm_q, q20):
    links, joints = f.parse_urdf(f.HAND_URDF)
    qd = dict(zip(ARM, arm_q))
    qd.update(dict(zip(f.JOINTS, q20)))
    T = f.fk(links, joints, "base_link", qd)
    arm_links = ["j2_Link", "j3_Link", "j4_Link", "j5_Link", "j6_Link"]   # 바닥·j1 은 책상에 붙어 가려짐이 많아 뺌
    P, N = f.sample_link_points(links, T, arm_links, spacing=0.004)
    hand_links = f.subtree(joints, "rh_Palm")
    H, _ = f.sample_link_points(links, T, hand_links, spacing=0.003)
    return P, N, H, T


def white_points(snap, roi, zmin, zmax):
    """흰 팔 화소만 (밝고 채도 낮음) -> 벽·책상·검은 손 점을 뺀다."""
    import cv2
    pts, meta = f.load_snap(snap, None, zmin=zmin, zmax=zmax)
    depth = np.load(os.path.join(snap, "depth_mm.npy")).astype(np.float64) * 1e-3
    hsv = cv2.cvtColor(cv2.imread(os.path.join(snap, "color.png")), cv2.COLOR_BGR2HSV)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = (depth > zmin) & (depth < zmax) & (hsv[..., 2] > 170) & (hsv[..., 1] < 45)
    if roi:
        x0, y0, x1, y1 = roi
        ok &= (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    z = depth[ok]
    P = np.stack([(u[ok] - meta["ppx"]) / meta["fx"] * z, (v[ok] - meta["ppy"]) / meta["fy"] * z, z], 1)
    return P, meta


def fit_arm(real, P, N, n_dir, n_roll=8):
    """여러 시작점 ICP. 카메라는 대략 수평 (영상 위쪽 = 로봇 z): base<-cam 회전을 z 둘레 10° 간격 x 기울기 0/±15° 로만 찾는다."""
    src = f.pcd(real).voxel_down_sample(0.010)
    srcf = f.pcd(real).voxel_down_sample(0.004)
    tgt = f.pcd(P, N)
    c_r, c_m = real.mean(0), P.mean(0)
    C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # 카메라 x->로봇 x, 카메라 z(앞)->로봇 y, 카메라 -y(위)->로봇 z
    cands = []
    for yaw in range(0, 360, 10):
        for tx in (-15, 0, 15):
            R = (f.Rot.from_euler("z", yaw, degrees=True) * f.Rot.from_euler("x", tx, degrees=True)).as_matrix() @ C
            T0 = np.eye(4)
            T0[:3, :3] = R
            T0[:3, 3] = c_m - R @ c_r
            T, fit, rmse = f.icp(src, tgt, T0, [0.10, 0.05, 0.025])
            cands.append((fit / (rmse + 1e-3), T))
    cands.sort(key=lambda c: -c[0])
    best = []
    for _, T in cands[:5]:
        Tf, fit, rmse = f.icp(srcf, tgt, T, [0.02, 0.01, 0.006])
        best.append((fit / (rmse + 1e-4), Tf, fit, rmse))
    best.sort(key=lambda c: -c[0])
    gap = float(np.degrees(f.Rot.from_matrix(best[0][1][:3, :3].T @ best[1][1][:3, :3]).magnitude()))
    return best[0][1], best[0][2], best[0][3], gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", required=True)
    ap.add_argument("--sensor", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--zmax", type=float, default=2.2)
    ap.add_argument("--n_dir", type=int, default=40)
    ap.add_argument("--roi", default="380,0,960,440", help="팔이 보이는 화소 상자 (정면 카메라 기본값)")
    a = ap.parse_args()
    arm_q, n = arm_q_at(a.sensor)
    q20 = f.load_q(a.q)
    print(f"[cam] 팔 관절 (멈춤 {n} 행 중앙값) {np.degrees(arm_q).round(2)}")
    P, N, H, T = model(arm_q, q20)
    roi = [int(v) for v in a.roi.split(",")] if a.roi else None
    real, meta = white_points(a.snap, roi, 0.3, a.zmax)
    print(f"[cam] 흰 팔 점 {len(real)}")
    Tb, fit, rmse, gap = fit_arm(real, P, N, a.n_dir)
    print(f"[cam] 팔 맞춤: 맞은 비율 {fit:.2f}, rmse {rmse * 1e3:.2f} mm, 1·2 등 자세 차 {gap if gap is None else round(gap, 1)}°")
    T_palm = T["rh_Palm"]
    T_palm_from_cam = np.linalg.inv(T_palm) @ Tb
    ref = json.load(open(f.SIM_REF))
    Tr = f.pose_T(ref["inhand_p_m"], ref["inhand_q_xyzw"])
    pip_P, _ = f.pipette_model()
    pip_base = (pip_P @ Tr[:3, :3].T + Tr[:3, 3]) @ T_palm[:3, :3].T + T_palm[:3, 3]
    f.overlay(a.snap, meta, Tb, [(P, (0, 200, 0)), (H, (0, 220, 255)), (pip_base, (255, 120, 0))], os.path.join(a.snap, "cam_overlay.png"))
    json.dump({"arm_q_rad": arm_q.tolist(), "arm_fit": fit, "arm_rmse_mm": rmse * 1e3, "top2_gap_deg": gap,
               "T_base_from_cam": Tb.tolist(), "T_palm_from_cam": T_palm_from_cam.tolist()}, open(os.path.join(a.snap, "cam.json"), "w"), indent=1)
    print(f"[cam] {a.snap}/cam.json, cam_overlay.png")


if __name__ == "__main__":
    main()
