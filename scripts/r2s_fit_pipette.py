"""real2sim (12-15 밤): RealSense 깊이 한 장에서 손바닥 좌표의 피펫 자세를 잰다 (sim 시작 피펫 자세 맞춤용).

방법: 손 메쉬 (URDF, 실기 관절각으로 자세) 를 점 구름에 맞춰 카메라->손바닥 변환을 얻고 (여러 시작점 ICP),
     손에 붙은 점을 뺀 나머지에 피펫 메쉬를 맞춘다 (시작 = sim 시작 상태 평균 자세). 결과를 sim 평균과 비교.
Isaac 없이 CPU 로 돈다 (open3d, trimesh, scipy). 실행 환경: scratchpad r2s_venv 또는 pip install open3d trimesh scipy opencv-python-headless.

    python scripts/r2s_fit_pipette.py --snap real_data/1215/run1_thumb --q real_data/1215/run1.npz [--roi x0,y0,x1,y1] [--zmax 0.8]
    python scripts/r2s_fit_pipette.py --selftest        # 가짜 장면 (피펫을 알려진 만큼 옮김) 으로 되찾는지

출력 (<snap>/fit.json, fit_overlay.png): 피펫 root 의 손바닥 좌표 위치·quat (xyzw, 이 레포 순서), sim 평균 대비 이동 mm·축 기울기°·축 돌림°, ICP 맞음 정도.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_URDF = os.path.join(REPO, "assets/generated/fr5_v6_f_r.urdf")
PIP_URDF = os.path.join(REPO, "assets/generated/pipette_scan.urdf")
SIM_REF = os.path.join(REPO, "logs/p4/sim_inhand_ref.json")
REAL_RDY = "/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s/real_rdy.npz"
FN = ["엄지", "검지", "중지", "약지", "소지"]
JOINTS = ["rh_F0%d_J0%d" % (f, j) for f in range(1, 6) for j in range(1, 5)]   # = HAND_DOFS (bundle.json joints)


# ---------------------------------------------------------------- URDF 정기구학 (손바닥 기준)
def _T(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix()                 # URDF rpy = 고정축 x, y, z
    T[:3, 3] = xyz
    return T


def _vec(el, key, default="0 0 0"):
    return np.array([float(v) for v in (el.get(key, default) if el is not None else default).split()])


def parse_urdf(path):
    root = ET.parse(path).getroot()
    base = os.path.dirname(path)
    links, joints = {}, {}
    for l in root.findall("link"):
        vis = []
        for v in l.findall("visual"):
            m = v.find("geometry/mesh")
            if m is None:
                continue
            o = v.find("origin")
            vis.append((os.path.normpath(os.path.join(base, m.get("filename"))), _T(_vec(o, "xyz"), _vec(o, "rpy")),
                        _vec(m, "scale", "1 1 1")))
        links[l.get("name")] = vis
    for j in root.findall("joint"):
        o = j.find("origin")
        joints[j.find("child").get("link")] = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                                                   T=_T(_vec(o, "xyz"), _vec(o, "rpy")), axis=_vec(j.find("axis"), "xyz", "1 0 0"))
    return links, joints


def fk(links, joints, root, q):
    """root 링크 기준 각 링크 자세. q = {관절 이름: 값} (없으면 0)."""
    T = {root: np.eye(4)}
    todo = [root]
    while todo:
        p = todo.pop()
        for c, j in joints.items():
            if j["parent"] != p:
                continue
            M = np.eye(4)
            v = q.get(j["name"], 0.0)
            if j["type"] in ("revolute", "continuous"):
                M[:3, :3] = Rot.from_rotvec(j["axis"] / np.linalg.norm(j["axis"]) * v).as_matrix()
            elif j["type"] == "prismatic":
                M[:3, 3] = j["axis"] * v
            T[c] = T[p] @ j["T"] @ M
            todo.append(c)
    return T


_MESH = {}


def sample_link_points(links, T, keep, spacing=0.0015):
    """keep 에 든 링크들의 표면 점 (root 좌표) 과 법선."""
    P, N = [], []
    for name in keep:
        for f, To, sc in links.get(name, []):
            if f not in _MESH:
                _MESH[f] = trimesh.load(f, force="mesh")
            m = _MESH[f].copy()
            m.apply_scale(sc)
            n = max(200, int(m.area / spacing ** 2))
            pts, fi = trimesh.sample.sample_surface(m, n, seed=0)
            M = T[name] @ To
            P.append(pts @ M[:3, :3].T + M[:3, 3])
            N.append(m.face_normals[fi] @ M[:3, :3].T)
    return np.concatenate(P), np.concatenate(N)


def subtree(joints, root):
    out, todo = [root], [root]
    while todo:
        p = todo.pop()
        for c, j in joints.items():
            if j["parent"] == p:
                out.append(c)
                todo.append(c)
    return out


def hand_model(q20):
    links, joints = parse_urdf(HAND_URDF)
    T = fk(links, joints, "rh_Palm", dict(zip(JOINTS, q20)))
    return sample_link_points(links, T, subtree(joints, "rh_Palm"))


def pipette_model():
    links, joints = parse_urdf(PIP_URDF)
    T = fk(links, joints, "base_link", {})
    return sample_link_points(links, T, list(T.keys()))


def pose_T(p, q_xyzw):
    """이 레포 (Isaac Lab 3, click.py) 의 quat 순서는 x, y, z, w."""
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(q_xyzw).as_matrix()
    T[:3, 3] = p
    return T


def T_pose(T):
    return T[:3, 3].tolist(), Rot.from_matrix(T[:3, :3]).as_quat().tolist()


# ---------------------------------------------------------------- 실기 점 구름
def load_snap(d, roi=None, zmin=0.05, zmax=1.0):
    meta = json.load(open(os.path.join(d, "intr.json")))
    depth = np.load(os.path.join(d, "depth_mm.npy")).astype(np.float64) * 1e-3
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = (depth > zmin) & (depth < zmax)
    if roi:
        x0, y0, x1, y1 = roi
        ok &= (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    z = depth[ok]
    pts = np.stack([(u[ok] - meta["ppx"]) / meta["fx"] * z, (v[ok] - meta["ppy"]) / meta["fy"] * z, z], 1)
    return pts, meta


def pcd(P, N=None):
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    if N is not None:
        c.normals = o3d.utility.Vector3dVector(N)
    return c


def icp(src, tgt, T0, dists, kernel=None):
    """real (src) -> model (tgt, 법선 있음) 점-면 ICP, 거리 문턱을 줄여 가며. 반환 (T, 맞은 비율, rmse).
    kernel = Tukey 폭. None 이면 단계마다 문턱의 1/3 (처음부터 좁으면 큰 어긋남을 이상값으로 버려 제자리에 머문다)."""
    T = T0
    for d in dists:
        est = o3d.pipelines.registration.TransformationEstimationPointToPlane(o3d.pipelines.registration.TukeyLoss(k=kernel or d / 3))
        r = o3d.pipelines.registration.registration_icp(src, tgt, d, T, est,
                                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
        T = r.transformation
    return T, r.fitness, r.inlier_rmse


def fit_hand(real, hand_P, hand_N, n_dir=80, n_roll=12, seed=0):
    """여러 시작점: 카메라 -> 손바닥 회전을 구면 고르게 (방향 n_dir × 축 돌림 n_roll), 위치는 무게중심 맞춤."""
    rs = np.random.default_rng(seed)
    src_full = pcd(real)
    src = src_full.voxel_down_sample(0.004)
    tgt = pcd(hand_P, hand_N)
    tgt_s = tgt.voxel_down_sample(0.003)
    tgt_s = pcd(*_nearest_normals(np.asarray(tgt_s.points), hand_P, hand_N))
    c_real, c_hand = real.mean(0), hand_P.mean(0)
    golden = np.pi * (3 - np.sqrt(5))
    cands = []
    for i in range(n_dir):
        zz = 1 - 2 * (i + 0.5) / n_dir
        r = np.sqrt(1 - zz * zz)
        d = np.array([np.cos(golden * i) * r, np.sin(golden * i) * r, zz])
        base = Rot.align_vectors([d], [[0, 0, 1]])[0]
        for k in range(n_roll):
            R = (base * Rot.from_rotvec([0, 0, 2 * np.pi * k / n_roll])).as_matrix()
            T0 = np.eye(4)
            T0[:3, :3] = R
            T0[:3, 3] = c_hand - R @ c_real
            T, fit, rmse = icp(src, tgt_s, T0, [0.03, 0.015, 0.008])
            cands.append((fit / (rmse + 1e-3), T, fit, rmse))
    cands.sort(key=lambda c: -c[0])
    best = []
    for _, T, _, _ in cands[:6]:                                        # 상위 6 개를 촘촘히
        Tf, fit, rmse = icp(src_full.voxel_down_sample(0.002), tgt, T, [0.008, 0.004, 0.0025], kernel=0.002)
        best.append((fit / (rmse + 1e-4), Tf, fit, rmse))
    best.sort(key=lambda c: -c[0])
    second = best[1] if len(best) > 1 else None
    gap = None
    if second is not None:                                              # 1·2 등이 다른 자세면 애매함 (경고)
        dR = Rot.from_matrix(best[0][1][:3, :3].T @ second[1][:3, :3]).magnitude()
        gap = float(np.degrees(dR))
    return best[0][1], best[0][2], best[0][3], gap


def _nearest_normals(P, Pm, Nm):
    _, i = cKDTree(Pm).query(P)
    return P, Nm[i]


def fit_pipette(real_palm, hand_P, pip_P, pip_N, T_ref, hand_gap=0.003, near=0.03):
    """손에 붙은 점 (hand_gap 안) 을 빼고, sim 평균 자세 근처 (near 안) 점에 피펫 메쉬 맞춤. 반환 피펫 자세 (손바닥 기준)."""
    d_h, _ = cKDTree(hand_P).query(real_palm)
    pip_ref = pip_P @ T_ref[:3, :3].T + T_ref[:3, 3]
    d_p, _ = cKDTree(pip_ref).query(real_palm)
    sel = real_palm[(d_h > hand_gap) & (d_p < near)]
    if len(sel) < 200:
        return None, 0.0, float("nan"), len(sel)
    src = pcd(sel).voxel_down_sample(0.0015)
    best = None
    for rx in (-8, 0, 8):                                               # 여러 시작점: 피펫 좌표에서 기울기 x·y, 축 돌림 z [deg]
        for ry in (-8, 0, 8):
            for rz in (-25, 0, 25):
                D = np.eye(4)
                D[:3, :3] = Rot.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()
                T0 = T_ref @ D
                tgt = pcd(pip_P @ T0[:3, :3].T + T0[:3, 3], pip_N @ T0[:3, :3].T)
                A, fit, rmse = icp(src, tgt, np.eye(4), [0.015, 0.008, 0.004, 0.0025])
                sc = fit / (rmse + 1e-4)
                if best is None or sc > best[0]:
                    best = (sc, np.linalg.inv(A) @ T0, fit, rmse)          # A·s ≈ T0·m  ->  s ≈ A⁻¹ T0 m
    return best[1], best[2], best[3], len(sel)


def finger_offsets(real_palm, q20):
    """손 맞춤 뒤 손가락마다 따로 ICP: 손가락 끝 무게중심이 몇 mm 옮겨야 실기 점과 맞나. 크면 관절 영점 차이 (손 안 피펫 자세와 다른 원인)."""
    links, joints = parse_urdf(HAND_URDF)
    T = fk(links, joints, "rh_Palm", dict(zip(JOINTS, q20)))
    out = {}
    for f in range(1, 6):
        names = [n for n in T if n.startswith("rh_Finger%02d" % f)]
        P, N = sample_link_points(links, T, names)
        d, _ = cKDTree(P).query(real_palm)
        sel = real_palm[d < 0.008]
        if len(sel) < 100:
            out[f] = None
            continue
        A, fit, rmse = icp(pcd(sel).voxel_down_sample(0.0015), pcd(P, N), np.eye(4), [0.008, 0.004, 0.0025])
        tip = sample_link_points(links, T, ["rh_Finger%02d_Link05" % f])[0].mean(0)
        Ai = np.linalg.inv(A)                                           # 모델을 실기 쪽으로 옮기는 변환
        out[f] = {"tip_shift_mm": float(np.linalg.norm(Ai[:3, :3] @ tip + Ai[:3, 3] - tip) * 1e3),
                  "rot_deg": float(np.degrees(Rot.from_matrix(Ai[:3, :3]).magnitude())), "points": int(len(sel)), "rmse_mm": rmse * 1e3}
    return out


def compare(T_fit, T_ref):
    """sim 평균 대비: 손바닥 좌표 이동 mm, 피펫 축 (z) 기울기 차°, 축 둘레 돌림°."""
    dp = (T_fit[:3, 3] - T_ref[:3, 3]) * 1e3
    zf, zr = T_fit[:3, 2], T_ref[:3, 2]
    tilt = np.degrees(np.arccos(np.clip(zf @ zr, -1, 1)))
    dR = T_ref[:3, :3].T @ T_fit[:3, :3]
    roll = np.degrees(Rot.from_matrix(dR).as_rotvec()[2])               # 피펫 좌표 z 둘레 (근사)
    return {"d_pos_mm_palm": dp.round(2).tolist(), "d_pos_norm_mm": float(np.linalg.norm(dp)), "tilt_deg": float(tilt), "roll_deg": float(roll)}


def overlay(d, meta, T_palm_from_cam, layers, out):
    import cv2
    img = cv2.imread(os.path.join(d, "color.png"))
    if img is None:
        img = np.zeros((meta["h"], meta["w"], 3), np.uint8)
    Tc = np.linalg.inv(T_palm_from_cam)
    for P, col in layers:
        Q = P @ Tc[:3, :3].T + Tc[:3, 3]
        Q = Q[Q[:, 2] > 0.01]
        u = (Q[:, 0] / Q[:, 2] * meta["fx"] + meta["ppx"]).astype(int)
        v = (Q[:, 1] / Q[:, 2] * meta["fy"] + meta["ppy"]).astype(int)
        ok = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
        img[v[ok], u[ok]] = col
    cv2.imwrite(out, img)


def load_q(path):
    if path is None:
        path = REAL_RDY
    if path.endswith(".json"):
        return np.asarray(json.load(open(path))["q"], dtype=np.float64)
    return np.median(np.load(path)["q"], axis=0)                       # 멈춘 구간 기록이면 중앙값


def run(snap, q20, roi=None, zmax=1.0, n_dir=80):
    ref = json.load(open(SIM_REF))
    T_ref = pose_T(ref["inhand_p_m"], ref["inhand_q_xyzw"])
    hand_P, hand_N = hand_model(q20)
    pip_P, pip_N = pipette_model()
    real, meta = load_snap(snap, roi, zmax=zmax)
    print(f"[fit] 점 {len(real)} 개, 손 메쉬 점 {len(hand_P)}, 피펫 {len(pip_P)}")
    T_h, fit_h, rmse_h, gap = fit_hand(real, hand_P, hand_N, n_dir=n_dir)
    real_palm = real @ T_h[:3, :3].T + T_h[:3, 3]
    print(f"[fit] 손 맞춤: 맞은 비율 {fit_h:.2f}, rmse {rmse_h * 1e3:.2f} mm, 1·2 등 자세 차 {gap if gap is None else round(gap, 1)}°")
    fo = finger_offsets(real_palm, q20)
    print("[fit] 손가락별 따로 맞추면 끝 이동 (mm): " + ", ".join(f"{FN[f - 1]} {v['tip_shift_mm']:.1f}" if v else f"{FN[f - 1]} -" for f, v in fo.items())
          + "  (크면 관절 영점 차이 의심)")
    T_p, fit_p, rmse_p, n_sel = fit_pipette(real_palm, hand_P, pip_P, pip_N, T_ref)
    out = {"snap": snap, "hand_fit": fit_h, "hand_rmse_mm": rmse_h * 1e3, "hand_top2_gap_deg": gap, "pip_points": n_sel,
           "T_palm_from_cam": T_h.tolist(), "finger_offsets": fo}
    if T_p is None:
        print(f"[fit] 피펫 점이 모자람 ({n_sel}) — roi·zmax 확인")
    else:
        p, q = T_pose(T_p)
        c = compare(T_p, T_ref)
        out.update({"pip_fit": fit_p, "pip_rmse_mm": rmse_p * 1e3, "inhand_p_m": p, "inhand_q_xyzw": q, "vs_sim": c})
        print(f"[fit] 피펫 맞춤: 점 {n_sel}, 맞은 비율 {fit_p:.2f}, rmse {rmse_p * 1e3:.2f} mm")
        print(f"[fit] sim 평균 대비: 이동 {c['d_pos_mm_palm']} mm (|{c['d_pos_norm_mm']:.1f}|), 축 기울기 {c['tilt_deg']:.1f}°, 축 돌림 {c['roll_deg']:.1f}°")
    json.dump(out, open(os.path.join(snap, "fit.json"), "w"), indent=1)
    layers = [(hand_P, (0, 200, 0)), (pip_P @ T_ref[:3, :3].T + T_ref[:3, 3], (255, 120, 0))]
    if T_p is not None:
        layers.append((pip_P @ T_p[:3, :3].T + T_p[:3, 3], (0, 0, 255)))
    overlay(snap, meta, T_h, layers, os.path.join(snap, "fit_overlay.png"))
    print(f"[fit] {snap}/fit.json, fit_overlay.png (초록 손, 파랑 sim 평균 피펫, 빨강 맞춘 피펫)")
    return out


# ---------------------------------------------------------------- 가짜 장면 시험
def selftest(out_dir, d_mm=(4.0, -3.0, 2.0), d_rot_deg=(6.0, -4.0, 10.0), noise_mm=0.8, seed=1):
    """sim 평균에서 피펫을 알려진 만큼 옮긴 장면을 임의 카메라에서 깊이 영상으로 만들고 (가려짐 포함), 되찾는지."""
    rng = np.random.default_rng(seed)
    ref = json.load(open(SIM_REF))
    T_ref = pose_T(ref["inhand_p_m"], ref["inhand_q_xyzw"])
    D = np.eye(4)
    D[:3, :3] = Rot.from_euler("xyz", d_rot_deg, degrees=True).as_matrix()
    D[:3, 3] = np.array(d_mm) * 1e-3
    T_true = T_ref @ D                                                   # 피펫 자기 좌표에서 옮김
    q20 = load_q(None)
    hand_P, _ = hand_model(q20)
    pip_P, _ = pipette_model()
    scene = np.concatenate([hand_P, pip_P @ T_true[:3, :3].T + T_true[:3, 3]])
    c = scene.mean(0)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    R = Rot.align_vectors([[0, 0, 1]], [-d])[0].as_matrix()            # 카메라 z 가 장면을 봄
    cam = c + d * 0.42
    Pc = (scene - cam) @ R.T
    w, h, f = 848, 480, 430.0
    u = np.round(Pc[:, 0] / Pc[:, 2] * f + w / 2).astype(int)
    v = np.round(Pc[:, 1] / Pc[:, 2] * f + h / 2).astype(int)
    depth = np.full((h, w), np.inf)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    for uu, vv, zz in zip(u[ok], v[ok], Pc[ok, 2]):                     # z-버퍼 (가려짐)
        if zz < depth[vv, uu]:
            depth[vv, uu] = zz
    depth[np.isinf(depth)] = 0
    depth[depth > 0] += rng.normal(0, noise_mm * 1e-3, (depth > 0).sum())
    yy, xx = np.mgrid[0:h, 0:w]                                         # 뒤 배경 평면 (책상)
    bg = (depth == 0) & (yy > h * 0.75)
    depth[bg] = 0.6
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "depth_mm.npy"), np.round(depth * 1e3).astype(np.uint16))
    json.dump({"fx": f, "fy": f, "ppx": w / 2, "ppy": h / 2, "w": w, "h": h}, open(os.path.join(out_dir, "intr.json"), "w"))
    truth = compare(T_true, T_ref)
    print(f"[selftest] 정답 sim 평균 대비: 이동 {truth['d_pos_mm_palm']} mm, 축 기울기 {truth['tilt_deg']:.1f}°, 축 돌림 {truth['roll_deg']:.1f}°")
    r = run(out_dir, q20, zmax=0.55)
    if "inhand_p_m" in r:
        T_fit = pose_T(r["inhand_p_m"], r["inhand_q_xyzw"])
        e = compare(T_fit, T_true)
        print(f"[selftest] 오차 (맞춤 - 정답): 위치 {e['d_pos_norm_mm']:.2f} mm, 축 기울기 {e['tilt_deg']:.2f}°, 축 돌림 {e['roll_deg']:.2f}°")



# ---------------------------------------------------------------- 사진 없이: 촉각 접촉 패턴으로 맞춤 (12-15 밤, 비교·대비용)
PADS = [n for f in range(1, 6) for n in ("rh_Finger%02d_Link05" % f, "rh_Finger%02d_S%02d" % (f, 2 * f), "rh_Finger%02d_S%02d" % (f, 2 * f - 1))]


def contact_fit(q20, touch, w_pen=5.0, out=None, w_reg=0.0):
    """실기에서 닿은 패드 (touch: 15 개 bool, TACTILE18 손가락 부분) 가 피펫 면에 닿고 (거리 0), 손 어디도 피펫을 뚫지 않게
    피펫 자세 (sim 평균에서 6 자유도) 를 최소제곱으로 푼다. 부호 거리 = 가장 가까운 피펫 점 법선 기준 (안쪽 음수)."""
    from scipy.optimize import least_squares
    links, joints = parse_urdf(HAND_URDF)
    T = fk(links, joints, "rh_Palm", dict(zip(JOINTS, q20)))
    pad_pts = [sample_link_points(links, T, [n], spacing=0.002)[0] for n in PADS]
    hand_P, _ = sample_link_points(links, T, subtree(joints, "rh_Palm"), spacing=0.003)
    pip_P, pip_N = pipette_model()
    kd = cKDTree(pip_P)
    ref = json.load(open(SIM_REF))
    T_ref = pose_T(ref["inhand_p_m"], ref["inhand_q_xyzw"])

    def Tof(x):
        D = np.eye(4)
        D[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
        D[:3, 3] = x[3:] * 1e-3
        return T_ref @ D                                                 # 피펫 자기 좌표에서 회전 (rad)·이동 (mm)

    def sdist(Ti, X):
        Xl = (X - Ti[:3, 3]) @ Ti[:3, :3]                               # 피펫 좌표로
        d, i = kd.query(Xl)
        s = np.sign(np.einsum("ij,ij->i", Xl - pip_P[i], pip_N[i]))
        return d * np.where(s == 0, 1, s)

    def res(x):
        Ti = Tof(x)
        r = []
        for k, pts in enumerate(pad_pts):
            sd = sdist(Ti, pts)
            if touch[k]:
                r.append(sd.min() * 1e3)                                 # 닿은 패드: 가장 가까운 점이 면 위 (mm)
            else:
                r.append(min(0.0, sd.min() - 0.5e-3) * 1e3)              # 안 닿은 패드: 0.5 mm 넘게 떨어져 있으면 벌점 없음
        pen = np.minimum(0.0, sdist(Ti, hand_P) + 0.5e-3) * 1e3          # 0.5 mm 넘게 뚫으면 벌점
        reg = w_reg * np.concatenate([np.degrees(x[:3]), x[3:]])           # sim 평균에서 덜 바꾸기 (° 와 mm 를 같은 무게)
        return np.concatenate([r, w_pen * np.sort(pen)[:50], reg])            # 가장 깊이 뚫은 50 점

    best = None
    for rz in (-0.4, 0.0, 0.4):                                          # 축 돌림 시작점 3 개
        x0 = np.array([0, 0, rz, 0, 0, 0], dtype=np.float64)
        r = least_squares(res, x0, diff_step=1e-3, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    Tf = Tof(best.x)
    rr = res(best.x)
    c = compare(Tf, T_ref)
    p, q = T_pose(Tf)
    pad_mm = {PADS[k]: round(float(rr[k]), 2) for k in range(len(PADS))}
    o = {"method": "contact", "touch": [bool(t) for t in touch], "cost": float(best.cost), "pad_signed_mm": pad_mm,
         "max_pen_mm": float(-min(0.0, rr[len(PADS):len(PADS) + 50].min() / w_pen)), "x_rotvec_rad_trans_mm": best.x.tolist(), "inhand_p_m": p, "inhand_q_xyzw": q, "vs_sim": c}
    print(f"[contact] sim 평균 대비: 이동 {c['d_pos_mm_palm']} mm (|{c['d_pos_norm_mm']:.1f}|), 축 기울기 {c['tilt_deg']:.1f}°, 축 돌림 {c['roll_deg']:.1f}°")
    print(f"[contact] 닿아야 할 패드 거리 (mm): " + ", ".join(f"{k[3:]} {v}" for k, v, t in zip(pad_mm, pad_mm.values(), touch) if t))
    print(f"[contact] 최대 뚫림 {o['max_pen_mm']:.2f} mm, cost {best.cost:.2f}")
    if out:
        json.dump(o, open(out, "w"), indent=1)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap")
    ap.add_argument("--q", default=None, help="실기 q (rad, HAND_DOFS 순서): npz (q 키, 중앙값) 또는 json. 없으면 12-14 실기 30 회 rdy 기록")
    ap.add_argument("--roi", default=None, help="화소 상자 x0,y0,x1,y1 (손·피펫만)")
    ap.add_argument("--zmax", type=float, default=1.0, help="이보다 먼 깊이는 버림 [m]")
    ap.add_argument("--n_dir", type=int, default=80)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--contact", default=None, help="사진 없이 촉각 접촉으로 맞춤: 결과 json 경로. --q 의 npz 에 tactile (hPa) 이 있으면 1050 넘는 비율 > 0.5 인 패드 = 닿음")
    ap.add_argument("--selftest_dir", default="/home/wr/.cache/isaaclab_assets/claude-1000/s/023956279682/scratchpad/r2s_selftest")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.selftest_dir)
    elif a.contact:
        qp = a.q or REAL_RDY
        tac = np.load(qp)["tactile"] if qp.endswith(".npz") and "tactile" in np.load(qp).files else None
        touch = (tac[:, :15] > 1050).mean(0) > 0.5 if tac is not None else np.ones(15, bool)
        contact_fit(load_q(a.q), touch, out=a.contact)
    else:
        roi = [int(v) for v in a.roi.split(",")] if a.roi else None
        run(a.snap, load_q(a.q), roi, a.zmax, a.n_dir)
