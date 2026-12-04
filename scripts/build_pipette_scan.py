"""실물 피펫 스캔 (assets/parts/pipet_1130.stl, 2026-11-30 사용자) -> 버튼이 따로 움직이는 sim 피펫 `scan`.

스캔은 한 덩어리 (버튼이 붙어 있음) 이고 좌표도 제멋대로다. 여기서 하는 일:
  1. 피펫 좌표로 맞춘다: z = 노즐·그립 축 (원점 = 노즐 끝), +x = 헤드가 뻗는 쪽 (걸이 쪽), -x = 이젝터 버튼 쪽. 단위 mm -> m
  2. 이젝터 버튼 (헤드 뒤로 나온 판) 을 잘라 ejector_link 로 (축 방향 -z 로 12 mm 움직임). 자른 곳 = 목 뒷벽 (x = CUT_X) 바깥, z > CUT_Z
  3. 몸통 충돌 형상 = 볼록 조각들 (구간마다 점을 모아 볼록 껍질). 변환기가 충돌 메시를 모두 볼록 껍질로 만들기 때문에 통째로 넣으면 오목한 곳
     (걸이 밑, 헤드 밑) 이 메워진다
  4. 버튼 치수 (길이·폭·두께·처짐 각·뿌리) 를 재서 출력 -> configs/sim_lab.yaml pipette_variants.scan 에 적는다 (누르는 점 계산에 쓰임)
질량 0.15 kg 은 예전 모델과 같은 추정값 (assumed), 무게 중심·관성은 고른 밀도로 계산.

실행: ~/env_isaaclab/bin/python scripts/build_pipette_scan.py  ->  assets/generated/pipette_scan.urdf, pipette_scan_meshes/
그다음 USD: ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/convert_assets.py --headless --only pipette_scan
"""
import os

import networkx as nx
import numpy as np
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "assets", "parts", "pipet_1130.stl")
OUT = os.path.join(ROOT, "assets", "generated")
NAME = "scan"
CUT_X, CUT_Z = -14.8, 196.5        # [mm] 버튼 = x < CUT_X, z > CUT_Z 에서 가장 큰 덩어리 (목 뒷벽 x -14.5, 그 아래 턱 z 194). 뿌리 양옆의 어깨 (|y| 11 - 13) 도 버튼에 붙어 있다
MASS = 0.15                        # assumed
TRAVEL = 0.012                     # 이젝터 행정 (예전 모델과 같음, assumed)


def align(m):
    """스캔 -> 피펫 좌표 [mm]. 축 = 노즐·그립 구간 단면 중심을 잇는 직선, x = 헤드가 뻗는 방향."""
    P = m.sample(400000, seed=0) if "seed" in trimesh.Trimesh.sample.__code__.co_varnames else m.sample(400000)   # noqa: N806
    a = np.array([0.0, -1.0, 0.0])                                    # 이 스캔에서 대략의 축 (노즐 끝 -> 헤드)
    for _ in range(5):
        t = P @ a
        sel = (t > t.min() + 15) & (t < t.min() + 175)
        b = np.floor((t[sel] - t.min()) / 4).astype(int)
        C = np.array([P[sel][b == k].mean(0) for k in np.unique(b)])  # noqa: N806
        c0 = C.mean(0)
        d = np.linalg.svd(C - c0, full_matrices=False)[2][0]
        a = d if d @ a > 0 else -d
    t = P @ a
    head = P[t > t.min() + 200]
    Q = head - c0                                                     # noqa: N806
    Q = Q - np.outer(Q @ a, a)                                        # noqa: N806
    x = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))[1][:, -1]
    x -= (x @ a) * a
    x /= np.linalg.norm(x)
    if np.corrcoef(Q @ x, head @ a)[0, 1] < 0:
        x = -x
    R = np.stack([x, np.cross(a, x), a])                              # noqa: N806
    V = (m.vertices - c0) @ R.T                                       # noqa: N806
    V[:, 2] -= V[:, 2].min()
    return trimesh.Trimesh(V, m.faces, process=False)


def cap_hole(part):
    """잘린 가장자리 (열린 고리) 를 부채꼴로 막는다 (보이는 모양용. 고리가 거의 평면 · 볼록이라 충분)."""
    e = part.edges_sorted
    u, cnt = np.unique(e, axis=0, return_counts=True)
    g = nx.Graph(u[cnt == 1].tolist())
    V, F = [part.vertices], [part.faces]                              # noqa: N806
    n = len(part.vertices)
    for comp in nx.connected_components(g):
        if len(comp) < 3:
            continue
        loop = [a for a, _ in nx.find_cycle(g.subgraph(comp))]
        V.append(part.vertices[loop].mean(0)[None])
        F.append(np.array([[loop[i], loop[(i + 1) % len(loop)], n] for i in range(len(loop))]))
        n += 1
    out = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)
    trimesh.repair.fix_normals(out)
    return out


def hull(pts):
    return trimesh.convex.convex_hull(pts)


def build():
    mesh_dir = os.path.join(OUT, "pipette_%s_meshes" % NAME)
    os.makedirs(mesh_dir, exist_ok=True)
    m = align(trimesh.load(SRC, force="mesh"))
    V = m.vertices                                                    # noqa: N806
    in_box = (V[:, 0] < CUT_X) & (V[:, 2] > CUT_Z)
    fi = np.where(in_box[m.faces].all(1))[0]
    comp = max(trimesh.graph.connected_components(m.face_adjacency[np.isin(m.face_adjacency, fi).all(1)], nodes=fi), key=len)   # 벽 조각은 몸통에 남긴다
    is_btn = np.zeros(len(V), bool)
    is_btn[np.unique(m.faces[comp])] = True
    btn = cap_hole(m.submesh([comp], append=True))
    body = cap_hole(m.submesh([np.where(~is_btn[m.faces].all(1))[0]], append=True))
    assert len(comp) > 0.95 * len(fi), "버튼 영역에 다른 덩어리가 많다 - CUT_X / CUT_Z 확인"

    # --- 버튼 치수 (옆에서 본 x-z 에서 윗면·아랫면 직선을 맞춘다)
    n = btn.face_normals
    c = btn.triangles_center
    up, dn = c[(n[:, 2] > 0.8)], c[(n[:, 2] < -0.8)]
    ku = np.polyfit(up[:, 0], up[:, 2], 1)                            # 윗면 z = ku0 x + ku1
    kd = np.polyfit(dn[:, 0], dn[:, 2], 1)
    droop = float(np.degrees(np.arctan((ku[0] + kd[0]) / 2.0)))       # x 가 줄수록 내려감 = 처짐
    th = np.radians(droop)
    root = np.array([CUT_X, np.polyval(kd, CUT_X)])                   # 아랫면이 자른 면과 만나는 곳 = ejector_joint 원점 (x, z)
    thick = float((np.polyval(ku, CUT_X) - root[1]) * np.cos(th))
    along = (btn.vertices[:, [0, 2]] - root) @ np.array([-np.cos(th), -np.sin(th)])
    length, width = float(along.max()), float(np.ptp(btn.vertices[btn.vertices[:, 0] < CUT_X - 8.0, 1]))   # 폭은 뿌리 쪽 어깨를 뺀 판에서

    # --- 몸통 충돌 조각 (볼록 껍질). 구간 [mm]
    B = body.vertices                                                 # noqa: N806
    r = np.hypot(B[:, 0], B[:, 1])
    z, x = B[:, 2], B[:, 0]
    reg = {
        "tip": z < 12, "shaft": (z >= 10) & (z < 73), "cone": (z >= 71) & (z < 104),
        "grip0": (z >= 103) & (z < 138), "grip1": (z >= 137) & (z < 172),
        "collar": (z >= 171) & (z < 195) & (r < 19.6),
        "neck": (z >= 194.5) & (z < 214) & (x < 20.5) & (x > CUT_X - 0.3),   # 뒷벽 뒤 (버튼이 내려오는 자리) 는 비운다
        "head": (z >= 211) & (x > CUT_X - 0.5),
        "bump": (z >= 187) & (z < 212) & (x >= 19.0) & (x < 36),
    }
    hx = [17.0, 23.0, 28.0, 32.0, 36.0, 41.0]                         # 걸이는 아래가 오목한 활 모양 -> x 구간으로 나눈다
    for i in range(len(hx) - 1):
        reg["hook%d" % i] = (z >= 172) & (z < 187.5) & (x >= hx[i] - 0.3) & (x < hx[i + 1] + 0.3) & (r > 17.0)
    col = {k: hull(B[s]) for k, s in reg.items()}
    used = np.zeros(len(B), bool)
    for s in reg.values():
        used |= s
    assert used.mean() > 0.995, "충돌 조각에 안 들어간 점 %.2f %%" % (100 * (1 - used.mean()))

    # --- 저장 [m]. 버튼 메시는 ejector_link 좌표 (관절 원점 = root)
    S = 0.001                                                         # noqa: N806

    def save(mesh, name, shift=(0.0, 0.0, 0.0)):
        t = mesh.copy()
        t.apply_translation(-np.array(shift))
        t.apply_scale(S)
        t.export(os.path.join(mesh_dir, name + ".stl"))
    save(body, "body")
    for k, h in col.items():
        save(h, "col_" + k)
    r3 = (root[0], 0.0, root[1])
    save(btn, "ejector", r3)
    btn_hull = hull(btn.vertices)
    save(btn_hull, "col_ejector", r3)

    whole = cap_hole(m)                                               # 고른 밀도의 무게 중심·관성 (버튼 포함 전체, 질량은 MASS)
    com = whole.center_mass * S
    I = whole.moment_inertia * (MASS / whole.mass) * S * S            # noqa: N806, E741
    bc = (btn_hull.center_mass - np.array(r3)) * S
    bx, bz = 0.0295, 0.1985                                           # 트리거 버튼: 스캔에서는 몸통에 붙어 있다 -> 턱 안에 숨긴 작은 원기둥 (관절 이름 · 개수를 예전과 같게)

    def g(n_):
        return '<geometry><mesh filename="pipette_%s_meshes/%s.stl" /></geometry>' % (NAME, n_)
    colx = "\n".join("    <collision>%s</collision>" % g("col_" + k) for k in col)
    cyl = '<origin xyz="-0.00125 0 0" rpy="0 1.57080 0" /><geometry><cylinder radius="0.00300" length="0.00600" /></geometry>'
    urdf = f'''<?xml version="1.0"?>
<!-- 생성물: scripts/build_pipette_scan.py (실물 스캔 assets/parts/pipet_1130.stl). 직접 고치지 말 것 -->
<robot name="finnpipette_novus_1000_scan">
  <material name="body"><color rgba="0.55 0.58 0.62 1" /></material>
  <material name="white"><color rgba="0.96 0.96 0.96 1" /></material>
  <link name="base_link">
    <inertial>
      <origin xyz="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" rpy="0 0 0" />
      <mass value="{MASS}" />
      <inertia ixx="{I[0, 0]:.4e}" ixy="{I[0, 1]:.4e}" ixz="{I[0, 2]:.4e}" iyy="{I[1, 1]:.4e}" iyz="{I[1, 2]:.4e}" izz="{I[2, 2]:.4e}" />
    </inertial>
    <visual>{g("body")}<material name="body" /></visual>
{colx}
  </link>
  <link name="button_link">
    <inertial>
      <origin xyz="-0.001357 0 0" rpy="0 0 0" />
      <mass value="0.002" />
      <inertia ixx="1.4903e-08" ixy="0" ixz="0" iyy="1.8961e-08" iyz="0" izz="1.8961e-08" />
    </inertial>
    <visual>{cyl}<material name="body" /></visual>
    <collision>{cyl}</collision>
  </link>
  <joint name="button_joint" type="prismatic">
    <parent link="base_link" />
    <child link="button_link" />
    <origin xyz="{bx:.5f} 0 {bz:.5f}" rpy="0 0 0" />
    <axis xyz="-1 0 0" />
    <limit lower="0.0" upper="0.0025" effort="5.0" velocity="0.05" />
    <dynamics damping="0.5" friction="0.05" />
  </joint>
  <link name="ejector_link">
    <inertial>
      <origin xyz="{bc[0]:.6f} 0 {bc[2]:.6f}" rpy="0 0 0" />
      <mass value="0.004" />
      <inertia ixx="2.3170e-07" ixy="0" ixz="-2.2269e-09" iyy="5.4422e-07" iyz="0" izz="5.5688e-07" />
    </inertial>
    <visual>{g("ejector")}<material name="white" /></visual>
    <collision>{g("col_ejector")}</collision>
  </link>
  <joint name="ejector_joint" type="prismatic">
    <parent link="base_link" />
    <child link="ejector_link" />
    <origin xyz="{root[0] * S:.5f} 0 {root[1] * S:.5f}" rpy="0 0 0" />
    <axis xyz="0 0 -1" />
    <limit lower="0.0" upper="{TRAVEL:.4f}" effort="20.0" velocity="0.05" />
    <dynamics damping="1.0" friction="0.1" />
  </joint>
</robot>
'''
    with open(os.path.join(OUT, "pipette_%s.urdf" % NAME), "w", encoding="utf-8") as f:
        f.write(urdf)

    # --- 자체 확인: 누르는 점 (pipette_variant.press_face 의 상자 모델) 이 스캔 버튼 윗면에서 1 mm 안에 있는지
    v = dict(length_m=length * S, width_m=width * S, thickness_m=thick * S, droop_deg=droop, press_from_tip_m=0.008,
             root_x_m=root[0] * S, root_z_m=root[1] * S, yaw_deg=0.0)
    import sys
    sys.path.insert(0, os.path.join(ROOT, "source", "pipet_regrasp"))
    from pipet_regrasp import pipette_variant as pv
    face = np.array(pv.press_face(v)) / S
    d = abs(face[2] - np.polyval(ku, face[0])) * np.cos(th)
    assert d < 1.0, "누르는 점이 버튼 윗면에서 %.2f mm 떨어짐" % d
    lo = body.vertices[(np.abs(body.vertices[:, 1]) < 9) & (body.vertices[:, 0] < CUT_X + 1) & (body.vertices[:, 2] > 170)]
    print("피펫 범위 [mm] %s" % np.round(m.bounds, 1).tolist())
    print("버튼: 길이 %.1f, 폭 %.1f, 두께 %.1f mm, 처짐 %.1f°, 뿌리 (x %.1f, z %.1f), 면 %d 개. 누르는 점 %s (윗면에서 %.2f mm)"
          % (length, width, thick, droop, root[0], root[1], len(btn.faces), np.round(face, 1).tolist(), d))
    print("버튼 밑 몸통 턱 z %.1f -> 행정 %.0f mm 뒤 버튼 아랫면 뿌리 z %.1f" % (lo[lo[:, 0] < CUT_X - 1][:, 2].max(), TRAVEL / S, root[1] - TRAVEL / S))
    print("무게 중심 [mm] %s, 충돌 조각 %d 개 (점 %.2f %% 포함)" % (np.round(com / S, 1).tolist(), len(col) + 1, 100 * used.mean()))
    print("sim_lab.yaml pipette_variants.scan: length_m: %.4f, width_m: %.4f, thickness_m: %.4f, droop_deg: %.1f, root_x_m: %.4f, root_z_m: %.4f"
          % (length * S, width * S, thick * S, droop, root[0] * S, root[1] * S))
    return v


if __name__ == "__main__":
    build()
