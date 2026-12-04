"""피펫 초기 자세와 거치대 상자를 world (env 원점 기준) 좌표로 만든다.

upstream/pipet_rl/pipet_rl/envs/layout.py 이식. 계산식·쿼터니언 순서 (x, y, z, w) 모두 그대로 (Isaac Lab 3.0 도 xyzw).
배치값은 upstream configs/scene.yaml, pipette.yaml (assumed: 실물 배치를 모르는 가정값).
"""
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from pipet_regrasp.demo import Demo, lab_yaml, load_yaml, xyzw

MOUNT_Z = 0.126          # j6_Link -> rh_Palm (URDF arm_hand_joint)


def palm_world(demo, tcp_name):
    p, r = demo.flange_world_rot(tcp_name)
    return p + r.apply([0.0, 0.0, MOUNT_Z]), r


def pipette_home(demo=None):
    """거치대에 걸린 피펫의 world 자세: (원점 = 노즐 하단 위치, quat xyzw, 정면 yaw rad). 축은 수직."""
    demo = demo or Demo()
    sc, pc = load_yaml("configs", "scene.yaml"), load_yaml("configs", "pipette.yaml")
    p, r = palm_world(demo, "approach")
    front = r.apply(sc["pipette_front_palm"])
    yaw = math.atan2(front[1], front[0])
    rz = R.from_euler("z", yaw)
    from pipet_regrasp.pipette_variant import load as _variant
    catch = _variant().get("catch_m", pc["hook_under_m"])                     # 검지가 받치는 점: upstream = 걸이 아랫면, real = 헤드 아랫면
    if os.environ.get("PIPET_CATCH"):                                         # 실험용: "x,y,z" [m]
        catch = [float(t) for t in os.environ["PIPET_CATCH"].split(",")]
    pos = p + r.apply(sc["hook_in_palm"]) - rz.apply(catch)                   # 축 위치 (원점 = 노즐 하단)
    yaw += math.radians(sc.get("pipette_yaw_offset_deg", 0.0))                # 축은 그대로, 자기 축 둘레로 회전
    return pos, xyzw(R.from_euler("z", yaw)), yaw


def holder_dir(demo=None):
    """거치대 갈래가 뻗는 방향 (기둥 쪽) 의 yaw: approach 자세의 손가락 끝 방향."""
    demo = demo or Demo()
    _, r = palm_world(demo, "approach")
    z = r.apply([0.0, 0.0, 1.0])
    return math.atan2(z[1], z[0])


def holder_model():
    """거치대 모양: 환경변수 HOLDER_MODEL > configs/sim_lab.yaml holder_model > fork (upstream)."""
    return os.environ.get("HOLDER_MODEL") or lab_yaml().get("holder_model", "fork")


def _cup():
    """(설정, 기울기 Rotation, 기운 뒤 노즐 하단의 위치 — 기울기 전 피펫 좌표)."""
    hc = lab_yaml()["holder_cup"]
    from pipet_regrasp.pipette_variant import load as _variant
    if "tilt_deg" in _variant():                                        # 피펫 변형이 정한 기울기 (real: 25°)
        hc = dict(hc, tilt_deg=float(_variant()["tilt_deg"]))
    if os.environ.get("HOLDER_TILT_DEG"):                               # 실험용: yaml 을 안 고치고 기운 각도만 바꿔 돌린다
        hc = dict(hc, tilt_deg=float(os.environ["HOLDER_TILT_DEG"]))
    ry = R.from_euler("y", math.radians(hc["tilt_deg"]))
    from pipet_regrasp.pipette_variant import load as _variant
    piv = np.array([0.0, 0.0, _variant().get("pivot_z_m", hc["pivot_z_m"])])
    if "pivot_m" in _variant():                                         # 기울이는 축이 지나는 점 (피펫 좌표 x, z): real 은 검지가 받치는 점 -> 기울여도 그 점은 손 기준 제자리
        piv = np.array([_variant()["pivot_m"][0], 0.0, _variant()["pivot_m"][1]])
    return hc, ry, piv - ry.apply(piv)


def pipette_start(demo=None):
    """에피소드 시작 때 피펫 자세 (원점 위치, quat xyzw). fork = pipette_home 그대로 (수직).
    cup = 살짝 기운 채 (2026-11-23 사용자: 기운 각도가 중요, 10°). 손이 쥐는 곳 (축 위 pivot_z_m) 은 그대로 두고 그 점을 축으로
    피펫 y 축 둘레 tilt_deg — 헤드가 걸이 쪽 (+x), 노즐이 반대쪽 (-x)."""
    pos, q, yaw = pipette_home(demo)
    if holder_model() == "fork":
        return pos, q
    _, ry, origin = _cup()
    rz = R.from_euler("z", yaw)
    return pos + rz.apply(origin), xyzw(rz * ry)


def grasp_tilt(demo=None):
    """(Rotation, 중심 world): 수직 피펫 기준으로 만든 팔 자세 (demo_1 approach) 를 기운 피펫에 맞추는 강체 변환.
    2026-11-23: 수직용 자세 그대로 닫으면 손이 기운 피펫을 억지로 세워 접촉력이 40 N 까지 갔다 (scripts/diag_approach_contact.py).
    피펫을 기울인 것과 같은 변환 (pivot 둘레) 을 팔 끝에 주면 손-피펫 상대 자세가 수직일 때와 같다. fork 는 변환 없음."""
    pos, _, yaw = pipette_home(demo)
    if holder_model() == "fork":
        return R.identity(), np.array(pos, dtype=float)
    hc, ry, _ = _cup()
    from pipet_regrasp.pipette_variant import load as _variant
    if "hand_tilt_deg" in _variant():                                   # 손 (팔 approach 자세) 을 기울이는 각도. real: 0 = 기준 모션의 팔 자세 그대로
        ry = R.from_euler("y", math.radians(float(_variant()["hand_tilt_deg"])))
    if os.environ.get("HAND_TILT_DEG"):                                 # 실험용: 손은 이 각도로 (피펫 기울기와 따로 -> 손-피펫 상대 각도가 바뀐다)
        ry = R.from_euler("y", math.radians(float(os.environ["HAND_TILT_DEG"])))
    rz = R.from_euler("z", yaw)
    from pipet_regrasp.pipette_variant import load as _variant
    return rz * ry * rz.inv(), np.array(pos, dtype=float) + np.array([0.0, 0.0, _variant().get("pivot_z_m", hc["pivot_z_m"])])


def tilt_pose(p, r, demo=None):
    """world 자세 (위치, Rotation) 에 grasp_tilt 를 준 것."""
    rt, c = grasp_tilt(demo)
    return c + rt.apply(np.asarray(p) - c), rt * r


def approach_offset(u, dz, side, side_frac, demo=None):
    """내려오는 경로: approach 자세에서 본 팔 끝 위치 오프셋 (world). u = 내려오기 진행 0 (맨 위) .. 1 (approach).
    두 단계 (2026-11-23 사용자: 옆으로 떨어져서 내려온 다음 옆으로 밀착, 단계를 나눈다):
      1) u < 1 - side_frac: 옆으로 side (피펫 좌표 x, y [m]) 만큼 떨어진 채 피펫 축 방향으로 dz 를 내려온다
      2) 나머지: 높이는 그대로, 옆으로 움직여 approach 에 붙는다
    side 기본 (-40, -15) mm: -x = 손바닥·팔 쪽 (영상에서 오른쪽). -x 로만 비키면 손가락 끝이 여전히 머리 옆을 1.5 mm 로 스쳐
    (손가락이 +x 로 길게 뻗어 있다) -y 로도 15 mm 비킨다 -> 내려올 때 여유 15 mm 이상, 붙을 때 8.5 mm 이상.
    두 단계 모두 5 차 램프라 사이에서 한 번 멈춘다.
    옆으로 비키는 이유: 축 위로 똑바로 내려오면 ready 손의 검지·중지·약지·소지 끝이 피펫 머리 옆 (y = -25 mm 면) 을 여유 1 mm 로
    스친다 (소지 -0.4 mm, 위치 랜덤화 ±5 mm 에서 21 % 가 부딪힘). -y 로 10 mm 비키면 여유 10 mm, 20 mm 면 20 mm."""
    from pipet_regrasp.demo import smooth
    rt, _ = grasp_tilt(demo)
    _, q = pipette_start(demo)
    lat = R.from_quat(q).apply([side[0], side[1], 0.0])
    u1 = 1.0 - side_frac
    if u < u1:
        return rt.apply([0.0, 0.0, 1.0]) * dz * (1.0 - smooth(u / u1)) + lat
    return lat * (1.0 - smooth((u - u1) / max(1e-6, side_frac)))


def cup_fixtures(demo=None):
    """기운 받침 거치대 (2026-11-23 사용자: 거치대 모양은 실물과 달라도 되지만 기운 각도와 충돌이 중요).
    노즐 축 아랫부분 (40 mm 아래) 만 받친다: 손이 지나가는 공간 밖 — 닫을 때 손은 노즐 위 30 mm 아래로 오지 않고, 40 mm 에서도
    축에서 30 mm 안쪽에는 없다. 상자는 기운 피펫 좌표로 놓는다. 그 밑 기둥과 바닥판은 수직. 치수는 가정값 (assumed)."""
    demo = demo or Demo()
    hc, ry, origin = _cup()
    pos, _, yaw = pipette_home(demo)
    rz = R.from_euler("z", yaw)
    out = []

    def box(c, size, tilted=True):
        w = pos + rz.apply(origin + ry.apply(c)) if tilted else pos + rz.apply(c)
        r = rz * ry if tilted else rz
        out.append({"name": "holder_%d" % len(out), "size": tuple(float(v) for v in size), "pos": tuple(float(v) for v in w),
                    "rot": tuple(float(v) for v in xyzw(r)), "color": (0.82, 0.82, 0.84)})

    # 2026-11-23 다시 짬: demo_1 쥐기는 피펫을 제자리에서 쥐지 않는다 — 검지가 걸이 밑으로 들어가 손바닥 쪽 (-x) 으로 6 cm 쯤
    # 끌어당기고 피펫이 손 안에서 20 – 35° 돈다 (scripts/diag_approach_contact.py, fork 거치대). 축을 깊은 홈으로 꽉 잡으면 손과 싸운다
    # (접촉력 40 N). 그래서 실물 (걸이로 걸려 있고 노즐 끝만 닿음) 처럼 '기대어 서 있고 당기면 빠지는' 받침으로:
    #   바닥 + -x 낮은 턱 (lip_h_m, 노즐 하단이 -x 로 미끄러지지 않게) + +x 등받이 (rest_z0_m – wall_h_m, 피펫이 기대는 곳)
    #   + 양옆 볼 (옆으로 구르지 않게). 등받이 아래쪽 (z < rest_z0_m) 은 축에서 recess_m 물러나 있어, 피펫이 턱을 축으로 -x 로 넘어갈 때
    #   노즐 하단이 +x 로 밀려도 끼지 않는다.
    g, wl, h, fl = hc["gap_m"], hc["wall_m"], hc["wall_h_m"], hc["floor_m"]      # 축 중심 – 등받이 면, 벽 두께, 등받이 높이, 바닥 두께
    lg, lh = hc["lip_gap_m"], hc["lip_h_m"]
    gs, z0, rc = hc["side_gap_m"], hc["rest_z0_m"], hc["recess_m"]
    x0, x1 = -lg - wl, g + rc + wl                                               # 받침 바깥 x 범위 (기운 피펫 좌표)
    zb = -hc["floor_gap_m"] - fl                                                 # 벽은 바닥 아랫면까지 내려 바닥과 한 덩어리가 되게
    wy = 2 * gs + 2 * wl
    box([(g + x1) / 2.0, 0.0, (h + z0) / 2.0], (x1 - g, wy, h - z0))             # +x 등받이 (위쪽, 축에 닿는 면)
    box([g + rc + wl / 2.0, 0.0, (z0 + zb) / 2.0], (wl, wy, z0 - zb))            # 등받이 아래쪽 (물러난 면)
    for side in (1.0, -1.0):
        box([(x1 - 0.002) / 2.0, side * (gs + wl / 2.0), (h + zb) / 2.0], (x1 + 0.002, wl, h - zb))   # 양옆 볼 (x -2 mm 부터)
    box([-lg - wl / 2.0, 0.0, (lh + zb) / 2.0], (wl, wy, lh - zb))               # -x 턱
    box([(x0 + x1) / 2.0, 0.0, -hc["floor_gap_m"] - fl / 2.0], (x1 - x0, wy, fl))   # 바닥
    # 기둥: 컵 바닥 밑에서 책상까지 (수직). 바닥판은 책상 위
    low = origin + ry.apply([(x0 + x1) / 2.0, 0.0, -hc["floor_gap_m"] - fl])     # 컵 바닥 아랫면 가운데
    # 기운 바닥 속으로 2 mm 만 파고든다 (한 덩어리). 2026-11-23: 8 mm 였을 때 기둥 윗면이 바닥 위로 3.5 mm 나와 노즐을 뚫었다
    # (시작하자마자 피펫이 4 mm 튀어 오름). 바닥 두께 4 mm, 기울기로 인한 높이 차 ±1.8 mm 라 2 mm 면 바닥 윗면 아래에 머문다
    ztop = float(pos[2] + low[2]) + 0.002
    cw = hc["column_m"]
    box([low[0], 0.0, -float(pos[2]) + ztop / 2.0], (cw, cw, ztop), tilted=False)
    b = hc["base_m"]
    box([low[0] + hc["base_dx_m"], 0.0, -float(pos[2]) + b[2] / 2.0], b, tilted=False)
    return out


def back_fixtures(demo=None):
    """뒷면 지지 거치대 (2026-11-23 사용자: 끝만 잡는 받침은 위험해 보인다 — 실물처럼 피펫 뒷면을 거의 다 받치고 두꺼운 헤드만 열어 둔다.
    처음에는 엄지·검지로만 잡아 들어 올리고, 그 뒤에 나머지 손가락으로 감싸 쥔다).
    피펫은 10° 기운 채 (holder_cup tilt_deg, pivot_z_m 을 같이 쓴다) 뒷면 (+x, 걸이 쪽) 을 등판에 기대고, 플레어 (z 81 - 95 mm) 가 선반에 얹힌다.
    손바닥 쪽 (-x) 과 위는 열려 있어 위·손바닥 쪽으로 빠진다. demo_1 grasp0 (검지가 걸이 밑, 나머지 세 손가락은 벌려 비킴) 로 닫을 때
    손은 +x 쪽에서 z 160 mm 위에만 있다 (scratch 계산 2026-11-23) -> 등판은 z top_z_m (155 mm) 까지. 치수는 가정값 (assumed)."""
    demo = demo or Demo()
    hc, ry, origin = _cup()
    from pipet_regrasp.pipette_variant import load as _variant
    var = _variant()
    hb = dict(lab_yaml()["holder_back"], **var.get("holder_back", {}))            # 피펫 변형마다 다른 치수 (real)
    pc = dict(load_yaml("configs", "pipette.yaml"))
    pc["flare_bottom_z_m"] = var.get("flare_bottom_z_m", pc["flare_bottom_z_m"])
    pos, _, yaw = pipette_home(demo)
    rz = R.from_euler("z", yaw)
    out = []

    def box(lo, hi, tilted=True):
        lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
        c, size = (lo + hi) / 2.0, hi - lo
        w = pos + rz.apply(origin + ry.apply(c)) if tilted else pos + rz.apply(c)
        r = rz * ry if tilted else rz
        out.append({"name": "holder_%d" % len(out), "size": tuple(float(v) for v in size), "pos": tuple(float(v) for v in w),
                    "rot": tuple(float(v) for v in xyzw(r)), "color": (0.82, 0.82, 0.84)})

    ks = var.get("xy_scale", 1.0)                                          # 손잡이를 키운 피펫 변형이면 등판·옆 볼도 그만큼
    xg, t = hb["grip_half_m"] * ks + hb["back_gap_m"], hb["plate_m"]              # 등판 앞면 x, 두께
    zf = pc["flare_bottom_z_m"]                                                   # 플레어 아랫면
    z_top, z_grip, z_low = hb["top_z_m"], hb["grip_z0_m"], hb["low_z_m"]
    wy, ws = hb["cheek_y_m"] + hb["grip_half_m"] * (ks - 1.0), hb["slot_m"] / 2.0
    ct = hb.get("cheek_t_m", t)                                                   # 옆 볼 두께, 높이 범위 (변형마다 다를 수 있다)
    cz0, cz1 = hb.get("cheek_z0_m", z_grip + 0.005), hb.get("cheek_z1_m", z_top - 0.005)
    if "plate_y_m" in hb:                                                         # 좁은 등판 + 옆 볼 높이에서만 넓은 띠 (손가락이 등판 옆을 지나갈 틈)
        box([xg, -hb["plate_y_m"], z_grip], [xg + t, hb["plate_y_m"], z_top])
        box([xg, -wy - ct, cz0], [xg + t, wy + ct, cz1])
    else:
        box([xg, -wy - t, z_grip], [xg + t, wy + t, z_top])                       # 등판 (그립 뒤)
    box([xg, -hb["spine_y_m"], z_low], [xg + t, hb["spine_y_m"], z_grip])         # 등판 아래쪽 (노즐 축 뒤, 좁게)
    for sgn in (1.0, -1.0):
        lo, hi = sorted([sgn * wy, sgn * (wy + ct)])
        box([hb["cheek_x0_m"], lo, cz0], [xg, hi, cz1])                           # 옆 볼 (그립 양옆)
        lo, hi = sorted([sgn * ws, sgn * hb["spine_y_m"]])
        box([hb["shelf_x0_m"], lo, zf - hb["shelf_gap_m"] - hb["shelf_m"]], [xg, hi, zf - hb["shelf_gap_m"]])   # 선반 (플레어 밑, -x 로 열림)
    low = origin + ry.apply([xg + t / 2.0, 0.0, z_low])                           # 등판 아랫면 가운데
    ztop = float(pos[2] + low[2]) + 0.004
    cw = hc["column_m"]
    box([low[0] - cw / 2.0, -cw / 2.0, -float(pos[2])], [low[0] + cw / 2.0, cw / 2.0, -float(pos[2]) + ztop], tilted=False)
    b = hc["base_m"]
    cx = low[0] - hb["base_dx_m"]
    box([cx - b[0] / 2.0, -b[1] / 2.0, -float(pos[2])], [cx + b[0] / 2.0, b[1] / 2.0, -float(pos[2]) + b[2]], tilted=False)
    return out


def saddle_fixtures(demo=None):
    """실물 거치대 (Thermo S 자 띠 스탠드) 를 본뜬 것 (2026-11-23 사용자 사진: docs/img/pipette_real/holder_*.jpg, in_holder_side_with_hand.jpg).
    맨 위 안장이 걸이 밑을 받치고 양옆 갈래가 걸이를 잡는다. 그립 앞면 (+x, 걸이 쪽) 이 띠에 기댄다 - 그립이 아래로 가늘어져서 계단 세 개로 근사.
    피펫은 기운 채 (변형 tilt_deg, 헤드 윗면이 수평) 걸이로 매달려 있고 노즐은 허공에 있다. 치수는 피펫 변형의 holder_saddle (assumed)."""
    demo = demo or Demo()
    hc, ry, origin = _cup()
    from pipet_regrasp.pipette_variant import load as _variant
    hs = _variant()["holder_saddle"]
    pos, _, yaw = pipette_home(demo)
    rz = R.from_euler("z", yaw)
    out = []

    def box(lo, hi, tilted=True):
        lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
        c, size = (lo + hi) / 2.0, hi - lo
        w = pos + rz.apply(origin + ry.apply(c)) if tilted else pos + rz.apply(c)
        r = rz * ry if tilted else rz
        out.append({"name": "holder_%d" % len(out), "size": tuple(float(v) for v in size), "pos": tuple(float(v) for v in w),
                    "rot": tuple(float(v) for v in xyzw(r)), "color": (0.82, 0.82, 0.84)})

    gz0, gr0, gz1, gr1 = _variant().get("grip_r_m", [0.109, 0.0125, 0.198, 0.0192])  # 그립 반지름 (z0, r0, z1, r1). 기본 = real (build_pipette_real.py)
    grip_r = lambda z: gr0 + (gr1 - gr0) * (z - gz0) / (gz1 - gz0)                # noqa: E731
    wy, t, g = hs["plate_y_m"], hs["plate_m"], hs["gap_m"]
    z0, z1 = hs["z0_m"], hs["z1_m"]
    n = 3
    for i in range(n):                                                            # 기대는 띠: 계단마다 그 구간에서 가장 굵은 곳에 맞춘다
        za, zb = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        x = grip_r(zb) + g
        box([x, -wy, za], [x + t, wy, zb])
    xt = grip_r(z1) + g
    (sx0, sx1), sz = hs["saddle_x_m"], hs["saddle_top_z_m"]
    box([xt, -hs["prong_y_m"][1], z1 - 0.008], [sx1, hs["prong_y_m"][1], z1])     # 띠 윗끝에서 안장까지
    box([sx0, -hs["prong_y_m"][1], z1], [sx1, hs["prong_y_m"][1], sz])            # 안장 (걸이 아랫면 바로 밑)
    for sgn in (1.0, -1.0):
        lo, hi = sorted([sgn * hs["prong_y_m"][0], sgn * hs["prong_y_m"][1]])
        box([sx0, lo, sz], [sx1, hi, hs["prong_top_z_m"]])                        # 갈래 (걸이 양옆)
    xl = grip_r(z0 + (z1 - z0) / n) + g + t / 2.0
    low = origin + ry.apply([xl, 0.0, z0])                                        # 띠 아랫끝
    ztop = float(pos[2] + low[2]) + 0.002
    cw = hc["column_m"]
    box([low[0] - cw / 2.0, -cw / 2.0, -float(pos[2])], [low[0] + cw / 2.0, cw / 2.0, -float(pos[2]) + ztop], tilted=False)
    b = hc["base_m"]
    box([low[0] - b[0] / 2.0, -b[1] / 2.0, -float(pos[2])], [low[0] + b[0] / 2.0, b[1] / 2.0, -float(pos[2]) + b[2]], tilted=False)
    return out


def holder_fixtures(demo=None):
    """고정 상자 목록 [{name, size, pos, rot (xyzw), color}]. 모양은 holder_model()."""
    if holder_model() == "saddle":
        return saddle_fixtures(demo)
    if holder_model() == "cup":
        return cup_fixtures(demo)
    if holder_model() == "back":
        return back_fixtures(demo)
    demo = demo or Demo()
    sc, pc = load_yaml("configs", "scene.yaml"), load_yaml("configs", "pipette.yaml")
    h = sc["holder"]
    pos, _, _ = pipette_home(demo)
    yaw = holder_dir(demo)
    rz = R.from_euler("z", yaw)
    rot = tuple(float(x) for x in xyzw(rz))
    z_top = pos[2] + pc["flare_bottom_z_m"]                   # 선반 윗면 = 플레어 아랫면
    t, w = h["prong_thickness_m"], h["prong_width_m"]
    length = h["prong_back_m"] + h["prong_front_m"]
    cx = (h["prong_front_m"] - h["prong_back_m"]) / 2.0
    out = []
    for i, side in enumerate((1.0, -1.0)):
        c = pos + rz.apply([cx, side * (h["slot_m"] + w) / 2.0, 0.0])
        out.append({"name": "holder_prong%d" % i, "size": (length, w, t), "pos": (c[0], c[1], z_top - t / 2.0),
                    "rot": rot, "color": (0.3, 0.3, 0.3)})
    c = pos + rz.apply([h["prong_front_m"] + h["post_m"] / 2.0, 0.0, 0.0])
    out.append({"name": "holder_post", "size": (h["post_m"], 2 * w + h["slot_m"], z_top), "pos": (c[0], c[1], z_top / 2.0),
                "rot": rot, "color": (0.3, 0.3, 0.3)})
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    pos, q, yaw = pipette_home()
    print("피펫 원점", pos, "quat xyzw", q, "yaw deg %.1f" % math.degrees(yaw))
    for f in holder_fixtures():
        print(f)
