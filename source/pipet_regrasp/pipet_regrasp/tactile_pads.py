"""보수적 촉각 모델의 패드 기하 (2026-12-07). 촉각 18 채널 (scene_cfg.TACTILE18 순서) 마다 센서 body 좌표 [m].

실기 센서는 패드 **중앙**에 닿아야, 그리고 힘 방향이 패드에 수직에 가까워야 읽힌다 (사용자). sim 의 기존 모델 (net 힘 크기 > 문턱) 은
손끝 가장자리·손가락끼리 접촉에도 켜진다. 보수적 모델은 아래 셋을 모두 만족할 때만 1 이다 (env.py tactile_model = "conservative"):
  1) 피펫과의 접촉 (pc_<센서> 필터 센서)  2) 접촉점이 패드 중심에서 정규화 반지름 r_frac 안  3) 접촉 법선이 패드 법선에서 cone_deg 안, 그 성분이 문턱 이상

값을 얻은 방법 (scripts/tact_probe.py, 손 USD fr5_v6_f_r):
- 손가락 마디 패드 S: 충돌 메시에서 y 가 가장 작은 면 (접촉면) 의 범위. 피펫이 미는 힘은 +y (B 정책 접촉 중앙값 0.9 ~ 1.0)
- 손끝 Link05: 메시 윗면 (z 최대 1.5 mm 안) 범위. 피펫이 미는 힘은 -z
- 손바닥 Palm_0x: 굽은 큰 패드라 메시 외곽 상자의 x, z 범위. 실기 기압 센서가 패드 어디 있는지 모른다 (가정). 힘은 +y
"""
import math

# (중심 (x, y, z) mm, 면 안 두 축 (u, v) 의 index, 반폭 (a_u, a_v) mm, 피펫이 미는 방향 (안쪽 법선))
_S = {  # 손가락 마디 패드: 면 = x-z, 법선 +y
    1: ((-0.7, 0.0, 0.5), (6.0, 8.3)), 2: ((-0.8, 0.0, 0.2), (8.6, 4.0)), 3: ((0.0, 0.0, 0.2), (9.0, 4.0)),
    4: ((0.8, 0.0, 0.2), (8.7, 4.0)), 5: ((2.3, 0.0, 0.5), (7.7, 4.6)),
}
_PALM = [((0.6, 0.0, 5.3), (25.9, 17.5)), ((-2.6, 0.0, -5.9), (27.6, 17.6)), ((-4.5, 0.0, -0.8), (24.2, 15.0))]


def pads():
    """TACTILE18 순서의 (center_m, axes (u, v), half_m (a_u, a_v), normal_in) 리스트."""
    out = []
    for f in range(1, 6):
        out.append(((0.0015, -0.0026, 0.0090), (0, 1), (0.0095, 0.0095), (0.0, 0.0, -1.0)))     # 손끝 P1
        c, h = _S[f]
        for _ in range(2):                                                                       # P2 (바깥 마디), P3 (안쪽 마디): 같은 모양
            out.append((tuple(x * 1e-3 for x in c), (0, 2), tuple(x * 1e-3 for x in h), (0.0, 1.0, 0.0)))
    for c, h in _PALM:
        out.append((tuple(x * 1e-3 for x in c), (0, 2), tuple(x * 1e-3 for x in h), (0.0, 1.0, 0.0)))
    return out


def tensors(device):
    """env 에서 쓰는 텐서: center (18, 3), u_idx, v_idx (18,), half (18, 2), normal (18, 3)."""
    import torch
    p = pads()
    c = torch.tensor([x[0] for x in p], dtype=torch.float32, device=device)
    ui = torch.tensor([x[1][0] for x in p], dtype=torch.long, device=device)
    vi = torch.tensor([x[1][1] for x in p], dtype=torch.long, device=device)
    h = torch.tensor([x[2] for x in p], dtype=torch.float32, device=device)
    n = torch.tensor([x[3] for x in p], dtype=torch.float32, device=device)
    return c, ui, vi, h, n


def cos_cone(deg):
    return math.cos(math.radians(deg))
