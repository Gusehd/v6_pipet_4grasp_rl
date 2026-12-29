"""12-28: 팁 버리기 시작 저장본 (snap_r2s_1215.pt, 281 개) 에서 피펫만 긴 축 (pip z, 위쪽) 으로 d mm 민 저장본을 만든다. 손은 그대로.
까닭: 승헌님 걸림 기록 = 누르기 직전 중지 끝 압력이 없음 (피펫이 중지에 안 얹힘). 팁을 끼울 때 피펫이 손 안에서 위로 밀린 경우를 흉내 낸다 (추측: 실제 밀림 방향·크기는 못 쟀다).
출력 logs/p4/snap_up{3,6,10}_1228.pt, 섞은 것 snap_mixup_1228.pt (원래 + 3 + 6 + 10)"""
import torch
S = torch.load("logs/p4/snap_r2s_1215.pt", map_location="cpu", weights_only=False); n = len(S["joint_pos"])
def rot(q, v):                                                             # xyzw
    u, w = q[:, :3], q[:, 3:]; t = 2 * torch.linalg.cross(u, v); return v + w * t + torch.linalg.cross(u, t)
z = torch.tensor([[0., 0., 1.]]).expand(n, 3)
def sh(d):
    T = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in S.items()}
    T["pip_root_pose"][:, :3] += rot(S["pip_root_pose"][:, 3:7], z) * d * 1e-3; T["inhand_p"] += rot(S["inhand_q"], z) * d * 1e-3
    return T
A = {d: sh(d) for d in (3, 6, 10)}
for d, T in A.items(): torch.save(T, "logs/p4/snap_up%d_1228.pt" % d)
torch.save({k: (torch.cat([v] + [A[d][k] for d in A]) if torch.is_tensor(v) and v.dim() and len(v) == n else v) for k, v in S.items()}, "logs/p4/snap_mixup_1228.pt")
print("원래", n, "위 방향 (세계) 평균", rot(S["pip_root_pose"][:, 3:7], z).mean(0))
