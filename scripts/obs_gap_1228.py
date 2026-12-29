"""12-28: 재파지 정책 시작 순간, 실기 (피펫 쥔 16 회) 관측이 sim 시작 상태 (snap_rg) 분포에서 얼마나 벗어나나"""
import json, glob, numpy as np, pandas as pd, torch
np.set_printoptions(linewidth=170, suppress=True, precision=1)
B = json.load(open("deploy/bundles/RGSd/bundle.json")); D = np.array(B["deg_per_rad"]); kp = np.array(B["kp_ma_per_rad"])
s = torch.load("logs/rg/snap_rg.pt", map_location="cpu"); print({k: tuple(v.shape) for k, v in s.items() if torch.is_tensor(v) and k in ("joint_pos", "tau_obs", "hand_target", "hist", "finger_force", "inhand_p")})
X = [pd.read_csv(f) for f in sorted(glob.glob("deploy/logs/push_tip_20261223_155236/regrasp_*.csv"))]
r = lambda c, i: np.array([x[[f"{c}_{j}" for j in range(20)]].to_numpy(float)[i] for x in X])  # noqa: E731
Q, G, C = np.degrees(r("q_deg", 48) / D), np.degrees(r("goal_deg", 47) / D), r("cur_ma", 48)
h = np.degrees(s["hist"][:, -1, :20].numpy()) if "hist" in s else None; g = np.degrees(s["hand_target"].numpy()); t = s["tau_obs"].numpy() * B["tau_ref_nm"] / B["stiffness_nm_per_rad"] * kp
print("관절각 실기", Q.mean(0)); print("관절각 sim ", h.mean(0)); print("차이       ", Q.mean(0) - h.mean(0)); print("sim 퍼짐 std", h.std(0)); print("몇 std     ", (Q.mean(0) - h.mean(0)) / np.maximum(h.std(0), .3))
print("목표 차이 최대 %.2f°" % np.abs(G.mean(0) - g.mean(0)).max())
print("전류 실기 mA", C.mean(0)); print("전류 sim mA ", t.mean(0)); print("몇 std      ", (C.mean(0) - t.mean(0)) / np.maximum(t.std(0), 5))
dq, dt = np.radians(Q.mean(0) - h.mean(0)), (C.mean(0) - t.mean(0)) / kp * B["stiffness_nm_per_rad"] / B["tau_ref_nm"]
m = np.zeros(20); m[[1, 19]] = 1.0                                       # 엄지 J1, 새끼 J3 만
np.savez("logs/rg/shift_all.npz", dq=dq, dtau=dt); np.savez("logs/rg/shift_two.npz", dq=dq * m, dtau=dt * m); print("저장 shift_all, shift_two; dtau", dt.round(2))
