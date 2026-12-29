"""12-29: 10 mm 밀린 시작에서 버튼이 안 눌린 까닭: 엄지 힘이 버튼 면에 닿았나 (빗나감) / 닿았는데 안 눌렸나 (힘 부족)"""
import numpy as np, torch, sys
from pipet_regrasp.click import PRESS_FACE, quat_apply
D = sys.argv[1]
for n in ("1024_S600s2_idxrule", "256_rec_up10_rule", "256_rec_up10_pol"):
    d = np.load(f"{D}/p4_traj_{n}.npz"); b = d["btn"] / float(d["pressed_m"]); npol = int(d["n_policy"]); T, N = b.shape
    f = np.nan_to_num(d["ff"]); bm = np.nanmax(b, 0); ok = bm >= 1
    pk = d["k"] > npol; ft = np.where(pk, f[..., 0], 0)
    p, q = (torch.tensor(np.nan_to_num(d["pp"][..., s]), dtype=torch.float32).reshape(-1, m) for s, m in ((slice(0, 3), 3), (slice(3, 7), 4)))
    ax = quat_apply(q, torch.tensor([[0., 0., 1.]]).expand(len(p), 3)).reshape(T, N, 3).numpy()
    tv = d["tipvec"]
    print(f"\n== {n}: 눌림 {100*ok.mean():.0f} %, 깊이 중앙(안 눌린 것) {100*np.median(bm[~ok]):.0f} % | step {T}, 누르기 시작 k {npol}")
    for lab, m in (("눌림", ok), ("안 눌림", ~ok)):
        if m.sum() == 0: continue
        F = ft[:, m].max(0); al = np.nansum(tv * ax, -1); perp = np.linalg.norm(tv - al[..., None] * ax, axis=-1)
        i = np.nanargmax(np.where(pk, np.nan_to_num(b), -1), 0); e = np.arange(N)
        print(f"  {lab} {m.sum()}: 엄지 최대 힘 중앙 {np.median(F):.1f} N (10-90 % {np.percentile(F,10):.1f}-{np.percentile(F,90):.1f}), 힘 < 0.5 N {100*(F<.5).mean():.0f} % | 처음 엄지-버튼 축방향 {1e3*np.nanmedian(al[0,m]):+.1f} mm, 옆 {1e3*np.nanmedian(perp[0,m]):.1f} mm | 가장 깊을 때 축 {1e3*np.nanmedian(al[i,e][m]):+.1f}, 옆 {1e3*np.nanmedian(perp[i,e][m]):.1f} | 엄지 관절 끝 {np.round(np.degrees(np.nanmedian(d['jq'][i,e][m],0)),0)[6:26]}")
        h = np.histogram(100 * bm[m], [0, 5, 20, 50, 80, 100, 1e4])[0]; print("    깊이 % 분포 0-5/20/50/80/100/넘음", h)
