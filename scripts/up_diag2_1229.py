import numpy as np, imageio.v2 as iio, sys
from PIL import Image
D = "logs/rsl_rl/grasp3_press/2026-12-20_10-36-26_P4H_t3cs27999_S600s2"
for n in ("1024_S600s2_idxrule", "256_rec_up10_rule", "256_rec_up10_pol"):
    d = np.load(f"{D}/p4_traj_{n}.npz"); b = d["btn"] / float(d["pressed_m"]); ok = np.nanmax(b, 0) >= 1; npol = int(d["n_policy"])
    e = np.linalg.norm(d["p"] - d["tp"][None], axis=-1) * 1e3; k = d["k"][:, 0]; i0 = int(np.nonzero(k > npol)[0][0]); f = np.nan_to_num(d["ff"])
    print(n, "누르기 시작 step", i0)
    miss = ~ok & (np.where(d["k"] > npol, f[..., 0], 0).max(0) < .5)
    for lab, m in (("눌림", ok), ("엄지 안 닿음", miss), ("닿았는데 덜 눌림", ~ok & ~miss)):
        if m.sum(): print("  %s %d (%.0f %%): 손 안 피펫 이동 중앙 mm, step" % (lab, m.sum(), 100 * m.mean()), {t: round(float(np.nanmedian(e[t, m])), 1) for t in (1, 5, 10, 20, i0 - 1, i0 + 5, i0 + 10, i0 + 20, 115)}, "| 누르기 직전 힘 N 엄·검·중·약·소", np.round(np.median(f[i0 - 1, m], 0), 1), "| 누르기 전에 20 mm 넘게 움직임 %.0f %%" % (100 * (e[i0 - 1, m] > 20).mean()))
ims = []
for v in ("up0_pol_succ", "up10_rule_fail", "up10_pol_fail"):
    fr = [x for x in iio.get_reader(f"logs/p4/video_1229/{v}.mp4")]
    ims.append(np.concatenate([np.array(Image.fromarray(fr[min(i, len(fr) - 1)][:, :1440]).resize((480, 240))) for i in (0, 10, 38, 50, 110)], 1))
Image.fromarray(np.concatenate(ims, 0)).save(sys.argv[1])
