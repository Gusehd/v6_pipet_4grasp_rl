"""받은 PC 에서 정책이 같은 계산을 하는지 확인한다. 로봇·CES 없이 돈다.

    python -m pipet_skills.selftest                      # 1) 파일 해시 2) 실기 센서 기록을 넣어 손 목표 비교 3) 한 step 시간
    python -m pipet_skills.selftest --ces-dir CES_2027   # + 흉내 손·팔로 두 스킬을 끝까지 (하드웨어에 연결하지 않음)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from .policy_runner import PolicyRunner
from .skills import EJECT_BUNDLE, HERE, REGRASP_BUNDLE, PipetSkills, _one_thread


def replay(rn, z, k0=None):
    """기록된 센서 값을 차례로 넣고 (손 목표 deg, 전류 mA) 를 돌려준다."""
    if k0 is None:
        rn.start_from(hand_target=z["start_rad"])
    else:
        rn.start_from(hand_target=rn.ref[k0], k=k0, ref_delta=np.zeros(20), push_off=np.zeros(20))
    out, ma, dt = [], [], []
    for q, qd, cur in zip(z["q_deg"], z["qd_deg_s"], z["cur_ma"]):
        t = time.perf_counter()
        a, b = rn.step(rn.deg_to_rad(q), rn.deg_to_rad(qd), cur, np.zeros(18), "hpa")
        dt.append(time.perf_counter() - t)
        out.append(rn.rad_to_deg(a))
        ma.append(b)
    return np.array(out), np.array(ma), np.array(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ces-dir", default=None)
    a = ap.parse_args()
    bad = 0
    with open(os.path.join(HERE, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    for rel, sha in man["sha256"].items():
        with open(os.path.join(HERE, rel), "rb") as f:
            ok = hashlib.sha256(f.read()).hexdigest() == sha
        bad += not ok
        print(f"[{'OK' if ok else '실패'}] 파일 {rel}")
    print(f"torch {torch.__version__}, python {sys.version.split()[0]}")
    for name, bundle in (("regrasp", REGRASP_BUNDLE), ("eject", EJECT_BUNDLE)):
        z = np.load(os.path.join(HERE, "testdata", f"{name}.npz"))
        with _one_thread():
            rn = PolicyRunner(bundle)
            out, ma, dt = replay(rn, z, int(z["k0"]) if name == "regrasp" else None)
        e, em = np.abs(out - z["goal_deg"]).max(), np.abs(ma - z["goal_ma"]).max()
        ok = e < 0.05 and em < 0.5
        slow = np.percentile(dt, 99) * 1e3
        bad += (not ok) + (slow > 25)
        print(f"[{'OK' if ok else '실패'}] {name}: 손 목표 최대 차 {e:.4f}° (허용 0.05), 전류 {em:.3f} mA | 한 step {np.median(dt) * 1e3:.1f} ms, 99 % {slow:.1f} ms (25 ms 아래여야 함)")
    if a.ces_dir:
        sys.path.insert(0, os.path.abspath(a.ces_dir))
        import motion_sequence_vision as m
        hand, arm = m.V6Hand(m.make_link(True), base_cur=m.HAND_CUR), m._DryArm()     # True = 흉내
        hand.connect()
        sk = PipetSkills(m).install()
        try:
            for n in ("grasp0", "grasp1", "grasp2"):
                hand.pose(n, ms=100)
            m.st_regrasp(hand)
            end = np.abs(np.array(hand._goal[1]) * 360 / 4096 - np.array(m.HAND_POSES["grasp4"])).max()
            hand.pose("rdy_push_button3", ms=100)
            out = m.st_remove_tip(arm, hand, ask=lambda q: (_ for _ in ()).throw(RuntimeError("흉내에서 사람을 불렀다: " + q)))
        finally:
            sk.uninstall()
            hand.close()
        ok = end < 0.5 and out["pushes"] == 1
        bad += not ok
        print(f"[{'OK' if ok else '실패'}] 흉내 손: 재파지 끝 목표와 grasp4 차이 {end:.2f}°, 팁 버리기 {out}")
    print("모두 통과" if not bad else f"실패 {bad} 개 - 실기에 쓰지 말 것")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
