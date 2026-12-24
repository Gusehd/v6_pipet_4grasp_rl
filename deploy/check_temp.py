"""Read-only check of the hand's motor temperatures (no torque or setting writes). Compare against the start of the 12-23 policy 20-minute run."""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/project/pipet/CES_2027"))
import motion_sequence_vision as ms  # noqa: E402

REF = [32, 31, 29, 29, 33, 31, 29, 28, 33, 31, 30, 29, 32, 32, 30, 29, 32, 30, 29, 27]   # 155236 cycle 1 start
names = [f"{f}_J{j}" for f in ms.FINGERS for j in range(4)]

link = ms.make_link()
link.connect()
try:
    res = link.read_holding_regs(ms.ADDR_SLOW, 39, notify=False)
finally:
    link.close()
if res is None:
    sys.exit("could not read from the hand (connection or power)")
t = list(res.registers)[:20]
for n, v, r in zip(names, t, REF):
    print(f"{n:10s} {v:3d}  (policy start {r:2d}, {v - r:+d})")
mean, rmean = sum(t) / 20, sum(REF) / 20
print(f"mean {mean:.1f} (policy start {rmean:.1f}, {mean - rmean:+.1f})  max {max(t)} (policy start {max(REF)})")
if abs(mean - rmean) <= 1.0 and abs(max(t) - max(REF)) <= 2:
    print("-> similar (mean within 1 °C, max within 2 °C)")
else:
    print("-> still hot, keep cooling" if mean > rmean else "-> colder than the policy start (cooling longer will not help)")
