#!/usr/bin/env python3
"""환경 (task) 마다 어느 보상 설계를 쓰는지, 설계마다 어떤 항을 어떤 값으로 쓰는지 본다. Isaac 을 띄우지 않는다.

    ~/env_isaaclab/bin/python scripts/show_rewards.py                 # task <-> 설계 표 + 설계별 값 (0 이 아닌 것)
    ~/env_isaaclab/bin/python scripts/show_rewards.py --diff R11 O2   # 두 설계에서 다른 값만
    ~/env_isaaclab/bin/python scripts/show_rewards.py --task Pipet-Grasp3Press-O2-Direct-v0   # 그 환경의 보상 + 구성 요약

보상을 바꿀 때: 값만 다르면 그 설계 class (rewards/press5.py, hold3.py) 를 고치고, 이미 학습에 쓴 설계면 새 설계 class 를 만든다 (옛 run 의 값이 남게).
항을 새로 만들면 rewards/cfg.py (가중치) + rewards/terms.py (계산).
"""
import argparse
import importlib

import gymnasium as gym

import pipet_regrasp.tasks  # noqa: F401
from pipet_regrasp.tasks.grasp3_press.rewards import DESIGNS, RewardsCfg

SKIP = {"name"}


def values(rc):
    return {k: getattr(rc, k) for k in RewardsCfg.__dataclass_fields__ if k not in SKIP}


def nonzero(rc):
    base = values(RewardsCfg())
    return {k: v for k, v in values(rc).items() if v != base[k]}


def task_cfgs():
    out = {}
    for tid, spec in gym.registry.items():
        if tid.startswith("Pipet-Grasp3Press"):
            mod, cls = spec.kwargs["env_cfg_entry_point"].split(":")
            out[tid] = getattr(importlib.import_module(mod), cls)()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"))
    ap.add_argument("--task")
    a = ap.parse_args()
    cfgs = task_cfgs()
    if a.diff:
        ra, rb = (values(DESIGNS[n]()) for n in a.diff)
        print("%-22s %12s %12s" % ("항", a.diff[0], a.diff[1]))
        for k in ra:
            if ra[k] != rb[k]:
                print("%-22s %12s %12s" % (k, ra[k], rb[k]))
        return
    if a.task:
        c = cfgs[a.task]
        print("%s  (%s)" % (a.task, type(c).__name__))
        print("  보상 설계 %s (%s)" % (c.rewards.name, type(c.rewards).__module__.split(".")[-1] + ".py " + type(c.rewards).__name__))
        for k, v in nonzero(c.rewards).items():
            print("    %-22s %s" % (k, v))
        print("  구성: 행동 %d, 관측 %d, critic %d, 에피소드 %.2f 초, 정책 손가락 %s, 정책 시작 %s, 빨리 감기 %d, 촉각 %s, 힘 한계 %g N, 기울기 한계 %g°" % (
            c.action_space, c.observation_space, c.state_space, c.episode_length_s, c.policy_fingers,
            "들기 뒤" if c.policy_from_lift else "쥐기 시작", c.warp_max, c.tactile_layout, c.max_finger_force_n, c.max_tilt_deg))
        return
    print("== 환경 (task) -> 보상 설계 ==")
    for tid, c in cfgs.items():
        tweaked = values(c.rewards) != values(DESIGNS[c.rewards.name]()) if c.rewards.name in DESIGNS else True
        print("  %-46s %-34s %s%s" % (tid, type(c).__name__, c.rewards.name, "  (설계와 값이 다름!)" if tweaked else ""))
    print("\n== 설계별 값 (0 이 아닌 것) ==")
    keys = [k for k in RewardsCfg.__dataclass_fields__ if k not in SKIP and any(k in nonzero(d()) for d in DESIGNS.values())]
    print("%-22s" % "항" + "".join("%8s" % n for n in DESIGNS))
    for k in keys:
        row = []
        for d in DESIGNS.values():
            v = nonzero(d()).get(k)
            row.append("%8s" % ("·" if v is None else ("예" if v is True else v)))
        print("%-22s" % k + "".join(row))


if __name__ == "__main__":
    main()
