"""env 수별 속도 / VRAM (L2). 한 프로세스에 sim 하나라 env 수마다 따로 실행한다.

    for n in 64 256 1024 4096; do ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/bench_envs.py --headless --num_envs $n; done

장면: approach + ready 에서 손을 grasp0 로 닫는 동안 (접촉 있음) 물리 step. 팔 목표 고정 (IK 없음).
정책 step/s = 물리 step/s x env 수 / (물리 Hz / 정책 20 Hz).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="env 수별 속도")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=600)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from pipet_regrasp.demo import REPO, Demo  # noqa: E402
from pipet_regrasp.sim import PipetSim  # noqa: E402


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


def main():
    sc = PipetSim(num_envs=args.num_envs, device=args.device)
    d = Demo()
    q0, q1 = torch.tensor(d.hand_rad("ready")), torch.tensor(d.hand_rad("grasp0"))
    sc.step(10)
    torch.cuda.synchronize()
    t0 = time.time()
    for k in range(args.steps):
        s = min(1.0, k / (args.steps * 0.5))
        sc.set_hand_target(q0 + (q1 - q0) * s)
        sc.physics_step()
    torch.cuda.synchronize()
    wall = time.time() - t0
    hz = 1.0 / sc.dt
    r = {"num_envs": args.num_envs, "physics_steps_per_s": round(args.steps / wall, 1),
         "env_physics_steps_per_s": round(args.steps * args.num_envs / wall),
         "policy_steps_per_s": round(args.steps * args.num_envs / wall / (hz / 20.0)),
         "gpu_used_mb": gpu_used_mb()}
    print("BENCH", json.dumps(r))
    os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
    with open(os.path.join(REPO, "logs", "bench_envs.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
    app.close()
