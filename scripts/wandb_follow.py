"""돌고 있는 (또는 끝난) 학습의 tensorboard 기록을 읽어 wandb 로 올린다. 학습 프로세스는 건드리지 않는다 (2026-12-04).

    nohup setsid python scripts/wandb_follow.py logs/rsl_rl/regrasp/<run 폴더> > logs/regrasp/wandb_<RUN>.log 2>&1 &
이름·거르기는 pipet_regrasp/rl/wandb_core.py 와 같다 (+ eval/*). 학습이 끝나면 (프로세스가 없고 5 분 동안 새 기록이 없으면) 스스로 끝난다.
다시 실행하면 같은 wandb run 에 이어서 올린다 (이미 올린 step 은 건너뛴다).
"""
import argparse
import math
import os
import subprocess
import time

import wandb
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from pipet_regrasp.rl.wandb_core import wandb_tag

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--project", default="pipet_regrasp")
p.add_argument("--entity", default=os.environ.get("WANDB_USERNAME", "car991231-wonik-robotics"))
p.add_argument("--every", type=float, default=60.0)
a = p.parse_args()

d = os.path.abspath(a.run_dir)
folder = os.path.basename(d)
name = folder.split("_", 2)[2]                                           # <날짜>_<시각>_<이름>
state = os.path.join(d, "wandb_last_step.txt")
last = int(open(state).read()) if os.path.isfile(state) else -1
run = wandb.init(project=a.project, entity=a.entity, name=name, id=folder.replace("_", "-"), resume="allow", dir=d, save_code=False,
                 config={"run_dir": folder}, settings=wandb.Settings(console="off", disable_git=True))
print("[wandb]", run.url, "| 이미 올린 step", last, flush=True)
ea = EventAccumulator(d, size_guidance={"scalars": 0})


def alive():
    return subprocess.run(["pgrep", "-f", "rsl_rl/train.py.*run_name %s " % name], capture_output=True).returncode == 0


def push(final):
    """step 별로 모아 올린다. 마지막 step 은 평가 값이 나중에 더 붙을 수 있어 다음 step 이 나온 뒤에 (final 이면 바로)."""
    global last
    ea.Reload()
    rows = {}
    for t in ea.Tags()["scalars"]:
        w = t if t.startswith("eval/") else wandb_tag(t)
        if w is None:
            continue
        for e in ea.Scalars(t):
            if e.step > last and math.isfinite(e.value):
                rows.setdefault(e.step, {})[w] = e.value
    top = max(rows) if rows else None
    n = 0
    for s in sorted(rows):
        if s == top and not final:
            break
        wandb.log(rows[s], step=s)
        last, n = s, n + 1
    if n:
        with open(state, "w") as f:
            f.write(str(last))
        print("[wandb] %s step %d 까지 (+%d)" % (time.strftime("%H:%M"), last, n), flush=True)
    return n


idle = time.time()
while True:
    try:
        if push(False):
            idle = time.time()
    except Exception as e:                                               # noqa: BLE001 - 네트워크 등: 다음에 다시
        print("[wandb] 오류, 다시 시도:", repr(e), flush=True)
    if not alive() and time.time() - idle > 300:
        break
    time.sleep(a.every)
push(True)
wandb.finish()
print("[wandb] 끝", flush=True)
