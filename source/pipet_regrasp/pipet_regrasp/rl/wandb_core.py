"""wandb 에 핵심 차트만, 팀원 pipet_rl 과 같은 이름·축으로 올린다 (2026-11-20 사용자 요청).

팀원 레포 curieuxjy/pipet_rl (tools/train_handling.py) 는 task/*, reward/*, train/*, time/* 네 갈래로 올리고
x 축은 누적 env step (agent_steps) 이다. rsl_rl 로거는 Episode/*, Loss/*, Perf/*, Train/*, Policy/* 로 올린다.
여기서는 계산은 건드리지 않고 wandb 로 가는 이름만 바꾸거나 거른다. tensorboard (로컬) 에는 원래 이름 그대로 전부 남는다.

  env extras["log"] 의 'task/…', 'reward/…' 키   -> 그대로 (env.py 에서 이미 pipet_rl 이름)
  Loss/surrogate -> train/a_loss,  Loss/value -> train/c_loss,  Loss/learning_rate -> train/lr
  Policy/mean_std -> train/action_std,  Loss/latent (RMA 2 단계) -> train/adapt_loss
  Perf/total_fps -> time/fps,  + time/iter, time/env_steps, time/wall_s (iter 마다)
  나머지 (Episode/* 진단, Loss/entropy, Loss/behavior, Perf/*_time, Train/*) -> wandb 에 안 보냄

pipet_rl 에 있지만 여기 없는 것: train/kl, train/b_loss, train/value_mean, train/return_mean (rsl_rl 이 밖으로 안 줌),
task/steady_temp_c (열 모델 없음), joint_current_ma/<관절> (핵심 아님). 여기만 있는 것: task/torque_sum_nms,
task/torque_peak_nm (사용자 최종 지표), task/fail_* (종료 조건), task/hold_s.

scripts/rsl_rl/train.py 가 --logger wandb 일 때 install() 을 부른다.
"""
from __future__ import annotations

RENAME = {
    "Loss/surrogate": "train/a_loss",
    "Loss/value": "train/c_loss",
    "Loss/learning_rate": "train/lr",
    "Policy/mean_std": "train/action_std",
    "Loss/latent": "train/adapt_loss",
    "Perf/total_fps": "time/fps",
}
KEEP_PREFIX = ("task/", "reward/", "train/", "time/")
_installed = False


def wandb_tag(tag: str) -> str | None:
    """rsl_rl 태그 -> wandb 이름. None 이면 wandb 에 안 보낸다."""
    t = RENAME.get(tag, tag)
    return t if t.startswith(KEEP_PREFIX) else None


def install() -> None:
    """rsl_rl 의 WandbSummaryWriter·Logger 를 고친다 (프로세스에 한 번)."""
    global _installed
    if _installed:
        return
    _installed = True
    import wandb
    from torch.utils.tensorboard import SummaryWriter
    from rsl_rl.utils import logger as rl_logger
    from rsl_rl.utils.wandb_utils import WandbSummaryWriter

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        SummaryWriter.add_scalar(self, tag, scalar_value, global_step=global_step, walltime=walltime, new_style=new_style)
        t = wandb_tag(tag)
        if t is not None:
            wandb.log({t: scalar_value}, step=global_step)

    WandbSummaryWriter.add_scalar = add_scalar

    orig_init = WandbSummaryWriter.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        # x 축 = 누적 env step (pipet_rl 의 agent_steps 와 같은 뜻: 정책 step x env 수)
        wandb.define_metric("time/env_steps")
        for p in ("task/*", "reward/*", "train/*", "time/iter", "time/wall_s", "time/fps"):
            wandb.define_metric(p, step_metric="time/env_steps")

    WandbSummaryWriter.__init__ = init

    orig_log = rl_logger.Logger.log

    def log(self, it, *a, **k):
        orig_log(self, it, *a, **k)
        if getattr(self, "logger_type", None) == "wandb" and self.writer is not None:
            wandb.log({"time/iter": it, "time/env_steps": self.tot_timesteps, "time/wall_s": self.tot_time}, step=it)

    rl_logger.Logger.log = log
