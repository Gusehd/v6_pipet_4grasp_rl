"""RMA / HORA 방식 2 단계 학습 (2026-11-20 사용자 결정). rsl_rl 5.x 위에 모델·알고리즘 클래스만 얹는다.

출처: HORA (https://github.com/HaozhiQi/hora, hora/algo/models/models.py, hora/algo/padapt/padapt.py) 의 구조를 따름.

1 단계 (RmaPPO + RmaActor + RmaCritic): 특권 정보 e -> 인코더 MLP -> tanh -> latent z (8).
    정책 입력 = [정규화한 관측, z] -> 몸통 MLP (512-256-128, ELU) -> 행동 평균 / 가치.
    HORA 처럼 actor 와 critic 이 몸통을 같이 쓴다 (critic 은 몸통 출력 위의 Linear 하나만 따로 가진다).
2 단계 (RmaAdapt + RmaStudent): 관절 이력 (30 step x [관절각, 목표]) -> 1D conv -> tanh -> ẑ.
    ẑ 를 1 단계 z 에 MSE 로 맞춘다. 정책 (몸통·관측 정규화) 은 고정, adapter 만 학습.
    굴릴 때는 ẑ 로, 결정적 행동 (평균) 으로 움직인다. env step 하나에 Adam 한 번 (HORA 와 같음).

HORA 와 다른 점: 가치 정규화 (value_mean_std)·보상 x0.01 이 rsl_rl 에 없어, 공유 몸통에 가치 손실이 지나치게 실리지 않게
value_loss_coef 를 작게 둔다 (agents/rsl_rl_rma_cfg.py). 이력 정규화는 채널별 (HORA 는 (30, 32) 전체).

무거운 모듈 (isaaclab_physx 등) 은 여기서 import 하지 않는다 (CLAUDE.md).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO, Distillation
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups


def _cat(obs: TensorDict, groups: list[str]) -> torch.Tensor:
    return torch.cat([obs[g] for g in groups], dim=-1)


# ============================== 1 단계 ==============================
class RmaActor(MLPModel):
    """정책: [관측, tanh(인코더(특권 정보))] -> MLP -> 행동. self.mlp 의 마지막 Linear 앞까지가 critic 과 같이 쓰는 몸통."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(512, 256, 128), activation="elu",
                 obs_normalization=True, distribution_cfg=None, priv_hidden_dims=(256, 128), latent_dim=8,
                 priv_set="priv", **kwargs):
        object.__setattr__(self, "latent_dim", int(latent_dim))          # super().__init__ 안의 _get_latent_dim 이 읽는다
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg)
        self.priv_groups = list(obs_groups[priv_set])
        self.priv_dim = sum(obs[g].shape[-1] for g in self.priv_groups)
        self.priv_normalizer = EmpiricalNormalization(self.priv_dim)
        # HORA: Linear + ELU 를 마지막 층까지, 그 뒤 tanh
        self.enc = MLP(self.priv_dim, self.latent_dim, list(priv_hidden_dims), activation, last_activation=activation)

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.latent_dim

    def encode(self, obs: TensorDict) -> torch.Tensor:
        """특권 정보 -> z (teacher latent)."""
        return torch.tanh(self.enc(self.priv_normalizer(_cat(obs, self.priv_groups))))

    def policy_input(self, obs: TensorDict, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.obs_normalizer(_cat(obs, self.obs_groups)), z], dim=-1)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        return self.policy_input(obs, self.encode(obs))

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        """몸통 출력 (마지막 Linear 앞, 128). critic 이 쓴다."""
        for layer in list(self.mlp)[:-1]:                                # MLP 는 slice 가 안 된다 (생성자 모양이 다름)
            x = layer(x)
        return x

    def update_normalization(self, obs: TensorDict) -> None:
        super().update_normalization(obs)
        self.priv_normalizer.update(_cat(obs, self.priv_groups))

    def as_jit(self) -> nn.Module:
        return _RmaExport(self, _PrivLatent(self), self.priv_dim, "priv")

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _RmaExport(self, _PrivLatent(self), self.priv_dim, "priv", verbose)


class RmaCritic(nn.Module):
    """가치: actor 의 몸통 출력 위에 Linear(.., 1). 몸통은 actor 것을 그대로 쓴다 (HORA 의 공유 actor-critic).

    actor 를 하위 모듈로 등록하지 않는다 - 등록하면 PPO 가 optimizer 에 같은 매개변수를 두 번 넣는다.
    가치 손실의 기울기는 actor 의 매개변수 (optimizer 에 이미 있음) 로 흘러간다.
    """
    is_recurrent: bool = False

    def __init__(self, actor: RmaActor):
        super().__init__()
        object.__setattr__(self, "_actor", actor)
        self.value = nn.Linear(actor.mlp[-1].in_features, 1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False) -> torch.Tensor:
        a = self._actor
        return self.value(a.trunk(a.get_latent(obs)))

    def update_normalization(self, obs) -> None:                         # 정규화는 actor 가 한다
        pass

    def reset(self, dones=None, hidden_state=None) -> None:
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones=None) -> None:
        pass


class RmaPPO(PPO):
    """PPO 그대로. 모델만 RmaActor + (몸통 공유) RmaCritic 으로 만든다."""

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> "RmaPPO":
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class = resolve_callable(cfg["actor"].pop("class_name"))
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        if cfg["algorithm"].get("rnd_cfg") is not None or cfg["algorithm"].get("symmetry_cfg") is not None:
            raise ValueError("RmaPPO 는 RND / symmetry 확장을 쓰지 않는다.")
        cfg["algorithm"]["rnd_cfg"] = None
        cfg["algorithm"]["symmetry_cfg"] = None
        cfg["algorithm"].pop("share_cnn_encoders", None)
        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        critic = RmaCritic(actor).to(device)                             # cfg["critic"] 은 쓰지 않는다 (몸통 공유)
        print(f"Critic Model (몸통은 actor 와 공유): {critic}")
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        return alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])


# ============================== 2 단계 ==============================
class ProprioAdaptTConv(nn.Module):
    """HORA ProprioAdaptTConv: (N, 30, D) -> latent. 채널 변환 MLP -> 1D conv 3 층 (30 -> 11 -> 7 -> 3) -> Linear."""

    def __init__(self, in_dim: int, latent_dim: int, hist_len: int = 30):
        super().__init__()
        self.channel_transform = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.temporal_aggregation = nn.Sequential(
            nn.Conv1d(32, 32, 9, stride=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, stride=1), nn.ReLU(),
            nn.Conv1d(32, 32, 5, stride=1), nn.ReLU())
        n = ((hist_len - 9) // 2 + 1) - 4 - 4
        assert n >= 1, "이력이 너무 짧다"
        self.low_dim_proj = nn.Linear(32 * n, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_transform(x)                                    # (N, T, 32)
        x = self.temporal_aggregation(x.permute(0, 2, 1))                # (N, 32, n)
        return self.low_dim_proj(x.flatten(1))


class RmaStudent(nn.Module):
    """배포 정책: 1 단계 정책 (고정) 에 z 대신 ẑ = tanh(adapter(관절 이력)) 를 넣는다. 자기 매개변수는 adapter 뿐.

    teacher (RmaActor) 는 하위 모듈로 등록하지 않는다 (optimizer·state_dict 에 안 들어가게). checkpoint 에는
    teacher_state_dict 가 따로 저장되고, 불러올 때 teacher 에 실린다.
    """
    is_recurrent: bool = False

    def __init__(self, obs, obs_groups, teacher: RmaActor, hist_len: int = 30, hist_set: str = "hist", **kwargs):
        super().__init__()
        object.__setattr__(self, "_teacher", teacher)
        self.hist_groups = list(obs_groups[hist_set])
        self.hist_len = int(hist_len)
        total = sum(obs[g].shape[-1] for g in self.hist_groups)
        assert total % self.hist_len == 0, f"이력 관측 {total} 이 hist_len {hist_len} 의 배수가 아니다"
        self.hist_dim = total // self.hist_len
        self.hist_normalizer = EmpiricalNormalization(self.hist_dim)
        self.adapter = ProprioAdaptTConv(self.hist_dim, teacher.latent_dim, self.hist_len)

    def _hist(self, obs: TensorDict) -> torch.Tensor:
        return _cat(obs, self.hist_groups).reshape(-1, self.hist_len, self.hist_dim)

    def latent(self, obs: TensorDict) -> torch.Tensor:
        return torch.tanh(self.adapter(self.hist_normalizer(self._hist(obs))))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False) -> torch.Tensor:
        t = self._teacher
        return t.distribution.deterministic_output(t.mlp(t.policy_input(obs, self.latent(obs))))

    def update_normalization(self, obs: TensorDict) -> None:
        self.hist_normalizer.update(self._hist(obs).reshape(-1, self.hist_dim))

    def reset(self, dones=None, hidden_state=None) -> None:
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones=None) -> None:
        pass

    @property
    def output_std(self) -> torch.Tensor:                               # 로그용. 결정적 행동이라 0
        return torch.zeros(1, device=self.adapter.low_dim_proj.weight.device)

    def as_jit(self) -> nn.Module:
        return _RmaExport(self._teacher, _HistLatent(self), self.hist_len * self.hist_dim, "hist")

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _RmaExport(self._teacher, _HistLatent(self), self.hist_len * self.hist_dim, "hist", verbose)


class RmaAdapt(Distillation):
    """2 단계: ẑ = student.latent(이력) 를 z = teacher.encode(특권) 에 MSE 로 맞춘다 (HORA ProprioAdapt)."""

    def __init__(self, student, teacher, storage, num_learning_epochs=1, learning_rate=3e-4, max_grad_norm=None,
                 optimizer="adam", device="cpu", multi_gpu_cfg=None, **kwargs):
        super().__init__(student, teacher, storage, num_learning_epochs=num_learning_epochs, gradient_length=1,
                         learning_rate=learning_rate, max_grad_norm=max_grad_norm, loss_type="mse", optimizer=optimizer,
                         device=device, multi_gpu_cfg=multi_gpu_cfg)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def act(self, obs: TensorDict) -> torch.Tensor:
        self.transition.actions = self.student(obs).detach()             # ẑ 로, 결정적 행동
        self.transition.privileged_actions = self.teacher(obs).detach()  # 기록용 (z 를 쓴 행동)
        self.transition.observations = obs
        return self.transition.actions

    def update(self) -> dict[str, float]:
        self.num_updates += 1
        lat, act, cnt = 0.0, 0.0, 0
        for _ in range(self.num_learning_epochs):
            for batch in self.storage.generator():
                with torch.no_grad():
                    z = self.teacher.encode(batch.observations)
                zh = self.student.latent(batch.observations)
                loss = (zh - z).square().mean()
                self.optimizer.zero_grad()
                loss.backward()
                if self.max_grad_norm:
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():                                    # 행동이 teacher 와 얼마나 다른가 (진단)
                    act += (self.student(batch.observations) - batch.privileged_actions).square().mean().item()
                lat += loss.item()
                cnt += 1
        self.storage.clear()
        return {"latent": lat / cnt, "behavior": act / cnt}

    def train_mode(self) -> None:
        self.student.train()
        self.teacher.eval()

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> "RmaAdapt":
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        teacher_class = resolve_callable(cfg["teacher"].pop("class_name"))
        cfg["student"].pop("class_name", None)
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor"])
        cfg["algorithm"]["rnd_cfg"] = None
        cfg["algorithm"]["symmetry_cfg"] = None
        teacher = teacher_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["teacher"]).to(device)
        print(f"Teacher Model (1 단계 정책, 고정): {teacher}")
        student = RmaStudent(obs, cfg["obs_groups"], teacher, **cfg["student"]).to(device)
        print(f"Student Model (adapter 만 학습): {student}")
        storage = RolloutStorage("distillation", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        return alg_class(student, teacher, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])


# ============================== 내보내기 (JIT / ONNX) ==============================
class _PrivLatent(nn.Module):
    def __init__(self, actor: RmaActor):
        super().__init__()
        self.norm = copy.deepcopy(actor.priv_normalizer)
        self.enc = copy.deepcopy(actor.enc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.enc(self.norm(x)))


class _HistLatent(nn.Module):
    def __init__(self, student: RmaStudent):
        super().__init__()
        self.norm = copy.deepcopy(student.hist_normalizer)
        self.adapter = copy.deepcopy(student.adapter)
        self.hist_len, self.hist_dim = student.hist_len, student.hist_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.adapter(self.norm(x.reshape(-1, self.hist_len, self.hist_dim))))


class _RmaExport(nn.Module):
    """입력 하나 = [관측, 특권 정보 또는 관절 이력 (펼친 것)] 을 이어 붙인 벡터 -> 결정적 행동."""
    is_recurrent: bool = False

    def __init__(self, actor: RmaActor, latent: nn.Module, extra_dim: int, extra_name: str, verbose: bool = False):
        super().__init__()
        self.verbose = verbose
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
        self.mlp = copy.deepcopy(actor.mlp)
        self.latent = latent
        self.deterministic_output = actor.distribution.as_deterministic_output_module()
        self.obs_dim = int(actor.obs_dim)
        self.input_size = int(actor.obs_dim + extra_dim)
        self.extra_name = extra_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = self.obs_normalizer(x[:, :self.obs_dim])
        z = self.latent(x[:, self.obs_dim:])
        return self.deterministic_output(self.mlp(torch.cat([o, z], dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs_" + self.extra_name]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
