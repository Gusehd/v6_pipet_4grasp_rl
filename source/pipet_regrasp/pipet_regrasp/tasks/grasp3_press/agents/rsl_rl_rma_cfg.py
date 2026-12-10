"""RMA / HORA 방식 2 단계 학습 설정 (2026-11-20 사용자 결정). 모델·알고리즘은 pipet_regrasp/rl/rma.py.

env 는 asym_obs=True (기본) 여야 한다: 관측 묶음 policy (114) · priv (15) · hist (30 x 40).

1 단계 (teacher, 특권 정보 -> latent):
    isaaclab.sh -p scripts/rsl_rl/train.py --task Pipet-Grasp3Press-R2-Direct-v0 --headless \\
        --agent rsl_rl_rma_cfg_entry_point --num_envs 8192 --max_iterations 1000 --run_name T3_teacher_rma  [env.dr_... 랜덤화]
2 단계 (student, 관절 이력 -> latent. 1 단계와 같은 env 인자):
    isaaclab.sh -p scripts/rsl_rl/train.py --task Pipet-Grasp3Press-R2-Direct-v0 --headless \\
        --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 8192 --max_iterations 300 --run_name S3_student_rma \\
        --load_run T3_teacher_rma --checkpoint model_999.pt
평가·재생: eval_policy.py / play.py 에 같은 --agent 를 준다.
"""
from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl.distillation_cfg import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg

# 관측 묶음: actor = 실기에서 아는 값. critic 은 actor 와 몸통을 같이 쓰므로 같은 묶음 (HORA)
OBS_GROUPS = {"actor": ["policy"], "critic": ["policy"], "priv": ["priv"], "hist": ["hist"]}


@configclass
class RmaActorCfg(RslRlMLPModelCfg):
    class_name: str = "pipet_regrasp.rl.rma:RmaActor"
    hidden_dims: list = [512, 256, 128]          # HORA actor_mlp
    activation: str = "elu"
    obs_normalization: bool = True
    priv_hidden_dims: list = [256, 128]          # HORA priv_mlp [256, 128, 8] 의 앞 두 층
    latent_dim: int = 8


@configclass
class RmaStudentCfg(RslRlMLPModelCfg):
    """RmaStudent 는 hist_len 만 읽는다 (나머지는 설정 클래스 모양을 맞추려고 둔 값)."""
    class_name: str = "pipet_regrasp.rl.rma:RmaStudent"
    hidden_dims: list = [32]
    activation: str = "relu"
    hist_len: int = 30                           # env 의 hist 묶음 길이와 같아야 한다 (env_cfg.hist_len)


def _actor():
    return RmaActorCfg(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5))


@configclass
class RmaPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "grasp3_press"
    obs_groups = OBS_GROUPS
    actor = _actor()
    # 쓰지 않는다: critic 은 actor 몸통 위의 Linear 하나 (rma.RmaCritic). 설정 클래스가 요구해서 둔 값
    critic = RslRlMLPModelCfg(hidden_dims=[1], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="pipet_regrasp.rl.rma:RmaPPO",
        # 몸통을 같이 쓰므로 가치 손실이 정책 쪽 기울기를 덮지 않게 작게 (HORA 는 보상 x0.01 + 가치 정규화). 조정 대상
        value_loss_coef=0.1,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )


@configclass
class RegraspRmaPPORunnerCfg(RmaPPORunnerCfg):
    """재파지 teacher (2026-12-04): 8 초 에피소드, 앞 과제 H1q 와 같은 값 (32 step, gamma 0.995)."""
    num_steps_per_env = 32
    max_iterations = 1000
    experiment_name = "regrasp"

    def __post_init__(self):
        self.algorithm.gamma = 0.995


@configclass
class RmaAdaptAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "pipet_regrasp.rl.rma:RmaAdapt"
    num_learning_epochs: int = 1                 # HORA: env step 하나에 Adam 한 번
    learning_rate: float = 3.0e-4                # HORA padapt
    gradient_length: int = 1                     # 쓰지 않음 (RNN 용)
    max_grad_norm: float | None = None


@configclass
class RmaAdaptRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 300
    save_interval = 50
    experiment_name = "grasp3_press"
    obs_groups = OBS_GROUPS
    student = RmaStudentCfg()
    teacher = _actor()                           # 1 단계 actor 와 같은 모양이어야 불러진다
    algorithm = RmaAdaptAlgorithmCfg()


@configclass
class RegraspRmaAdaptRunnerCfg(RmaAdaptRunnerCfg):
    """재파지 student (2026-12-07, 2nd sprint): teacher B′ 와 같은 env (g_xy_once = 정책은 처음 받은 dx, dy 만). 관절·촉각 이력 -> latent.
        isaaclab.sh -p scripts/rsl_rl/train.py --task Pipet-Regrasp-G2All-Direct-v0 --headless --agent rsl_rl_rma_adapt_cfg_entry_point \\
            --num_envs 3072 --max_iterations 300 --run_name S1_student --load_run <B′ run 폴더> --checkpoint model_499.pt"""
    num_steps_per_env = 32
    experiment_name = "regrasp"
