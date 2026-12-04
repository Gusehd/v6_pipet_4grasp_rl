"""teacher-student 증류 (2026-11-19). teacher = 특권 정보 정책 direct_v6fr (관측 132, 성공 99 %),
student = 실기에서 아는 관측만 (114, env 'policy' 그룹). DAgger 식: student 가 움직이고 teacher 가 그 상태의 정답 행동을 준다.

    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --task Pipet-Grasp3Press-Direct-v0 --headless \\
        --agent rsl_rl_distill_cfg_entry_point --num_envs 4096 --max_iterations 300 --run_name distill_v6fr \\
        --load_run T1_teacher_direct_v6fr --checkpoint model_999.pt
"""
from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
from isaaclab_rl.rsl_rl.distillation_cfg import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg


@configclass
class DistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 300
    save_interval = 50
    experiment_name = "grasp3_press"
    obs_groups = {"student": ["policy"], "teacher": ["teacher"]}
    # student: PPO actor 와 같은 크기. 행동 잡음은 작게 (std 는 증류 손실로 안 배운다)
    student = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.05),
    )
    # teacher: direct_v6fr 의 actor 와 똑같은 모양이어야 불러진다 (actor_state_dict)
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
        max_grad_norm=1.0,
        loss_type="mse",
    )
