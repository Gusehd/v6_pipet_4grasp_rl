# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Pipet-Grasp3Press-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_distill_cfg_entry_point": f"{agents.__name__}.rsl_rl_distill_cfg:DistillRunnerCfg",
        # RMA / HORA 방식 2 단계 (2026-11-20): 1 단계 teacher, 2 단계 student (adapter)
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# 보상 수정안 R2 (2026-11-20): 실패 벌점 + shaping 축소. 환경은 같고 보상 설정만 다르다 (env_cfg.Grasp3PressR2EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R2-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_distill_cfg_entry_point": f"{agents.__name__}.rsl_rl_distill_cfg:DistillRunnerCfg",
        # RMA / HORA 방식 2 단계 (2026-11-20): 1 단계 teacher, 2 단계 student (adapter)
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R2 + 딸깍 구간도 정책이 움직임 (2026-11-21, env_cfg.Grasp3PressR2PolicyClickEnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R2-PolicyClick-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR2PolicyClickEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# 보상 수정안 R3 (2026-11-21): 깊이 보상·엄지 거리 보상 크게, 딸깍 구간 실패 벌점 0, 전류 상한 없음 (env_cfg.Grasp3PressR3EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R3-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R4 (2026-11-21): R3 + 딸깍 구간 전에 누르면 벌점 (env_cfg.Grasp3PressR4EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R4-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R5 (2026-11-21): R4 + 딸깍 구간 밀림 벌점·조건 충족 보상·3지 접촉 0.1 (env_cfg.Grasp3PressR5EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R5-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R6 (2026-11-21): R5 + 행동 변화율 벌점·행동 저역 통과·전류 상한 (env_cfg.Grasp3PressR6EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R6-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R7 (2026-11-22): R6 (T11 값) + 행동 2 차 차분 벌점·유지 구간 관절 속도 벌점 (env_cfg.Grasp3PressR7EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R7-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR7EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R8 (2026-11-23): R7 + 위에서 내려와 접근 (t_approach_s 1.5), 거치대 cup (env_cfg.Grasp3PressR8EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R8-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR8EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
# R9 (2026-11-23): R9 + 단계를 나눈 쥐기 (엄지·검지로 들기 -> 감싸 쥐기 -> 엄지 옮겨 누르기), 거치대 back (env_cfg.Grasp3PressR9EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R9-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR9EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# R10 (2026-11-23): 기준 동작 = 실물 demo_1 손동작 순서 그대로 (env_cfg.Grasp3PressR10EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R10-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR10EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# R11 (2026-11-24): R10 + 촉각 18 개 + 빨리 감기 행동 + 성공 즉시 종료 (env_cfg.Grasp3PressR11EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R11-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR11EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# R12 (2026-11-24): R11 + 정책은 들기가 끝난 뒤부터 (접근·쥐기·들기는 규칙 기반 그대로) (env_cfg.Grasp3PressR12EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R12-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR12EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# R13 (2026-11-24): R11 + 피펫 형상 랜덤화 (헤드 형상, 캡 길이·폭이 다른 변형 8 개) (env_cfg.Grasp3PressR13EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R13-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR13EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# R14 (2026-11-24): R11 + 기준 동작에 '넘겨 밀기' (wait_arrive push_deg) 와 그 뒤 대기 (env_cfg.Grasp3PressR14EnvCfg)
gym.register(
    id="Pipet-Grasp3Press-R14-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressR14EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# O2 (2026-11-25): 3지 (중지·약지·소지) 만 학습, 엄지·검지는 규칙 기반 동작 그대로 (env_cfg.Grasp3PressO2EnvCfg). 행동 12, 관측 111
gym.register(
    id="Pipet-Grasp3Press-O2-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressO2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H1 (2026-11-26): 손 안 피펫 6DoF 를 정답값에 붙잡는 3지 정책 (행동 12, 관측 111 = O2 와 같음). Hold = R14 순서 + 버티기, Reach = 들자마자 3지가 정답까지
gym.register(
    id="Pipet-Grasp3Press-H1Hold-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1HoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
gym.register(   # H1s (2026-11-30): 스캔 피펫 정답 (env_cfg H1S_TARGET_*)
    id="Pipet-Grasp3Press-H1sHold-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1sHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
gym.register(
    id="Pipet-Grasp3Press-H1Reach-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1ReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H1HoldVar (2026-11-27): H1-hold + 엄지·검지 동작 다양화 (오프셋 ± 12°, 누르기 속도 0.6-1.5 배, 기다리는 동안 꼼지락)
gym.register(
    id="Pipet-Grasp3Press-H1HoldVar-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1HoldVarEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H2 (2026-11-27, 3rd sprint): 고정 π3 (3지) + 엄지·검지 누르기 정책 π2 (행동 8). 시작 상태 = scripts/h2_snapshots.py
gym.register(
    id="Pipet-Grasp3Press-H2-Direct-v0",
    entry_point=f"{__name__}.env_h2:Grasp3PressH2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H2c-Direct-v0",
    entry_point=f"{__name__}.env_h2:Grasp3PressH2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH2cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H2t (2026-12-01): π2 엄지로 누르기
gym.register(
    id="Pipet-Grasp3Press-H2t-Direct-v0",
    entry_point=f"{__name__}.env_h2:Grasp3PressH2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH2tEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H1b (2026-11-27): H1-hold + 3지 토크 분산 벌점 (π3-1)
gym.register(
    id="Pipet-Grasp3Press-H1bHold-Direct-v0",
    entry_point=f"{__name__}.env:Grasp3PressEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1bHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H1c (2026-11-27 밤): H1b + 누르기 구간 엄지·검지를 규칙 / 멈춤 / 고정 π2 로 섞음 (π3-1 을 π2 와 번갈아)
gym.register(
    id="Pipet-Grasp3Press-H1cHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1cHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1gHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1gHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1jHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1jHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1kHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1kHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1dHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1dHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


# 2026-11-29 밤: H2f (π2, 6DoF 점수 + 촉각 랜덤화), H1l (π3, 약지 항 + 촉각 랜덤화)
gym.register(
    id="Pipet-Grasp3Press-H2f-Direct-v0",
    entry_point=f"{__name__}.env_h2:Grasp3PressH2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH2fEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)
gym.register(
    id="Pipet-Grasp3Press-H1lHold-Direct-v0",
    entry_point=f"{__name__}.env_h1c:Grasp3PressH1cEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1lHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H3 (2026-11-30 밤): 새 π3 버티기 — π1 끝 상태에서 시작, 엄지 누르기 + 피펫 힘·토크 외란 (env_h3.py)
gym.register(
    id="Pipet-Grasp3Press-H3-Direct-v0",
    entry_point=f"{__name__}.env_h3:Grasp3PressH3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# H3T (2026-12-03): H3 + 3지 토크 제곱 벌점 (토크 줄이기 전·후 비교)
gym.register(
    id="Pipet-Grasp3Press-H3T-Direct-v0",
    entry_point=f"{__name__}.env_h3:Grasp3PressH3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH3TEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1q-Direct-v0",
    entry_point=f"{__name__}.env_h1q:Grasp3PressH1qEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1qEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1q2-Direct-v0",
    entry_point=f"{__name__}.env_h1q:Grasp3PressH1qEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1q2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1q3-Direct-v0",
    entry_point=f"{__name__}.env_h1q:Grasp3PressH1qEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1q3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp3Press-H1q4-Direct-v0",
    entry_point=f"{__name__}.env_h1q:Grasp3PressH1qEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp3PressH1q4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

for _id, _cfg in (("Pipet-Regrasp-G1-Direct-v0", "RegraspEnvCfg"), ("Pipet-Regrasp-G1All-Direct-v0", "RegraspAllEnvCfg"),
                   ("Pipet-Regrasp-G2All-Direct-v0", "RegraspAllConsEnvCfg")):   # 2026-12-07: 보수적 촉각 B′   # 2026-12-04 재파지: 3지 / 손 전체
    gym.register(
        id=_id,
        entry_point=f"{__name__}.env_regrasp:RegraspEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.regrasp_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
            "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
            "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaAdaptRunnerCfg",
        },
    )

gym.register(   # 2026-12-07: skill 2 3지 파지 유지 (외력)
    id="Pipet-Hold3-S1-Direct-v0",
    entry_point=f"{__name__}.env_hold3:Hold3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.regrasp_cfg:Hold3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
    },
)

gym.register(   # 2026-12-04: 규칙 기반 전체 동작 (집기 ~ 팁 위에서 원 그리기 ~ 올라오기), 정책 없음
    id="Pipet-Insert-Rule-Direct-v0",
    entry_point=f"{__name__}.env_insert:Grasp3PressInsertEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.regrasp_cfg:Grasp3PressInsertEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# P4 (2026-12-08, 마지막 sprint): π4 4지 파지 (검지~소지 16) + 규칙 엄지 누르기, 시작 = 규칙 동작 누르기 준비 자세 (step 564)
gym.register(
    id="Pipet-Grasp4Press-P4-Direct-v0",
    entry_point=f"{__name__}.env_h3:Grasp3PressH3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# πT (2026-12-08): 엄지 4 관절 누르기, 4지 = env 안의 고정 π4 (P4_S1). 시작 = P4 와 같은 step 564 저장본
gym.register(
    id="Pipet-Grasp4Press-PT-Direct-v0",
    entry_point=f"{__name__}.env_pt:Grasp4PressPTEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressPTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# P4R (2026-12-08): π4 재학습, 엄지 = 고정 πT
gym.register(
    id="Pipet-Grasp4Press-P4R-Direct-v0",
    entry_point=f"{__name__}.env_pt:Grasp4PressP4REnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4REnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

# J20 (2026-12-08): 엄지 + 4지 20 관절 한 정책 (대조)
gym.register(
    id="Pipet-Grasp4Press-J20-Direct-v0",
    entry_point=f"{__name__}.env_h3:Grasp3PressH3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressJ20EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4F-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4FEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4G-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4GEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(
    id="Pipet-Grasp4Press-P4Gb-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4GbEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(
    id="Pipet-Grasp4Press-P4Gc-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4GcEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(
    id="Pipet-Grasp4Press-P4GT-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4GTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(
    id="Pipet-Grasp4Press-P4H-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hb-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HbEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hc-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HcEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hc2-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hc2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HdEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd2-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hd2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd2R2S-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hd2R2SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd2R2SH-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hd2R2SHEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hrr-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HrrEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hrr0-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hrr0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hrr0T0-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hrr0T0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hrr0T0H-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hrr0T0HEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hrr0T0HC-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hrr0T0HCEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd3-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hd3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hd4-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hd4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4He-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hr-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HrEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HsEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs6-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hs6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs0-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hs0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HtEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht2-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht0-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Htr-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HtrEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Htn-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HtnEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs0R15-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hs0R15EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs0T3-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hs0T3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Hs0T3R15-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Hs0T3R15EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Htp-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4HtpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht3c-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(   # 12-22: P4Ht3c + 검지 고정 + 3지 판정 없음 (실기 반영)
    id="Pipet-Grasp4Press-P4Ht3cI-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cIEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht3c0-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3c0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(
    id="Pipet-Grasp4Press-P4Ht3cH-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cHEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(   # 12-21: P4Ht3c + 누르기 구간 검지 받침 보상 (P4Ht4iRewards)
    id="Pipet-Grasp4Press-P4Ht4i-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht4iEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(   # 12-21: P4Ht3c + 검지 catch 점 걸이 보상 (P4Ht4hRewards)
    id="Pipet-Grasp4Press-P4Ht4h-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht4hEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(   # 12-21: P4Ht3c + 복귀 4 s (다음 규칙 모션 시작 상태로, P4HtRRewards)
    id="Pipet-Grasp4Press-P4Ht3cR-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cREnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(   # 12-21 17:50: P4Ht3cR + 복귀 길잡이 세기·폭 키움 (P4HtR2Rewards)
    id="Pipet-Grasp4Press-P4Ht3cR2-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cR2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(   # 12-21 19:00: P4Ht3cR2 + 복귀 구간 전류 벌점 끔 (P4HtR2hRewards)
    id="Pipet-Grasp4Press-P4Ht3cR2h-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cR2hEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


gym.register(   # 12-21 19:30: P4Ht3cR2 + 복귀 구간 손 목표 규칙 (정책 끔)
    id="Pipet-Grasp4Press-P4Ht3cR3-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cR3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)

gym.register(   # 12-21 19:30: P4Ht3cR2 + 복귀 구간 손 목표 규칙 (정책 끔)
    id="Pipet-Grasp4Press-P4Ht3cR3T-Direct-v0",
    entry_point=f"{__name__}.env_p4f:Grasp4PressP4FEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Grasp4PressP4Ht3cR3TEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaPPORunnerCfg",
        "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RmaAdaptRunnerCfg",
    },
)


# 12-22 재파지 residual (RG): RG0 = 규칙만 (거치대부터, 시작 저장본 만들기), RG1 = 정책 5 s, RG2 = + 다음 규칙 동작 (팁 끼우기 직전까지)
for _id, _cfg, _env in (("Pipet-RG0-Direct-v0", "RG0EnvCfg", "RGRuleEnv"), ("Pipet-RG1-Direct-v0", "RG1EnvCfg", "RGEnv"), ("Pipet-RG2-Direct-v0", "RG2EnvCfg", "RGEnv")):
    gym.register(
        id=_id,
        entry_point=f"{__name__}.env_rg:{_env}",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rg_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
            "rsl_rl_rma_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaPPORunnerCfg",
            "rsl_rl_rma_adapt_cfg_entry_point": f"{agents.__name__}.rsl_rl_rma_cfg:RegraspRmaAdaptRunnerCfg",
        },
    )
