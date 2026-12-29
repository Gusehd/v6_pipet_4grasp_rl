"""보상 (2026-11-25 사용자: 환경마다 보상 설계가 다르니 꼬이지 않게 모듈로 나눠 관리).

    cfg.py     RewardsCfg — 항마다의 가중치·매개변수 이름과 뜻 (기본 0)
    terms.py   항의 계산 (env 상태 -> 항별 보상). 항을 새로 만들면 여기에 함수 하나 + cfg.py 에 가중치 하나
    press5.py  5 지 누르기 계열 설계: R1 … R7, R11
    hold3.py   3 지 계열 설계: O2, H1 (손 안 6DoF 정답값 유지)

환경 <-> 설계: env_cfg 의 설정 class 마다 `rewards: RewardsCfg = <설계>()` 한 줄. 설계는 쓰는 항을 모두 적고, 설계끼리 물려받지 않는다.
한눈에 보기·비교: `python scripts/show_rewards.py [--diff R11 O2]` (Isaac 없이 돈다).
학습 때 값 바꾸기: hydra `env.rewards.<이름>=<값>` (예: env.rewards.heat_lambda=0.2). 2026-11-24 까지의 명령에 있는 `env.w_contact3=…` 같은 이름은 `env.rewards.` 를 붙인 것과 같다.
"""
from .cfg import RewardsCfg  # noqa: F401
from .hold3 import H1bRewards, H1dRewards, H1jRewards, H1kRewards, H1lRewards, H1q2Rewards, H1qRewards, H1Rewards, H2cRewards, H2fRewards, H2Rewards, H2tRewards, H3Rewards, H3TRewards, O2Rewards, P4Rewards, PTRewards, P4RRewards, J20Rewards, P4FRewards, P4GRewards, P4GcRewards, P4HRewards, P4HbRewards, P4HcRewards, P4HdRewards, P4Hd3Rewards, P4Hd4Rewards, P4HeRewards, P4HhRewards, P4HrRewards, P4HsRewards, P4Hs6Rewards, P4Hs0Rewards, P4HtRewards, P4Ht2Rewards, P4HtnRewards, P4HtrRewards, P4HtpRewards, P4Ht0Rewards, P4Ht4iRewards, P4Ht4hRewards, P4HtRRewards, P4HtR2Rewards, P4HtR2hRewards  # noqa: F401
from .regrasp import G1Rewards, G2Rewards, Hold3Rewards, RG1Rewards, RG2Rewards  # noqa: F401
from .press5 import R1Rewards, R2Rewards, R3Rewards, R4Rewards, R5Rewards, R6Rewards, R7Rewards, R11Rewards  # noqa: F401

DESIGNS = {c().name: c for c in (R1Rewards, R2Rewards, R3Rewards, R4Rewards, R5Rewards, R6Rewards, R7Rewards, R11Rewards, O2Rewards, H1Rewards, H1bRewards, H1dRewards, H1jRewards, H1kRewards, H1lRewards, H1q2Rewards, H1qRewards, H2Rewards, H2cRewards, H2fRewards, H2tRewards, H3Rewards, H3TRewards, P4Rewards, PTRewards, P4RRewards, J20Rewards, P4FRewards, P4GRewards, P4GcRewards, P4HRewards, P4HbRewards, P4HcRewards, P4HdRewards, P4Hd3Rewards, P4Hd4Rewards, P4HeRewards, P4HhRewards, P4HrRewards, P4HsRewards, P4Hs6Rewards, P4Hs0Rewards, P4HtRewards, P4Ht2Rewards, P4HtnRewards, P4HtrRewards, P4HtpRewards, P4Ht0Rewards, P4Ht4iRewards, P4Ht4hRewards, P4HtRRewards, P4HtR2Rewards, P4HtR2hRewards, G1Rewards, G2Rewards, Hold3Rewards, RG1Rewards, RG2Rewards)}
for _n, _c in DESIGNS.items():                                           # 설계끼리 물려받지 않는다 (한 설계의 값은 그 class 안에 다 있다)
    assert _c.__bases__ == (RewardsCfg,), "보상 설계 %s 는 RewardsCfg 를 직접 물려받아야 한다" % _n
