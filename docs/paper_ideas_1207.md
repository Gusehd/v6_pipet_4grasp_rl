# 참고 논문과 가져올 아이디어 (2026-12-07)

사용자가 준 5편을 읽고 정리했다. **다섯 편 모두 손 안 재파지 논문은 아니다** (다지 손 집기·파지 유지).
skill 2 (3지 파지 유지) 와 촉각 sim-to-real 갭에 쓸 것이 있다.
주의: 본문 HTML 이 중간에 잘려 뒷부분 (학습 세부, 실기 실험) 은 요약으로만 봤다. 가져다 쓸 때 해당 절을 다시 확인한다.

## 논문

| 논문 | 내용 | 손 / 감각 | 우리에게 |
|---|---|---|---|
| [2602.20466](https://arxiv.org/abs/2602.20466) Grasp to Act (Gupta, Mirzaee, Yuan, UIUC, RA-L 2026) | 망치질·톱질·젓기 등 충격·저항 속 공구 파지 유지. 쥐기 후보를 sim 에서 12 방향 외력 시험으로 골라, PPO 잔차 관절 보정으로 버틴다 | LEAP 16 DoF, 촉각 없음 (관절각·목표각·토크) | skill 2 와 거의 같은 문제 |
| [2504.05287](https://arxiv.org/abs/2504.05287) RobustDexGrasp (Zhang 외, ETH/HKUST, CoRL 2025) | 아무 물체나 집어 들기, 외란에 강하게. teacher 는 링크별 접촉 0/1·충격량을 알고, student 는 관절·행동 이력으로 접촉을 재구성 | Allegro + 깊이 카메라 1 대, 실기 촉각 없음 | 촉각 갭 해결법, IL→RL 섞는 student 학습. 실기 94.6 %, 2.5 N 부하에서 84 % |
| [2604.04138](https://arxiv.org/abs/2604.04138) GRIT (Park 외, IROS 2026) | 파지 분류 (taxonomy) 에 맞춘 집기. VLM 이 종류를 고르고 PPO 가 실행 | 휴머노이드 손, 점구름 + 고유감각 | 접촉 재구성 LSTM, 허용 구간 자세 벌점, 정해진 링크 밖 접촉 벌점, 곱셈형 보상 |
| [2504.18829](https://arxiv.org/abs/2504.18829) Dexonomy (Chen 외, PKU, RSS 2025) | 파지 31 종을 오프라인 합성 (RL 없음) | Shadow, 점구름 | 3지 쥐는 자세 고르기, 접촉점 힘 → Jacobian 전치로 조이기 |
| [2410.02479](https://arxiv.org/abs/2410.02479) CrossDex (Yuan 외, PKU, 2024) | 여러 손에 공통인 집기 정책 | 여러 손, 점구름 | teacher→student DAgger (이미 하고 있음), eigengrasp 행동 공간 |

## 아이디어 (넣을지 정할 것)

| # | 아이디어 | 출처 | 어디에 | 추천 |
|---|---|---|---|---|
| 1 | 방향별 외력 시험으로 평가 (방향마다 버티는 힘 한계) | Grasp to Act | skill 2 평가 | 넣음 |
| 2 | skill 2 행동 = 규칙으로 뗀 3지 자세 + 잔차 관절 보정 | Grasp to Act | skill 2 행동 | 넣음 |
| 3 | 질량·마찰·힘 계수 ±30 % 랜덤화, 실측으로 계수 보정 | Grasp to Act | skill 2 랜덤화 | 넣음 |
| 4 | 단순한 보상 (위치·자세 오차 + 실패 벌점) | Grasp to Act | skill 2 보상 | 넣음 |
| 5 | 촉각은 teacher 만, student 는 관절·토크·행동 이력에서 접촉을 재구성 (보조 손실) | RobustDexGrasp, GRIT | student (skill 1, 2) | 비교안으로 넣음 |
| 6 | student 를 teacher 가중치로 초기화, 모방 손실을 줄이며 RL 보상을 늘림 | RobustDexGrasp | student 학습 | 1차 student 결과를 보고 |
| 7 | 정해진 손가락 밖 접촉 벌점 (엄지·검지가 다시 닿으면) | GRIT, RobustDexGrasp | skill 2 보상 | 넣음 |
| 8 | 기준 자세에서 허용 구간까지는 벌점 없음 | GRIT | skill 2 보상 | 넣음 (작게) |
| 9 | 곱셈형 보상 (과제 보상 × 자세 유지 × 부드러움) | GRIT | 보상 구조 | 보류 (지금 합 방식이 잘 됨) |
| 10 | 쥐는 자세 후보를 외력 시험으로 미리 골라 둠 | Grasp to Act, Dexonomy | skill 2 시작 | 보류 (시작은 skill 1 끝 상태) |
| 11 | 접촉점 목표 힘 → Jacobian 전치로 관절 토크 (해석적 조이기) | Dexonomy | skill 2 기준선 | 보류 (비교 기준으로만) |
| 12 | eigengrasp (PCA) 행동 공간 | CrossDex | 행동 공간 | 넣지 않음 (관절 수가 적고 지금 잘 배움) |
| 13 | 모드 명령 하나로 재파지·유지를 한 정책에 | GRIT | 정책 구조 | 넣지 않음 (두 skill 로 나누기로 함) |

## 촉각 student 비교안 (5 번을 넣으면)

- 가: 지금 sim 촉각 (힘 크기 > 문턱이면 1, 위치·방향 안 봄)
- 나: 보수적 촉각 (패드 중앙 r mm 안 접촉 + 수직 힘만 1, 중앙 근처는 가끔 1 을 섞음)
- 다: 촉각은 teacher 만, student 는 관절·토크 이력에서 접촉 재구성
- 기준: 촉각 없음
