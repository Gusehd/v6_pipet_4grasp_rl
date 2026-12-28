# 12-28 (월) 오후 실기 할 일

목적: 영상, 온도, 바로 떼기, 어긋난 자리, 녹화 모션을 **한 번에** 끝낸다. 예상 2 시간 20 분 (준비 빼고).
시간이 모자라면 1 → 2 → 3 → 5 → 4 → 6 순서로 챙긴다.

```bash
git pull
RG="--regrasp-bundle deploy/bundles/RGSd"
PI="--bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --index-rule"
```

## 0. 준비
- [ ] 손이 식어 있을 때 시작 (모터가 방 온도 근처)
- [ ] 팁 랙 가득 (이번에 최대 39 개), 카메라 삼각대: **새끼손가락과 엄지가 함께** 보이는 각도, 끝까지 옮기지 않는다
- [ ] 멈추기: Ctrl+C (손은 붙잡고 있다. 피펫을 받친 뒤 손을 푼다)

## 1. 빈손 온도 30 분 (손이 식어 있어야 해서 맨 먼저)
거치대에서 피펫을 빼 둔다. 팔은 안 움직인다.
```bash
python3 deploy/run_push_tip.py --empty --hold-minutes 30
```
- [ ] 시작·끝 방 온도 적기: ____ / ____ °C (모터 온도는 자동 기록)
- 보는 것: 전류를 거의 안 써도 오르나. 많이 오르면 전류를 줄이는 것만으로는 한계가 있다

## 2. 재파지: 녹화 모션 5 회 + 지금 정책 3 회 (영상)
피펫을 놓칠 수 있다. **아래를 받치고** 한다. 끝나면 피펫을 손으로 잡고 엔터.
```bash
python3 deploy/run_push_tip.py --regrasp-only --runs 5 $RG --regrasp-replay deploy/replay/rg_sim_1228.npz
python3 deploy/run_push_tip.py --regrasp-only --runs 3 $RG
```
- [ ] 회마다 메모: 잘 쥠 / 기울어짐 / 놓침
- [ ] 영상: 정책 시작 뒤 1 초, **새끼손가락이 어디에 걸리나** (피펫 / 옆 손가락)
- 보는 것: 1 초당 발열. 녹화 모션 (sim 0.04-0.05) 이 0.06-0.09 A² 면 "정책이 실기에서 다른 명령을 낸 것" 이 주원인, 0.2 근처면 손·접촉이 주원인

## 3. 바로 떼기 (전체 순서, 영상 겸용)
규칙이 누르고 있는 시간 1.9 초에서 시작해 0.3 초씩 줄인다. **3 회 모두 팁이 빠지면** 다음으로.
```bash
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 0  --release-after 1.9
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 3  --release-after 1.6
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 6  --release-after 1.3
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 9  --release-after 1.0
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 12 --release-after 0.7
```

| 누르는 시간 | 1 | 2 | 3 |
|---|---|---|---|
| 1.9 초 | | | |
| 1.6 초 | | | |
| 1.3 초 | | | |
| 1.0 초 | | | |
| 0.7 초 | | | |

- [ ] 한 번이라도 안 빠지면 멈추고 한 단계 위 값을 쓴다 → **고른 값: ____ 초**
- [ ] 규칙 영상 1 회: `python3 deploy/run_push_tip.py --eject-ces --tip-start 15`

## 4. 누르기 전 대기 0.5 초 (3 에서 고른 값과 함께)
sim 성공률: 대기 2.0 초 84.2 %, 1.0 초 85.2 %, 0.5 초 89.7 % (1024 회씩). 실기는 처음이다.
```bash
python3 deploy/run_push_tip.py --runs 3 $RG $PI --tip-start 16 --release-after 고른값 --wait 0.5
```
- [ ] 누를 때 피펫이 밀리거나 기우는지. 이상하면 `--wait 1.0`

## 5. 어긋난 자리: 규칙 10 회, 정책 10 회
팁을 같은 칸에 두 번 끼워 피펫을 밀리게 한다. 재파지는 둘 다 RGSd. 5 회씩 번갈아 한다 (온도 영향을 나누려고).
```bash
python3 deploy/run_push_tip.py --runs 5 $RG --rule --tip-start 19 --tip-inserts 2 --release-after 1.9
python3 deploy/run_push_tip.py --runs 5 $RG $PI    --tip-start 24 --tip-inserts 2 --release-after 1.9
python3 deploy/run_push_tip.py --runs 5 $RG --rule --tip-start 29 --tip-inserts 2 --release-after 1.9
python3 deploy/run_push_tip.py --runs 5 $RG $PI    --tip-start 34 --tip-inserts 2 --release-after 1.9
```
- [ ] 처음 2 회에서 화면의 "중지 끝 압력" 을 본다. 15 hPa 위면 어긋난 게 아니다 → `--tip-inserts 3`
- [ ] 덜 눌리면 거치대로 가기 전에 멈춰 묻는다. **남은 팁을 손으로 빼고** 엔터

| | 걸린 횟수 / 10 | 중지 압력 15 hPa 아래였던 횟수 | 메모 |
|---|---|---|---|
| 규칙 | | | |
| 정책 | | | |

## 6. 시간이 남으면
- [ ] 승헌님 오케스트레이터에서 우리 정책 2 개를 불러 3 회

## 끝나고
- [ ] 로그 커밋·push (`deploy/logs/push_tip_20261228_*`), 영상 파일 이름에 실험 번호
- 여기 옵션은 흉내 로봇으로만 확인했다. 각 실험의 **첫 회는 손을 정지 버튼 가까이** 두고 한다
