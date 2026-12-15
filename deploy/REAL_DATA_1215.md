# 12-15 저녁 실기: 재학습용 자료 모으기 (규칙만, 약 30 분)

정책은 올리지 않는다 (P4H 정책 실기는 12-16 오전, `README.md` 맨 위 절차).
목적은 오늘 밤 재학습에 쓸 **실기 손 안 피펫 자세** 와 **누를 때 피펫 움직임 기준선** 을 얻는 것.

## 왜 이 자료인가

12-14 분석 (`docs/real2sim_1214.md`): 손 관절 자세와 3지 전류는 실기와 sim 이 같다. 다른 것은 **손 안 피펫 자세** (sim 은 재생으로 만든 값).
근거: 실기 엄지는 69.7° 에서 피펫에 막히는데 sim 엄지는 그냥 지나감, 실기 촉각 11/18 닿음 대 sim 0.
±2 mm 평행이동은 놓침을 거의 안 바꿨다 → 어긋남은 그보다 크거나 **기울기·축 돌림** 쪽일 것 (추측, 이 자료로 확인).

오늘 밤 순서: 깊이 점 구름에 sim 손 (실기 관절각으로) + 피펫 메쉬를 맞춤 → 손바닥 좌표의 피펫 자세 → sim 시작 상태 새로 만듦
→ 판정 시험 (규칙 그대로, sim 놓침 ≈ 0 %, 누를 때 피펫 움직임 ≈ 오늘 녹화 값) → 통과하면 P4H 재학습 (model_6050 에서 ~600 회) → 12-16 05 시쯤 묶음.

## 준비 (5 분)

- `pip install pyrealsense2`, 이 레포 `real-test-1215` 를 pull
- RealSense 를 삼각대에 **엄지 쪽** 에서 손을 보게 둔다. 손 (손등·손가락) 과 피펫 전체 (버튼 ~ 노즐) 가 한 화면에
- `python deploy/realsense_capture.py check` → 거리가 권장 범위 (D405 15–30, D435 35–50, D455 55–70 cm) 안, 깊이 채움 90 % 이상인지. `check_color.png` 로 화면 확인
- 삼각대 자리를 바닥에 테이프로 표시 (엄지 쪽 = 기본 자리). 다른 RealSense 가 근처에서 켜져 있으면 끈다 (적외선 간섭)
- loop csv 에 **`time.time()` 열** 이 있는지 (녹화와 시각 맞춤)

## 1 회째 (~12 분): 세 방향 + 측정

1. `run_push_tip.py --full --rule --runs 1`, rdy_push_tip 에서 멈춤
2. 멈춘 채 찍기 (카메라만 옮김, 손은 그대로):
   ```
   python deploy/realsense_capture.py snap --run 1 --view thumb
   python deploy/realsense_capture.py snap --run 1 --view palm    # 손바닥 쪽: 손가락 사이로 피펫이 보이게
   python deploy/realsense_capture.py snap --run 1 --view top     # 위: 피펫 축 방향, 버튼이 보이게
   ```
   방향마다 `check` 한 번 더 하면 거리 확인이 된다 (선택)
3. 측정 2 개 (2 분, 폰 수평계 앱): **피펫 몸통 기울기** 연직에서 앞뒤 _°, 좌우 _° / **엄지 끝이 버튼 윗면 가운데에서** 어느 쪽 _ mm (떠 있으면 틈 _ mm)
   → `real_data/1215/measure.txt` 에 적는다 (12-15 실기 메모와 같이)
4. 카메라를 엄지 쪽 테이프 자리로 되돌림
5. `python deploy/realsense_capture.py rec --run 1 --sec 12` 를 먼저 켜고, "녹화 시작" 이 뜨면 재개 (push_tip → 다음 동작)

## 2·3 회째 (각 ~5 분): 엄지 쪽 고정

카메라는 엄지 쪽 그대로 (자리가 같아야 세 번의 차이 = 반복성).
1. rdy_push_tip 에서 멈춤 → `snap --run N --view thumb`
2. `rec --run N --sec 12` → 재개

## 시간이 남으면 (선택, 우선순위 순)

- 4 회째: 같은 방법, 엄지 쪽만 (반복성 표본 하나 더)
- 빈손 (피펫 없이) rdy_push_tip 에서 `snap --run 0 --view thumb` → 손만 있는 점 구름 (맞춤 때 손·피펫 나누기 쉬움)

## 주의

- 멈춰 있는 동안 손 전류·촉각도 loop csv 에 계속 남게 (멈춤 구간도 자료)
- 깊이는 반사·검은 면에서 빈다. 피펫 몸통이 비면 (`snap` 채움 낮음) 카메라를 10–20° 틀어 다시
- 녹화는 848x480 이라 12 초에 ~700 MB. 디스크 확인
- 비상 정지 손 가까이 (규칙 동작이지만 멈춤·재개가 끼어든다)

## 넘겨 줄 것 → 이 PC `~/rl_project/v6_pipet_regrasp_rl/real_data/1215/`

| 파일 | 용도 |
|---|---|
| `run*_thumb|palm|top/` (color.png, depth_mm.npy, cloud.ply, intr.json) | 손 안 피펫 자세 맞춤 (핵심) |
| `run*_push.bag` + `.json` | 누를 때 피펫 움직임 = 판정 시험 정답 |
| loop csv 를 바꾼 npz (rad, `real2sim_probe.py --real` 형식) + 원본 csv | 멈춤 순간 관절각 (손 메쉬 자세), 엄지 막힘 각도, 촉각 |
| `measure.txt` | 기울기·엄지 위치 (점 구름 맞춤 검산) |

자료가 오면 바로 시작 (자세 맞춤 ~1.5 h → 판정 시험 → 23 시쯤 학습 시작 목표).
