# 12-15 저녁 실기 자료 (규칙만, RealSense 정면 1 대)

절차는 `deploy/REAL_DATA_1215.md` 를 따랐고, 아래가 다르다.

- **카메라 1 대, 정면 고정 (D455 234222303034)**. 손등 쪽에서 보여 피펫 몸통·노즐은 대부분 손에 가린다 (피펫 머리만 보임). 세 방향 (thumb / palm / top) 은 못 찍음
  - 카메라에서 팁 버리는 상자까지 ~1 m (권장 55–70 cm 보다 멂)
- 기울기·엄지-버튼은 수평계 대신 **휴대폰 사진** (정면·엄지 쪽, 연직으로 세워 찍음) — 사용자가 5090 쪽에 직접 전달
- 녹화는 `.bag` 이 아니라 **`.db3`** (pyrealsense2 2.59 가 .db3 만 받음, ROS2 rosbag 형식). git 에 없음 (개당 ~700 MB) → 따로 옮김
- 4 회째는 누른 뒤 사진 `run4_front_after` 추가 (엄지는 rdy 로 돌아온 뒤, 피펫은 아직 쥔 채)

## 회 대응

| 자료 번호 | 멈춤 사진 | 녹화 (누르기 6 s 위치) | 로봇 기록 | 딸깍 (엄지 J2) | 사용자 메모 (쥔 상태 / 요약) |
|---|---|---|---|---|---|
| 1 | `run1_front` 20:16 | `run1_push_front` 3.2–9.1 s | `robot_logs/push_tip_20261215_201426/loop_01.csv` | O 62.3° | 잘쥠 / 거의 그대로, 변화 거의 제로 |
| 2 | `run2_front` 20:25 | `run2_push_front` 1.8–7.8 s | `robot_logs/push_tip_20261215_202435/loop_01.csv` | O 62.9° | 1 회차와 아주 미묘하게 다름 (손 열?) / 변화 하나도 없음 |
| 3 | `run3_front` 20:28 | `run3_push_front` 2.0–7.9 s | `robot_logs/push_tip_20261215_202435/loop_02.csv` | O 63.0° | 이전과 거의 동일 / **누를 때 피펫이 손 안으로 당겨짐 (반력)** |
| 4 | `run4_front` 20:32, `run4_front_after` 20:33 | `run4_push_front` 1.6–7.6 s | `robot_logs/push_tip_20261215_203120/loop_01.csv` | O 62.9° | 그냥 평범 |

- 모두 `run_push_tip.py --full --rule` (CES 전체 순서, 팁 랙 0–3 칸)
- loop csv `wall` 열 = `time.time()` → 녹화 json `t_start` 과 같은 시계. 사진 시각은 `intr.json` `time`
- loop csv 는 deg·mA·hPa (rad 변환 전). `sensor/` = CES 50 Hz 기록
