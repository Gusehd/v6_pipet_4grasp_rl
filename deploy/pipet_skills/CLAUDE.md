# CLAUDE.md — pipet_skills 를 오케스트레이터에 붙이는 Claude 에게

이 폴더는 학습이 끝난 로봇 손 정책 2 개와 실행 코드다. 네 일은 **오케스트레이터의 재파지와 팁 버리기를 이것으로 바꿔 끼우는 것**이다. 정책을 다시 만들거나 고치는 일이 아니다.
성적과 한계는 `README.md` 에 있다. 먼저 읽는다.

## 순서

1. `python -m pipet_skills.selftest` 를 돌린다. `모두 통과` 가 아니면 멈추고 사용자에게 출력을 보여 준다
2. 오케스트레이터에서 `st_regrasp` 와 `st_remove_tip` 을 부르는 곳을 찾는다 (12-04 판: `wrfm/cell_ces.py` 의 `CesDriver.regrasp`, `CesDriver.eject_tip`). 판이 다르면 아래 계약과 맞는지 확인한다
3. CES 모듈 `m` 을 불러온 뒤, 움직이기 전에 한 번: `skills = PipetSkills(m, log_dir=...).install()`. 켜고 끄는 옵션 (예: `--policy`) 을 두고 기본은 꺼 둔다
4. `python -m pipet_skills.selftest --ces-dir <CES 경로>` 와 오케스트레이터 dry-run 으로 확인한다
5. **실기는 사용자가 직접 돌린다.** 로봇에 연결하는 명령을 네가 실행하지 않는다. README 의 "실기 첫 시험 순서" 를 안내한다

`m.함수` 로 부르지 않고 `from motion_sequence_vision import st_regrasp` 처럼 가져온 곳에는 `install()` 이 듣지 않는다. 그런 곳은 `skills.regrasp(hand)` / `skills.eject_tip(arm, hand, ask)` 를 직접 부르게 바꾼다.

## 계약

| | `regrasp(hand)` | `eject_tip(arm, hand, ask)` |
|---|---|---|
| 시작 | 팔 `lifting` 에 멈춤, `st_grasp` 직후 (손 목표 `grasp2`), 피펫 쥠 | 팔 `move_remove_tip`, 손 `rdy_push_button3`, 팁 낀 피펫 쥠 |
| 끝 | 팔 그대로, 손 목표 `grasp4` | 팔 `move_remove_tip`, 네 손가락은 쥔 채, 엄지는 `rdy_push_tip` |
| 시간 | 약 7.4 초 | 약 7 초 + 팔 이동 |
| 돌려주는 값 | `SkillResult(ok, reason, data)` | `{"pushes", "by", "thumb_j2_deg", "overload", "clipped", "log"}` (앞 두 개는 CES 와 같음) |
| 다음 동작 | `st_tip_turn` | `st_return_lift` |

- 마지막 결과는 `skills.last` 에도 있다 (`ok`, `reason`, `data`)
- `regrasp` 의 `ok=True` 는 **피펫을 잘 쥐었다는 뜻이 아니다.** 카메라 등으로 따로 확인하는 단계를 두거나 사용자에게 그 한계를 알린다. 임의의 압력 문턱으로 성공 판정을 만들어 넣지 않는다
- `ask(질문) -> bool`: 버튼이 덜 눌렸거나 헛돌 때만 부른다. True = 사람이 팁을 뺐다, False = 다시 누른다 (모두 3 번까지)

## 예외

| 예외 | 뜻 | 손 상태 |
|---|---|---|
| `SkillError` (시작 전) | 자세표가 학습 때와 다름, 손이 `grasp2` 가 아님 | 안 움직임 |
| `SkillError` (도중) | 루프가 느림, 누르기 3 번 실패 | 마지막 목표로 쥔 채, 300 mA |
| `hand_io.HandFault` | 손에 새 이상 비트 | 〃 |
| CES `ModbusLinkError` | 손 통신 | 모름 |

모두 예외로 올라가고, 12-04 판의 `_skill` 이 INVALID / HAND_FAULT 로 바꾼다. **도중에 멈춘 뒤 정책을 자동으로 다시 시작하지 않는다** (손이 시작 자세가 아니다). 피펫을 쥔 채이므로 사람을 부른다. 토크를 끄면 피펫이 떨어진다.

## 하지 말 것

- 20 Hz (`DT`), 대기 2 초, 전류 상한, 관측 순서, `bundle.json` 값 바꾸기. 학습과 짝이다
- `index_rule` 끄기. 끄면 검지가 피펫을 밀어 거치대에 못 넣는다 (실기 0/3, 켜면 3/3)
- 스킬이 도는 동안 팔을 움직이거나, 다른 스레드에서 손에 **쓰기**. 읽기는 괜찮다 (`hand._lock` 을 같이 쓴다)
- CES 의 `grasp2`, `rdy_push_tip` 자세를 고치고 그대로 쓰기. 다르면 `PipetSkills()` 가 거절한다. 허용 오차를 늘려서 통과시키지 말고 사용자에게 알린다
- `selftest` 의 허용 오차 늘리기

## 파일

- `skills.py` 부르는 함수, 시작 조건, 판정 / `policy_runner.py` 정책 한 step / `hand_io.py` 손 레지스터 읽고 쓰기
- `bundles/*/policy.pt` 가중치 (TorchScript, CPU), `bundles/*/bundle.json` 참조 자세·전류·시간표
- `testdata/*.npz` 12-23 실기 1 회째 센서 기록과 정답 손 목표, `manifest.json` 출처와 해시

단위: 손 관절각은 CES `HAND_POSES` 와 같은 deg, 관절 순서도 같다 (엄지 4, 검지 4, 중지 4, 약지 4, 소지 4). 정책 안쪽은 rad 이고 `rad_to_deg` 의 비율이 관절마다 다르므로 `np.degrees` 로 바꾸면 틀린다.
