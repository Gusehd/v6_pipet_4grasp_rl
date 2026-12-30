# deploy/ — 실기 가이드

> **오케스트레이터에 붙일 때는 [`pipet_skills/`](pipet_skills/README.md) 폴더만 가져가면 된다** (재파지 + 팁 버리기 정책 가중치, 실행 코드, 검사, Claude 용 안내).

> **12-22 오후 실기: 바로 아래 "12-22 오후: 검지 고정" 부터.**

## 12-23: 재파지 정책 (`--regrasp-bundle`)

고리를 뗀 직후부터 5 초, CES `st_regrasp` (약 14 초) 를 대신한다 (고리 떼기 규칙 2.4 초 + 정책 5 초). 끝 손 목표 = 규칙 grasp4. 실기에서는 아직 안 돌려봄. `R=deploy/bundles/RGSd`
RGSd (관측 지연 0-2 step 까지 학습), sim 연결 성공 (1024 회): 지연 0 / 0.05 / 0.10 초 = 89.8 / 90.5 / 87.8 %, 놓침 등 실패 2.0 / 2.8 / 4.0 %. 끝 자세 (규칙 정답과의 차이 중앙값) 4.6 mm, 7.2°.

| 단계 | 명령 | 회 |
|---|---|---|
| 1-1 빈손 (거치대에서 피펫을 빼 둔다) | `python deploy/run_push_tip.py --regrasp-only --runs 1 --regrasp-bundle $R` | 1 |
| 1-2 피펫, 정책까지만 (끝에 손으로 잡고 엔터 -> 손을 편다) | `python deploy/run_push_tip.py --regrasp-only --runs 3 --regrasp-bundle $R` | 3 |
| 1-3 재파지 정책 + 나머지 규칙 | `python deploy/run_push_tip.py --eject-ces --tip-check --runs 3 --tip-start 0 --regrasp-bundle $R` | 3 |
| 2-1 정책 2 개 + 규칙 | `python deploy/run_push_tip.py --tip-check --runs 3 --tip-start 3 --regrasp-bundle $R --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --index-rule` | 3 |
| 2-2 정책 2 개 연속 (12-23 순서 바꿈: 정책 먼저. 팁은 1 번만 꽂음 = `--tip-check` 뺌) | `python deploy/run_push_tip.py --minutes 20 --tip-start 0 --regrasp-bundle $R --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --index-rule` | 20 분 |
| 2-3 규칙만 연속 | `python deploy/run_push_tip.py --eject-ces --minutes 20 --tip-start 0` | 20 분 |

- 앞 단계가 되어야 다음으로. 재파지 중에는 피펫 아래를 받친다. 로봇은 놓침을 모른다 -> 연속 실행은 사람이 보고 Ctrl+C (이유를 `stop_note.txt` 에 남김)
- 2-2 와 2-3 은 랙을 채우고, 시작 모터 온도를 1 °C 안으로 맞춘다
- 로그: `regrasp_NN.csv` (20 Hz), `regrasp.csv` (회별), 나머지는 예전과 같다

## 12-22 오후: 검지 고정 (`--index-rule`)

오전 결과 (docs/real_1222.md): 1 순위 버튼 5/5, 거치대 3/3 실패. 정책 검지가 관측과 무관하게 감겨 (J1 +27~32°, 전류 상한) 피펫을 옆으로 밀었다.
오프라인 재현: 실행기에 센서 없이 120 step 돌려도 검지 J1 +24° (= 열린 궤적). `--index-rule` 이면 0°.

| 순서 | 명령 | 횟수 | 볼 것 |
|---|---|---|---|
| 1 | `$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --index-rule --runs 3` | 3 | 버튼, **거치대**, 피펫 돌아감 |
| 2 (1 이 거치대 실패면) | 같은 묶음, `--index-rule` 없이 1 회 | 1 | 오전과 같은지 (대조) |

- `--index-rule`: 검지 4 관절은 정책 행동을 무시하고 rdy_push_tip 그대로 (sim 은 env INDEX_RULE=1). 나머지 (엄지 규칙 push_tip + 보정, 중지·약지·소지 residual) 는 그대로
- sim (1024 결정적): 성공 95.2 → **84.2 %** (버튼 10 mm 도달 95.6 → 87.2 %), 누르는 동안 밀림 7.9 → 7.7 mm. sim 에서는 검지가 누르기를 ~10 %p 돕는다
- 실기 예측: 검지 전류 합 ~520 → ~60 mA, 누르고 나서 피펫 돌아감 없음 → 거치대 규칙처럼 걸림. 버튼은 규칙도 검지 없이 누르므로 크게 안 떨어질 것 (추측)
- 검지를 고정해도 거치대 실패면 원인은 검지가 아니라 3지 (소지 J2 −14° 펴짐) 쪽
- 실행기: `runs.csv`·`place.csv` 에 `bundle` 열, 로그 폴더에 `args.txt` (실행 명령). 모드 이름 앞에 `idxrule_`
- 회마다 메모: 버튼 O/X | 거치대 O/X | 피펫 돌아감 있음/없음 | 기타

> **12-22 (화) 실기: 바로 아래 "12-22 오늘 할 것" 을 먼저, 명령·시간표·멈추는 기준은 그 아래 "2026-12-21 실기 세트" 그대로.**

## 12-22 오늘 할 것 (묶음·실행기는 12-21 과 같음, 순서·메모만 바꿈)

오늘 묻는 것: **정책으로 누른 뒤 다음 규칙 (st_return_lift → st_place) 으로 피펫이 거치대에 들어가나** (모듈이 이어지나), **실기에서 약지가 피펫에 닿나**.
실행기가 6 초 루프 뒤 move_remove_tip → st_return_lift → st_place 까지 자동으로 하므로 회마다 넣기도 저절로 시험된다.

| 순서 | 명령 | 횟수 |
|---|---|---|
| 1 | `$P deploy/run_push_tip.py --rule --runs 2` | 2 (기준: 규칙도 넣기가 되나) |
| 2 | `$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --empty` | 1 (빈손 안전) |
| 3 | `$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --runs 5` | 5 (1 순위) |
| 4 | `$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_tp7649_S600_tact0 --runs 3` | 3 (2지 대조, 꼭) |
| 5 | `$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S1200_tact0 --runs 3` | 3 (시간 남으면) |

영상은 안 찍어도 된다. **회마다 한 줄 메모** (실행기가 끝에 묻는다), 규칙 회차도 똑같이:

```
딸깍 O/X | 넣기 O/걸림/빠짐 | 약지 닿음/안닿음/모름 | 대기중 피펫 그대로/조금/많이 | 기타
예: 딸깍O 넣기O 약지닿음 대기 그대로
```

- 넣기 실패면 한 단어 더 (예: 피펫 기울어서 / 손가락에 걸려서 / 위치가 옆으로)
- 약지: 누르는 동안 손바닥 쪽에서 한 번 보면 됨. sim 은 1 순위 91 %, 규칙 0 %, tp 11 %
- 대기 중 피펫: sim 은 정책이 대기 2 s 동안 피펫을 크게 옮김 (규칙 0.7 mm). 실기도 그런지
- 전류·관절각은 자동 기록. 끝나면 `git add -f deploy/logs/push_tip_*` 로 올리기

결과에 따른 다음 수 (sim 근거: docs/night_1222.md):
- 정책 뒤에도 넣기 OK → 6 초 정책으로 시퀀스가 이어짐. 복귀 학습 보류
- 규칙은 넣기 OK, 정책은 실패, 실기 약지 안 닿음 → 3지 판정을 2지로 완화해 다시 학습 (A안)
- 정책 실패, 약지 닿음 → 실행기를 "6 초 뒤 손 전체를 rdy_push_tip 으로 선형 이동" 으로 바꿔 다시 시험 (동료 방식)


## 2026-12-21 실기 세트 (P4Ht3c: 중지·약지·소지 3지로 쥐고 엄지로 누르기)

실기 가이드 (정책 의미·sim 지표 비교·보상·볼 것): https://claude.ai/artifact/Aio4ExBsFwgBD4uhJheCVq · 실기 전 보고 (주말 흐름): https://claude.ai/artifact/Uvpvapsjmoagk4dWChdppR

### 0. 노트북 준비

```bash
git fetch origin && git checkout real-test-1215 && git pull
P=<ros python>      # 12-16 과 같은 실기 python (torch 필요. 손 IP·CES 경로는 run_push_tip.py 기본값 그대로)
$P deploy/run_push_tip.py --dry-run --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0   # 하드웨어 없이 묶음이 열리는지 (CES_2027 이 있는 노트북에서. 학습 서버에는 CES 가 없어 여기서는 못 돌림)
```

`policy_runner.py` / `run_push_tip.py` 는 12-18 커밋 (엄지 기준 시행마다 리셋) 그대로다. 묶음 구조 (bundle.json 키) 도 12-18 의 `P4H_t2f7600_S_tact0` 와 같다 (다른 것은 task·rewards·note·가중치뿐).

### 1. 무엇을 올리나 (순서대로)

| 순서 | 묶음 | sim (결정적 1024, P4Ht3c 판정) | 횟수 | 왜 |
|---|---|---|---|---|
| 0 | 규칙 `--rule` | 0 % (버튼 10 mm 도달 93.9 %) | **2 회** | 같은 날 규칙 전류·밀림을 재야 공정한 비교. 규칙은 약지가 피펫에 안 닿아서 3지 판정으로 0 % |
| 1 | `bundles/P4H_t3cs27999_S600s2_tact0` | **95.2 %** | 빈손 1 → 피펫 **5 회** | 1 순위. 영상 확인함 (3지 접촉, 엄지 ~6 N) |
| 2 | `bundles/P4H_t3cs27999_S1200_tact0` | 95.4 % | 피펫 **3 회** | 같은 teacher, student 를 2 배 학습. 1 순위와 차이는 잡음 수준 (±0.7 %p). 실기에서 student 차이를 본다 |
| 3 | `bundles/P4H_tp7649_S600_tact0` | 95.4 % | 피펫 **2–3 회 (가능하면 꼭)** | 중지·소지 **2지** 파지 (약지 접촉 11 %, 3지 판정으로 다시 세면 약 28 %). "3지 접촉이 실기에서 정말 필요한가" 의 대조군 |
| 예비 | `bundles/P4H_t3cs27999_S600_tact0` | 94.8 % | — | 1 순위와 같은 teacher, student seed 만 다름. 1 이 이상하면 대신 |

- 모두 `_tact0` (촉각 입력 0) 판이다. sim 촉각이 실기와 달라서 정책은 촉각을 보지 않는다 (촉각은 기록만).
- 모든 묶음은 sim 과 120 step 대조 OK (관절·손 목표 오차 ≤ 2.4e-7). 12-21 에 실행기로 다시 돌려 봄: 120 step 모두 유한, 한 step 최대 튐 2.9° (비상정지 기준 10°), 정지 손 기준 목표 변화 최대 엄지 47° (규칙 push_tip 으로 가는 몫) · 검지 18° (tp 는 27°) · 중지·약지·소지 ≤ 9°.

```bash
$P deploy/run_push_tip.py --rule --runs 2
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --empty      # 빈손 (팔 안 움직임) 먼저
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S600s2_tact0 --runs 5
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_t3cs27999_S1200_tact0 --runs 3
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_tp7649_S600_tact0 --runs 3
```

시연과 같은 시작 상태로 보고 싶으면 `--full` (팁 끼우기·흡입·분주를 거침, `--tip-start` 로 팁 랙 칸). 정책 묶음을 바꿀 때마다 `--empty` 1 회를 먼저 해도 된다.

### 2. 시간표 (세 묶음 모두 같음, 20 Hz)

앞 단계 (내려오기 · 쥐기 · 들기 · 대기) 는 규칙이 한다. 정책은 **rdy_push_tip 도착 순간부터 6 초 (120 step)** 손 20 관절을 움직인다.

| 구간 | 엄지 | 검지 | 중지·약지·소지 | 전류 상한 |
|---|---|---|---|---|
| 대기 0–2 s (40 step) | 시작 자세 + 정책 보정 ±0.15 rad | 자유: 목표 += a × 0.05 rad/step | 규칙 자세 + a × 0.3 rad | 모두 300 mA |
| 누르기 2–6 s (80 step) | 규칙 push_tip 쪽으로 step 당 ≤ 0.05 rad + 보정 ±0.15 | 같음 | 같음 | **엄지 800** / 나머지 300 mA |
| 6 s | `r.done` → 마지막 목표 유지, 다음 규칙 동작 | | | |

### 3. 회마다 볼 것 (키 태그·메모로, sim 예측과 비교)

| # | 볼 것 | sim 예측 (1 순위 / 규칙) | 왜 | 어떻게 |
|---|---|---|---|---|
| 1 | **대기 2 s 동안 손 안 피펫 이동** | 11.9 / 0.7 mm | sim 의 가장 큰 차이. 실기도 크면 팁 위치가 바뀌어 다음 단계가 어려워진다 | 측면 영상, 피펫 머리 테이프 선 |
| 2 | **누르는 동안 약지가 피펫에 닿나** | 91 / 0 % (tp 는 11 %) | 1 순위가 규칙과 다른 핵심. 실기에서 안 닿으면 3지 판정이 sim 접촉 모델에만 맞춘 것 | 손바닥 쪽 사진·영상, 촉각 약지 채널 |
| 3 | 딸깍 (팁 빠짐) · 놓침 | 95 % / 놓침 0.3 % | 성공 자체 | `k` / `d` 태그 |
| 4 | 관절별 전류 | 약지 J1 56 / 144 mA, 4지 합 667 / 644 mA | "뜨거운 관절은 줄고 총량은 같다" 가 실기에서도 맞나 | 자동 기록 (loop csv) |
| 5 | 손가락 떨림·소리 | 토크 변화 규칙의 ×2 | 변화율 벌점이 없다. 떨리면 다음 학습에 넣는다 | `v` 태그, 측면 영상 |
| 6 | 미리 조이기 | 누르기 0.2 s 전 4지 힘 +1~2 N | 연구 아이디어 (누를 때만 꽉) 의 실기 증거 | 자동 기록 |
| 7 | 검지가 피펫에 닿나 | 닿음 59 %, ~0.9 N | 검지는 자유인데 걸이 (catch) 자리에는 안 간다 (sim 0 %). 오늘 학습 중인 C (검지 걸기) 와 비교 | 사진·영상 |
| 8 | rdy_push_tip 시작 자세 | sim 실패 = 피펫이 손 안에서 ~25 mm 어긋난 시작 | 실패하면 어긋남 탓인지 정책 탓인지 가른다 | 도착 때 엄지 쪽 사진 1 장 |

### 4. 멈추는 기준 (비상 정지, 전과 같음)

- 한 step 에 목표가 10° 넘게 튐 (`--max-step-deg` 기본) / 손가락 떨림 / 꽉 쥐어 들어감
- 전류가 상한 (엄지 800, 나머지 300 mA) 을 넘음
- 피펫이 미끄러져 나가기 시작하거나 엄지가 피펫 몸통을 세게 미는 소리
- 빈손 시험에서 이상하면 피펫 시험으로 넘어가지 않는다

### 5. 남겨 줄 것

1. `deploy/logs/push_tip_<시각>/` 통째로 (`runs.csv`, `tags.csv`, `loop_NN.csv`, `sensor/`). `.gitignore` 에 `logs/` 가 있어서 **`git add -f deploy/logs/push_tip_*`** 로 올리거나 압축해서 전달
2. 측면 영상 (규칙 / 1 순위 / tp 각 1 회 이상) — 대기 중 이동·약지 접촉
3. rdy_push_tip 도착 때 엄지 쪽 사진 (가능하면 손바닥 쪽도)
4. 회마다 한 줄 메모 (실행기가 끝에 묻는다)


## 2026-12-16 실기 세트 (11:00)

밤에 알아낸 것 (자세한 것은 리포트 아티팩트): 실기 손 안 피펫은 sim 옛 시작 자세보다 **자기 축으로 ~22° 돌고 ~7° 기울어** 있다 (추정).
그 자세로 만든 sim 시작 상태 (`logs/p4/snap_r2s_1215.pt`, task `P4Hd2R2S`) 에서 규칙 엄지 push_tip 은 딸깍 95 % (실기 4/4 와 맞음), 옛 시작에서는 0 %.

| 순서 | 묶음 | sim (새 시작, 외란 없음 = 실기 조건, 1024 번) | 메모 |
|---|---|---|---|
| 0 | 규칙 `--rule` **2–3 회** | 성공 289 (28.2 %), 놓침 0, 딸깍 972 | 기준선. sim 으로는 이것이 최선 |
| 1 | `bundles/P4H_d2_S_tact0` 빈손 1 → 피펫 **2–3 회** | 성공 0, 끝까지 쥠 62 % (옛 시작에서는 555 = 54.2 %) | 대조. 잘 누르면 "시작 자세가 틀렸다" 가설이 틀린 것 |
| 2 | `bundles/P4H_r2s_S_tact0` 빈손 1 → 피펫 **2–3 회** | 성공 52 (5.1 %), 끝까지 쥠 17 % | 새 시작으로 학습한 최신. 실패 대부분 놓침 |

**근거 (sim, 새 시작, 외란 없음, 결정적 1024):** 규칙 28.2 % (안 놓침 99.6 %, 누를 때 밀림 7.1 mm 로 실패) > P4H_r2s_S 5.1 % > P4H_d2_S 0.0 %. 정책 숫자는 촉각 넣은 원본 기준 (_tact0 판은 sim 에서 안 잼). 즉 **sim 숫자로 최선은 규칙**이고, 정책은 성능이 아니라 가설 판정용 → 정책마다 2–3 회로 줄여도 된다.

**두 정책의 실기 결과가 가설 판정이다:** 실기가 새 시작 상태에 가깝다면 1 (P4H_d2_S) 은 엄지가 옆으로 크게 돌며 이젝터를 못 누르고, 2 (P4H_r2s_S) 는 가끔 누른다 (예측). 반대면 시작 상태 추정이 틀린 것.

**보면 좋은 것 (회마다):** 엄지가 옆으로 (J01) 크게 도는지, 딸깍 여부, 피펫이 손 안에서 도는지·떨어지는지. 가능하면 rdy 자세와 딸깍 순간 **엄지 쪽** 사진 (손 안 피펫 축 돌림을 직접 확인).

**멈출 때:** 피펫이 미끄러져 나가기 시작하거나 엄지가 피펫 몸통을 세게 미는 소리 (전류 800 mA 상한) — 비상정지.

```bash
P=<ros python>
$P deploy/run_push_tip.py --rule --runs 2
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_d2_S_tact0 --empty      # 빈손 (팔 안 움직임)
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_d2_S_tact0 --runs 3
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_r2s_S_tact0 --empty
$P deploy/run_push_tip.py --bundle deploy/bundles/P4H_r2s_S_tact0 --runs 3
```

진행 중 (오후): `P4H_rr0` = 엄지는 규칙 push_tip + 정책 보정 ±0.15 rad, 외란 없음 (policy_runner 에 `thumb_rule_push4` 지원 추가, 옛 묶음에는 영향 없음). 묶음 ~15:30.

**사진 (가능하면):** 피펫 머리에 축과 나란한 테이프 선을 붙이고 rdy_push_tip 도착 때 엄지 쪽·위쪽에서 한 장씩 → 손 안 피펫 축 돌림 (sim 추정 ~22°) 확인. 리포트: https://claude.ai/artifact/JnYnco3gCsHyRuAzX4Zyqy


> 12-15 저녁 자료 수집 절차: `REAL_DATA_1215.md`

## 2026-12-15 실기 검사 세트 (P4H: 엄지가 직접 누르는 정책) — 먼저 읽는다

**바뀐 점 (P4G_a_S 와 다름): 정책이 엄지까지 손 20 관절을 다 움직인다. 규칙 push_tip 은 끈다.** 반환 목표·전류 20 개를 그대로 보낸다.

### 무엇을 올리나 (순서대로)

| 순서 | 묶음 | sim 성공 (결정적 1024) | 왜 |
|---|---|---|---|
| 0 | (정책 없음) 규칙 rdy_push_tip → push_tip **5 회** | — | 기준선. 누를 때 손 안 피펫 움직임을 처음으로 잰다 |
| 1 | `bundles/P4H_d2_S_tact0` 빈손 1 → 피펫 **10 회** | 54.2 % | 1 순위. 원본과 같은 정책, 촉각 입력만 0 (실기 촉각을 넣으면 목표가 1.5 rad 까지 튐) |
| 2 | `bundles/P4H_d2_S` 빈손 1 → 튀지 않으면 피펫 몇 회 | 54.2 % | 촉각을 넣었을 때와 비교 |
| — | `P4H_e_S`, `P4H_d2c_S` (+`_tact0`) | 25.7 / 31.0 % | **올리지 않는다** (teacher 를 오래 학습하면 student 가 무너짐, 비교용 보관) |
| 3 | `bundles/P4G_a_S` (아래 옛 절차) | 3.4 % (엄지 규칙) | 시간 남으면 |

### 시간표 (20 Hz, 정책이 rdy_push_tip 에서 넘겨받은 뒤)

| 시간 | 엄지 | 검지 | 중지·약지·소지 | 전류 상한 |
|---|---|---|---|---|
| 0–2 s 대기 | 정책 (목표 += a × 0.05 rad/step) | 정책 (같음) | 규칙 자세 + a × 0.3 rad | 엄지 300 / 나머지 300 mA |
| 2–6 s 딸깍 | 정책 (버튼 누름) | 정책 | 규칙 자세 + 잔차 | **엄지 800** / 나머지 300 mA |
| 6 s | `r.done` → 마지막 목표 유지하고 다음 규칙 동작 | | | |

### 붙이는 법

```python
import sys; sys.path.insert(0, "<이 레포>/deploy")
from policy_runner import PolicyRunner
from run_log import RunLog
r = PolicyRunner("<이 레포>/deploy/bundles/P4H_d2_S_tact0")
r.start_from(hand_target=r.deg_to_rad(cmd_deg_20))      # rdy_push_tip 도착 순간 손에 보낸 목표 (손 deg -> rad, F01=엄지 .. F05=소지)
log = RunLog("real_logs/1215", tag="P4H_d2_S_tact0", trial=1, note="피펫, 받침")
while not r.done:                                       # 50 ms 주기
    q, qd = r.deg_to_rad(q_deg), r.deg_to_rad(qd_deg)
    tgt, ma = r.step(q, qd, cur_ma_20, tactile_hpa_18)  # tact0 묶음은 촉각을 넣어도 내부에서 0 으로 바꿈
    log.add(q, qd, cur_ma_20, tactile_hpa_18, tgt, ma, runner=r)
    send_all(r.rad_to_deg(tgt), ma)                     # 20 개 모두 (엄지 포함), 규칙 push_tip 은 부르지 않는다
log.save(click=True, drop=False, memo="대기 중 ..., 누를 때 ...")
```

**규칙 기준선도 같은 기록으로**: 규칙 push_tip 을 돌리면서 매 50 ms `log.add(q, qd, cur, tactile, 보낸목표_rad, 보낸전류, runner=None)`, tag="rule".

### 멈추는 기준 (비상 정지)

- 한 step 에 목표가 10° 넘게 튐 / 손가락 떨림 / 꽉 쥐어 들어감
- 전류가 상한 (엄지 800, 나머지 300 mA) 을 넘음
- 빈손 시험에서 이상하면 피펫 시험으로 넘어가지 않는다

### 회마다 볼 것 (메모 → `log.save(memo=...)`)

| # | 볼 것 | 왜 |
|---|---|---|
| 1 | 대기 2 s 동안 피펫이 손 안에서 움직이나 (mm·° 어림) | sim 은 여기서 ~38 mm / 21° 다시 쥔다. 실기 파지가 단단하면 불필요한 동작 |
| 2 | 누를 때 피펫이 움직이나 | 과제의 핵심 (팁 위치가 그대로여야) |
| 3 | 딸깍 (팁 빠짐) | 성공 |
| 4 | 놓침 | |
| 5 | 떨림·튐 | 정책 출력 안정성 |

### 꼭 남겨 줄 것

1. **rdy_push_tip 에서 멈춘 채 사진: 엄지 쪽·손바닥 쪽·위** — 12-14 분석 결과 sim 과 실기의 차이는 손 관절이 아니라 **손 안 피펫 자세** (실기 엄지는 69.7° 에서 피펫에 막히고 sim 엄지는 막히지 않음). sim 을 맞추는 첫 자료
2. 측면 영상 (규칙 / 정책 각각) — 누를 때 손 안 움직임
3. `real_logs/1215/*.npz, *.json` — sim 에서 다시 돌리고 비교 (`scripts/real2sim_probe.py --real <npz>`)

---

# (옛) 2026-12-10, P4G_a_S

`policy_runner.py` = v6_core_rl (`3rd_sprint_eddie`) `pipet_rl_deploy/policy_core/policy_runner.py` 복사본 + P4G (4지 π4) 지원.
묶음은 `scripts/export_deploy_bundle.py --check` 로 만들고 sim 과 대조했다 (120 step, 관측·이력·손 목표·전류 상한 오차 1e-7 → "같다").

## 무엇을 시험하나

CES_2027 순서의 **rdy_push_tip → push_tip (엄지 누르기)** 구간에서, 검지~소지 4 손가락을 규칙 대신 정책이 움직여
**엄지가 버튼을 누르는 동안 피펫이 손 안에서 밀리지 않게** 붙잡는지 본다.

- 정책: `bundles/P4G_a_S/` (bundle.json + policy.pt, P4G_a model_5500 의 student 300 회)
- sim 결과 (결정적, 1024 개): 버티기 성공 27.5 % (외력 중 밀림 < 5 mm·5° 를 1 초), 버튼 기준 깊이 98 %, 놓침 3 %, 누르는 동안 밀림 중앙 15 mm / 8°
- sim 영상에서 밀림 대부분이 **외력 전 대기 2 초** 에 생긴다 → sim 시작 파지가 실기와 다를 수 있음. 이번 실기의 핵심 확인 사항

## 시각표 (20 Hz, 0.05 s)

| 정책 k | 시간 | 검지~소지 (16) | 엄지 (4) |
|---|---|---|---|
| 564 | 0 s | 규칙 동작으로 rdy_push_tip 도착 → `start_from` | 준비 자세 |
| 564–603 | 0–2 s | 정책, 전류 300 mA | 준비 자세 그대로 |
| 604–683 | 2–6 s | 정책, 전류 300 mA | **규칙 push_tip 800 mA (실기 스크립트가 직접)** |
| 684 | 6 s | `runner.done` → 정책 목표 그대로 유지하고 다음 규칙 동작으로 | |

## 실행: `run_push_tip.py` (2026-12-10)

CES `~/project/pipet/CES_2027/motion_sequence_vision.py` 의 손·팔·센서 기록을 가져다 쓴다 (그 파일은 고치지 않음). `hw.py` 는 v6_core_rl 실기 배포에서 복사.
손 IP 는 CES 설정 (`192.168.100.100`) 그대로. venv `~/env_pipet_deploy`.

```bash
P=~/env_pipet_deploy/bin/python
$P deploy/run_push_tip.py --dry-run      # 하드웨어 없이
$P deploy/run_push_tip.py --empty        # 빈손, 팔 안 움직임 (먼저)
$P deploy/run_push_tip.py --runs 3       # 정책: 집기 -> 팁 버리기 자리 -> 6 초 -> 내려놓기
$P deploy/run_push_tip.py --rule --runs 2
$P deploy/run_push_tip.py --full --runs 3          # 본 시험: CES 전체 순서 (팁 끼우기·흡입·분주를 거친 실제 시작 상태). --tip-start 로 팁 랙 칸
$P deploy/run_push_tip.py --full --rule --runs 2
```

- 엄지 자세 고치기 (sim2real 갭, 2026-12-10 첫 피펫 회차에서 엄지 J2 가 33° 에서 막힘): `--full --teach-thumb` → 피펫 쥔 채 (4지 = 정책 2 초 뒤 고정, `--rule` 이면 규칙) 엄지 push_tip 을 키로 고치고 `p` 로 800 mA 눌러 본 뒤 `v` 로 저장 → `deploy/real2sim/thumb_push_<시각>.json` (쥔 상태 관절각·촉각, 시도마다 결과 포함. 2차 학습의 real2sim 자료). 그 뒤 `--thumb-pose <json>` 으로 루프에 쓴다
- 루프 동안 키 한 글자로 관찰 태그 (0 그대로 / 1 조금 밀림 / 2 크게 밀림 / t 기울어짐 / k 딸깍 / h 반만 / d 놓침 / v 떨림 / m 메모 / 스페이스 표시). 사진 대신 시작 전 "쥔 상태 메모", 끝나고 한 줄 요약
- 버튼은 CES 와 같은 엄지 J2 ≥ 58° 로 자동 판정도 남긴다
- 기록 `deploy/logs/push_tip_<시각>/`: `runs.csv` (회별 요약), `tags.csv`, `loop_NN.csv` (20 Hz), `sensor/` (CES 50 Hz + 온도, events.csv 에 태그)
- dry-run (흉내 손, 촉각·전류 없음) 에서 정책은 4지를 규칙보다 최대 약 20° (검지 45°) 더 쥐었다. 빈손에서 이 정도 움직이는지 볼 것

## 붙이는 법

CES 순서를 돌리는 실기 스크립트의 rdy_push_tip 도착 지점에:

```python
import sys; sys.path.insert(0, "<이 레포>/deploy")
from policy_runner import PolicyRunner
r = PolicyRunner("<이 레포>/deploy/bundles/P4G_a_S")
r.start_from(hand_target=r.deg_to_rad(cmd_deg_20))      # 도착 순간 손에 보낸 목표 (손 deg -> rad, 관절 순서 = bundle["joints"], F01=엄지 .. F05=소지)
while not r.done:                                       # 50 ms 주기
    q, qd = r.deg_to_rad(q_deg), r.deg_to_rad(qd_deg)   # 관절각·속도
    tgt, ma = r.step(q, qd, cur_ma_20, tactile_hpa_18)  # 촉각 18 = 실기 채널 순서 (1050 hPa 넘으면 접촉)
    send_fingers(r.rad_to_deg(tgt)[4:20], ma[4:20])     # 검지~소지만 보냄
    if r.clicking: thumb_push_tip(800)                  # 엄지는 2 s 뒤부터 규칙 push_tip (기존 동작 그대로)
```

- 관절 이력은 첫 관측으로 30 step 을 채운다 (sim 은 규칙 동작의 실제 이력). 차이는 처음 1.5 s 동안만
- 한 step 계산은 CPU 로 수 ms. 50 ms 를 넘기면 로그에 남길 것

## 엄지까지 같이: `P4GPressRunner` (2026-12-10)

규칙 엄지가 버튼 윗면을 잘 못 누르던 문제 때문에, 엄지 누르기를 runner 안에 넣고 실기에서 손볼 수 있게 했다 (옛 `PressTuner` 재사용).
반환하는 목표·전류 20 개를 **그대로 손에 보내면 된다** (엄지 포함).

```python
from policy_runner import P4GPressRunner, start_console
r = P4GPressRunner("<이 레포>/deploy/bundles/P4G_a_S", mode="rule")        # 또는 mode="tune"
r.start_from(hand_target=r.deg_to_rad(cmd_deg_20))
start_console(r)                                                           # tune 모드만: 터미널 명령
while not r.done:
    tgt, ma = r.step(q_rad, qd_rad, cur_ma_20, tactile_hpa_18)
    send_all(r.rad_to_deg(tgt), ma)
```

| 모드 | 엄지 | 끝 |
|---|---|---|
| `rule` | 2 s 뒤 자동으로 push_tip 쪽으로 4.6 °/step (= 실기 0.5 s), 800 mA, 4 s 누른 뒤 준비 자세로 | 6 s (k 684) |
| `tune` | 2 s 뒤 자동 한 번 + 그 뒤 명령으로 몇 번이든. 4지는 6 s 뒤 마지막 목표로 계속 쥠 | `q` |

tune 명령 (Enter): `p` 누르기, `0 +3` 엄지 J0 오프셋 +3° (0 좌우, 1 돌림, 2 굽힘 깊이, 3 끝마디), `v 2` 속도 °/step,
`c 600` 누를 때 전류, `t 2.0` 누르는 시간, `w` 지금 엄지 자세를 '거쳐 갈 자세' 로 저장 (그 뒤 누르기 = 그 자세에서 J2 굽힘), `s` 보기, `z` 오프셋 0, `q` 끝.
시작 값은 `tune_kw={"speed_deg": 4.6, "press_ma": 800, "press_s": 1.0, "aim_path": "aim.json", "log_path": "tune.log"}`, 저장한 자세는 `aim=json.load(...)["aim_thumb_rad"]`.

- **엄지 J2 는 push_tip (75°) 이 이미 관절 한계**다. 더 깊이 누르려면 J2 대신 J0 (좌우)·J3 (끝마디)·거쳐 갈 자세로 엄지 끝이 버튼 윗면에 닿는 위치를 바꿔야 한다
- 누르는 동안 정책 관측의 엄지 (관절각·속도·전류·촉각 0-2) 는 누르기 직전 값으로 고정한다. sim 학습 때 엄지는 가만히 있고 외력이 이젝터를 눌렀기 때문 (`freeze_thumb_obs=False` 로 끔)
- 오프라인 시험 (센서 = 명령 그대로): rule 120 step, 엄지 0.5 s 에 push_tip 도착·800 mA, 4지 목표는 PolicyRunner 와 같음. tune 은 자동 1 회 + 명령 누르기 확인

## 안전

- 처음 1 회는 **피펫 없이** (빈손) 돌려 손가락 목표가 튀지 않는지 본다
- 그다음 피펫을 쥐고, 손 아래에 받침 (피펫이 떨어져도 안 깨지게)
- 비상 정지 손 가까이. 손가락이 꽉 쥐어 들어가거나 떨면 바로 정지
- 전류 상한 300 mA (4지), 800 mA (엄지) 를 넘지 않는지 로그로 확인

## 봐 줄 것 (체크리스트)

| # | 볼 것 | 어떻게 | 왜 |
|---|---|---|---|
| 1 | **대기 2 초 동안 피펫이 그대로 있나** | 옆·아래 영상. 기울어짐·미끄러짐 mm 어림 | sim 은 여기서 이미 밀림 → sim 시작 파지 오차인지 판별 |
| 2 | **누르는 동안 피펫이 밀리나** | 버튼 누를 때 피펫이 위·아래로 밀리는 양, 기울어지는 각 | 성공 기준 5 mm·5° |
| 3 | 버튼이 끝까지 눌리나 (딸깍) | 소리·이젝터 움직임 | 규칙 엄지와 4지 파지가 같이 되는지 |
| 4 | 피펫을 놓치나 | 6 초 안에 떨어짐 | |
| 5 | 손가락 움직임이 부드럽나 | 떨림·튐 (영상) | 정책 출력이 실기에서 안정적인지 |
| 6 | 규칙만 (정책 없이) 과 비교 | 같은 순서를 규칙 4지 그대로 1–2 회 | 정책이 나아졌는지의 기준 |
| 7 | 모터 온도·전류 | 끝난 뒤 손가락 모터 만져보기 / 전류 로그 | 열 제약 (다음 단계) 근거 |

가능하면 정책 3–5 회, 규칙 2 회.

## 남겨 줄 것

1. **rdy_push_tip 에서 손에 쥔 피펫 사진: 옆·앞·아래** (sim 시작 상태를 실기에 맞추는 데 가장 중요)
2. push_tip 영상 (옆에서, 정책 / 규칙 각각)
3. 실행 로그 (있으면): step 마다 관절각·목표·전류·촉각 18 (`r.last_obs` 를 저장해도 됨)
4. 체크리스트 1–7 의 눈 관찰 메모 (예: "대기 중 2 mm 아래로, 누를 때 5° 기울어짐, 딸깍 됨")
