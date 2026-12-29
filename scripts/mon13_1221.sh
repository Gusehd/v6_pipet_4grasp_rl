#!/bin/bash
# 12-21 18:10 사용자 ("새로 했는데 1000 회에서 좋게 나오면 그게 좋은 거 아니야? 미세조정으로는 안 풀릴 것 같다"):
#  mon12 의 R (P4Ht3cR, t3cs2 7999 에서 이어서) 이 복귀를 못 배움 (복귀 0 %, 끝 자세 13.8 -> 36 mm, std 0.04, lr 2.25e-5) -> 멈춤.
#  (R2z) 5090: P4Ht3cR2 (복귀 4 s + 복귀 길잡이 폭 15·세기 1.0/0.5) 를 처음부터. 내일 아침 ~1500 회에서 계속할지 정함.
#  같은 때 Spark: R2 를 7999 에서 이어서 + std 0.2 로 되돌림 (미세조정 갈래, 비교용) - 따로 띄움.
#  B2 · A+ · 복귀 student 는 R2z 결과를 보고 다시 정함.
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon13 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -INT $1 2>/dev/null; }
M12=${M12:?mon12 PID}
kill_tree $M12; sleep 60
for p in $(pgrep -f "run_name P4H_t3cR " | grep -v $$); do kill -9 $p 2>/dev/null; done
for p in $(pgrep -f "eval_watch_1216.sh" | grep -v $$); do kill -9 $p 2>/dev/null; done
sleep 10
echo "$(date '+%a %H:%M') mon12 (R) 멈춤. 남은 학습: $(pgrep -af 'train.py' | grep -v pgrep | wc -l)"
T=Pipet-Grasp4Press-P4Ht3cR2-Direct-v0 EVAL_T=Pipet-Grasp4Press-P4Ht3cR-Direct-v0 RUN=P4H_t3cR2z ITERS=3000 TO_H=20 EW_STEP=250 bash scripts/chain_1221_teacher.sh
echo "$(date '+%a %H:%M') mon13 끝"
