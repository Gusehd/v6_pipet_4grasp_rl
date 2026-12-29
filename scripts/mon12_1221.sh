#!/bin/bash
# 12-21 16:10 사용자 (C 평가 후 복귀 먼저): mon11 (B 학습 중) 을 멈추고 복귀 4 s 실험 (P4Ht3cR) 을 먼저.
#  (R)  P4Ht3cR teacher: t3cs2 7999 에서 400 회 (P4Ht3c + 복귀 4 s, 성공 = 누르기 + 복귀 유지)
#  (B2) mon11 의 B (P4H_t2B) 를 마지막 저장본에서 남은 횟수만큼 이어서
#  (A+) P4Ht3c 400 회 (mon11 그대로)
#  (RS) R teacher 마지막 저장본의 student 600 회 (밤)
# 멈추는 쪽: 실행 중인 mon11 sh 는 고치지 않고 PID 로 끈다 (B 저장본은 남김)
cd /home/wr/rl_project/v6_pipet_regrasp_rl
echo "$(date '+%a %H:%M') mon12 시작"
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
G=logs/rsl_rl/grasp3_press
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -INT $1 2>/dev/null; }
M11=${M11:?mon11 PID}
kill_tree $M11; sleep 60
for p in $(pgrep -f "run_name P4H_t2B" | grep -v $$); do kill -9 $p 2>/dev/null; done
for p in $(pgrep -f "eval_watch_1216.sh" | grep -v $$); do kill -9 $p 2>/dev/null; done
sleep 10
echo "$(date '+%a %H:%M') mon11 (B) 멈춤. 남은 학습: $(pgrep -af 'train.py' | grep -v pgrep | wc -l)"
ev() { local CK=$2 tag=$1 task=$3
  for t in 1 2 3; do
    EVAL_TAG=$tag RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-$task-Direct-v0 --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $CK --num_envs 1024 > logs/p4/eval1024_$tag.log 2>&1 < /dev/null
    grep -aq "^성공" logs/p4/eval1024_$tag.log && break; sleep 20
  done
  echo "$(date '+%a %H:%M') $tag ($task 판정) 1024: $(grep -a '^성공' logs/p4/eval1024_$tag.log | cut -c1-14) $(grep -a '== 복귀' logs/p4/eval1024_$tag.log | cut -c1-120)"; }
last() { local D=$(ls -d $G/*_$1 | tail -1); ls -v $D/model_*.pt | tail -1; }
S0=2026-12-19_10-27-25_P4H_t3cs2
# (R)
T=Pipet-Grasp4Press-P4Ht3cR-Direct-v0 RUN=P4H_t3cR ITERS=400 LOAD_RUN=$S0 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t3cR_rec $(last P4H_t3cR) P4Ht3cR
# (B2)
BD=$(ls -d $G/*_P4H_t2B | tail -1); BC=$(ls -v $BD/model_*.pt | tail -1); BI=$(basename $BC .pt | sed 's/model_//')
REM=$(( 8399 - BI )); [ $REM -lt 50 ] && REM=50
echo "$(date '+%a %H:%M') B 이어서: $(basename $BD) $(basename $BC), $REM 회"
T=Pipet-Grasp4Press-P4Ht2-Direct-v0 RUN=P4H_t2B2 ITERS=$REM LOAD_RUN=$(basename $BD) CKPT=$(basename $BC) TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t2B_rec $(last P4H_t2B2) P4Ht2
# (A+)
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0 RUN=P4H_t3cA ITERS=400 LOAD_RUN=$S0 CKPT=model_7999.pt TO_H=4 bash scripts/chain_1220_teacher.sh
ev P4H_t3cA_rec $(last P4H_t3cA) P4Ht3c
# (RS)
D=$(ls -d $G/*_P4H_t3cR | tail -1); C=$(ls -v $D/model_*.pt | tail -1); CI=$(basename $C .pt | sed 's/model_//')
T=Pipet-Grasp4Press-P4Ht3cR-Direct-v0 RUN=P4H_t3cR S_RUN=P4H_t3cR${CI}_S600 NE=6144 S_ITERS=600 D=$D C=$C S_DEADLINE=$(date -d "+8 hours" +%H:%M) bash scripts/student_stage_1220.sh
echo "$(date '+%a %H:%M') mon12 끝"
