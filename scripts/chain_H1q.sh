#!/bin/bash
# 2026-12-02 H1q (짧은 π1) 용 복사본: 평가에도 $X (정답·저장본) 를 준다, 실기 묶음 단계 없음
# EX = 평가·영상에만 붙는 인자 (2026-12-02 H1q2: 학습은 시작 상태 풀, 평가는 들기 끝만)
# O2 (3지만 학습) teacher -> student -> 평가 -> 실기 묶음을 한 번에 (2026-11-26 밤, 사용자: 밤새 돌릴 것).
#   T_RUN=O2_teacher_rma_three_delayfs S_RUN=O2_student_rma_three_delayfs X="env.dr_obs_delay=1" \
#     nohup setsid bash scripts/chain_O2.sh > logs/chain_O2_delayfs.log 2>&1 &
# X = teacher·student·평가에 같이 주는 env 인자 (예: env.dr_obs_delay=1), TX = teacher 에만 (예: agent.seed=7)
# 순서: teacher (T_ITERS 회, 3072 env) -> best.pt (학습 중 평가 기준, track_best.py) -> student (S_ITERS 회, 2048 env)
#       -> student best 1024 env 평가 (지연 0, 지연 0–1) -> 재생 영상 + policy.pt -> deploy/bundles/<BUNDLE> + sim 대조
# Kit 이 시작하다 멈추는 일 (2026-11-25 밤 한 번, 30 분 동안 학습 1 회도 안 감) -> 20 분 안에 학습이 안 시작되면 그 train.py 를 끈다 (run_T3.sh 가 다시 시작)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 WANDB_USERNAME=${WANDB_USERNAME:-car991231-wonik-robotics}
TASK=${TASK:-Pipet-Grasp3Press-O2-Direct-v0}          # H1: TASK=Pipet-Grasp3Press-H1Hold-Direct-v0 (또는 H1Reach)
G=logs/rsl_rl/grasp3_press
SMALL="env.dr_pos_xy_m=0.005 env.dr_pos_z_m=0.003 env.dr_yaw_deg=5 env.dr_btn_k=[0.7,1.4] env.dr_hand_kp=[0.9,1.1] env.dr_current=[0.9,1.1]"
: "${T_RUN:?}" "${S_RUN:?}"; BUNDLE=${BUNDLE:-$S_RUN}
watchdog() {   # watchdog <RUN>: run_T3 가 도는 동안, 20 분 넘게 학습이 시작 안 된 train.py 를 끈다
  local run=$1
  for i in $(seq 1 150); do                                       # 최대 150 분 지켜봄 (재시도 포함)
    sleep 60
    grep -aq "Learning iteration" logs/train_$run.log 2>/dev/null && return 0
    for p in $(pgrep -f "[r]un_name $run --"); do
      [ "$(ps -o etimes= -p $p | tr -d ' ')" -gt 1200 ] 2>/dev/null && { echo "$(date +%H:%M) $run 시작 멈춤 -> kill $p"; kill $p; }
    done
  done
}
run() {   # run <확인 문구> <log> <스크립트> <인자...>: Kit 이 시작하다 죽으면 다시 (3 번)
  local ok="$1" log="$2"; shift 2
  for t in 1 2 3; do timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p "$@" > "$log" 2>&1 < /dev/null; grep -aq "$ok" "$log" && return 0; sleep 10; done; return 1
}
set -f
if [ -n "$T_SKIP" ]; then   # T_SKIP=<teacher run 폴더 이름>:<checkpoint> 면 teacher 를 건너뛰고 그 checkpoint 에서 student 만 (2026-11-27)
  T=$PWD/$G/${T_SKIP%%:*}; TCK=${T_SKIP#*:}
  echo "$(date +%H:%M) teacher 건너뜀: $T $TCK"
else
  echo "$(date +%H:%M) teacher $T_RUN 시작 (X=$X TX=$TX)"
  watchdog $T_RUN &
  TASK=$TASK RUN=$T_RUN ITERS=${T_ITERS:-1000} NUM_ENVS=${T_ENVS:-3072} \
    EXTRA="--eval_interval 100 --eval_video agent.num_steps_per_env=32 agent.algorithm.gamma=0.995 $X $TX" bash scripts/run_T3.sh || { echo "teacher 시작 실패"; exit 1; }
  set +f; T=$(ls -d $PWD/$G/*_$T_RUN | tail -1); set -f
  python3 scripts/track_best.py --log logs/train_$T_RUN.log --run $T | tail -1
  echo "$(date +%H:%M) teacher 끝. best: $(tr '\n' ' ' < $T/best.json)"
  TCK=best.pt
fi
watchdog $S_RUN &
TASK=$TASK RUN=$S_RUN AGENT=rsl_rl_rma_adapt_cfg_entry_point ITERS=${S_ITERS:-300} NUM_ENVS=2048 \
  EXTRA="--eval_interval 100 --eval_video --load_run $(basename $T) --checkpoint $TCK $X" bash scripts/run_T3.sh || { echo "student 시작 실패"; exit 1; }
set +f; S=$(ls -d $PWD/$G/*_$S_RUN | tail -1); set -f
python3 scripts/track_best.py --log logs/train_$S_RUN.log --run $S | tail -1
echo "$(date +%H:%M) student 끝. best: $(tr '\n' ' ' < $S/best.json)"
A="--task $TASK --agent rsl_rl_rma_adapt_cfg_entry_point --headless --checkpoint $S/best.pt"
for d in 0 1; do
  run "==== 평가" logs/eval_${S_RUN}_best_delay$d.log scripts/rsl_rl/eval_policy.py $A --num_envs 1024 $SMALL $X $EX env.dr_obs_delay=$d
  cp $S/eval_1024.npz $S/eval_1024_best_delay$d.npz 2>/dev/null
  echo "== 지연 $d"; grep -aE "^== 지표|^성공 |^dr_delay" logs/eval_${S_RUN}_best_delay$d.log | cut -c1-200
done
run "\[overlay\] 영상" logs/play_${S_RUN}_best.log scripts/rsl_rl/play.py $A --num_envs 4 --video --video_length ${VLEN:-599} $SMALL $X $EX
grep -aE "\[check\]|\[bundle\]" logs/export_$BUNDLE.log | cut -c1-200
echo "$(date +%H:%M) 끝"
