#!/bin/bash
# 마지막 sprint 밤 체인 (2026-12-08, docs/plan_sprint3_1208.md 3 절 1 단계). 돌고 있는 동안 이 파일은 고치지 않는다 (고칠 때는 복사본).
#   nohup setsid bash scripts/chain_p4.sh > logs/p4/chain_p4.log 2>&1 &
# 0) 2nd sprint 체인 (chain_sprint2.sh) 이 끝나 GPU 가 빌 때까지 기다린다
# 1) π4 teacher (Pipet-Grasp4Press-P4-Direct-v0: 4지 16 관절, 엄지 = 규칙 누르기) 2 개를 같이: S1 보수적 촉각 ∥ S0 촉각 없음 (대조군)
#    DEADLINE (기본 08:30) 까지 못 끝나면 학습을 멈추고 마지막 저장 checkpoint 로 평가한다 (save_interval 50)
# 2) 평가 (결정적, 1024 env = 에피소드 1024): S1, S0, 그리고 기준 = 같은 시작 상태에서 행동 0 (= 지금 실기 규칙: 검지 펴고 3지 + 규칙 엄지)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
ITERS=${ITERS:-700}; NE=${NE:-2048}; DEADLINE=${DEADLINE:-08:30}
T=Pipet-Grasp4Press-P4-Direct-v0
L=logs/p4
dir_of() { ls -d logs/rsl_rl/grasp3_press/*_$1 2>/dev/null | tail -1; }

if [ -z "$NOWAIT" ]; then
  echo "$(date +%H:%M) 2nd sprint 체인 끝 기다림"
  while pgrep -f chain_sprint2.sh >/dev/null; do sleep 60; done
fi
END=$(date -d "$DEADLINE" +%s); [ "$END" -lt "$(date +%s)" ] && END=$(date -d "tomorrow $DEADLINE" +%s)
echo "$(date +%H:%M) 체인 시작: P4_S1 ∥ P4_S0 ($ITERS 회, env $NE, 마감 $DEADLINE)"

train() {   # $1 run 이름, $2 hydra 덧붙임
  local LOG=$L/train_$1.log
  for t in 1 2 3; do
    local LEFT=$(( END - $(date +%s) ))
    timeout -s INT $LEFT ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
      --max_iterations $ITERS --run_name $1 --logger tensorboard agent.save_interval=50 $2 > $LOG 2>&1 < /dev/null
    grep -aq "Learning iteration" $LOG && break
    sleep 20
  done
  grep -aq "Training time" $LOG && echo "$(date +%H:%M) $1 학습 끝" || echo "$(date +%H:%M) $1 학습이 마감 전에 못 끝남 (마지막 저장본으로 평가)"
}
evaluate() {   # $1 run 이름, $2 hydra 덧붙임, $3 태그, $4 ZERO_ACTION
  local D=$(dir_of $1); local C=$(ls -v $D/model_*.pt 2>/dev/null | tail -1)
  [ -n "$C" ] || { echo "$(date +%H:%M) $1 checkpoint 없음"; return 1; }
  for t in 1 2 3; do
    ZERO_ACTION=$4 EVAL_TAG=$3 RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
      --checkpoint $C --num_envs 1024 $2 > $L/eval_$3.log 2>&1 < /dev/null
    grep -aq "==== 평가" $L/eval_$3.log && break
    sleep 10
  done
  echo "== $3 ($C)"; grep -a "^== \|^성공\|^눌림 기준\|^딸깍 진단" $L/eval_$3.log
}

train P4_S1 "" > $L/run_P4_S1.log 2>&1 &
P1=$!
sleep 60
train P4_S0 "env.dr_tact_drop=1.0" > $L/run_P4_S0.log 2>&1 &
P0=$!
wait $P1; cat $L/run_P4_S1.log
wait $P0; cat $L/run_P4_S0.log

evaluate P4_S1 "" P4_S1 ""
evaluate P4_S0 "env.dr_tact_drop=1.0" P4_S0 ""
evaluate P4_S1 "" P4_rule 1
# 3) 영상 (촉각 패널 + 버튼 깊이·자세 오차): S1 성공·실패, 기준 (규칙) 실패
for X in "P4_S1 succ" "P4_S1 fail" "P4_S0 succ" "P4_rule fail" "P4_rule succ"; do
  set -- $X; R=$1; K=$2; [ $R = P4_rule ] && D=$(dir_of P4_S1) || D=$(dir_of $R)
  NPZ=$(ls $D/p4_traj_*_$R.npz 2>/dev/null | tail -1); [ -n "$NPZ" ] || continue
  mkdir -p $D/video
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $R --out $D/video/${R}_$K.mp4 > $L/render_${R}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장" $L/render_${R}_$K.log
done
echo "$(date +%H:%M) 체인 모두 끝"
