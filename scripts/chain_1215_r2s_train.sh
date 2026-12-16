#!/bin/bash
# P4H_r2s 밤 체인 (2026-12-15): chain_P4He.sh 복사. 바꾼 것 하나 = 시작 상태 분포 (격자 판정에서 sim 규칙 엄지가 이젝터를 누르는 영역: 피펫 손바닥 +z 12-16, +y 4-8 mm, 축 0-30°). 보상은 P4H_d2 그대로.
# teacher 는 짧게 (600 회): 12-15 대조군에서 teacher 를 오래 학습하면 student 가 무너짐 (6050->54.2, 6550->51.6, 8049->31.0 %).
# 예측: student 성공 > 54.2 % (P4H_d2_S), teacher-student 격차 줄어듦. 대조군 = P4H_d2_S 를 새 시작 상태에서 평가 (prep).
# 1) teacher 2) 평가+영상 3) student 300 4) 평가+영상 5) 실기 묶음 (deploy/bundles/P4H_e_S, tactile_off 판도)
# (대기 줄 뺌: 12-15 pgrep 자기 매치)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=${T:-Pipet-Grasp4Press-P4Hd2R2S-Direct-v0}; RUN=${RUN:-P4H_r2s}; S_RUN=${RUN}_S
ITERS=${ITERS:-600}; NE=${NE:-4096}; T_DEADLINE=${T_DEADLINE:-03:00}; S_ITERS=${S_ITERS:-300}; S_DEADLINE=${S_DEADLINE:-05:15}
CLI=${CLI:---resume --load_run 2026-12-12_15-03-19_P4H_d2 --checkpoint model_6050.pt}
L=logs/p4
until_s() { local e=$(date -d "$1" +%s); [ "$e" -lt "$(date +%s)" ] && e=$(date -d "tomorrow $1" +%s); echo $(( e - $(date +%s) )); }
# Isaac Sim 이 시작하다 멈추는 일 (12-09 오후 두 번, futex 대기): 10 분 안에 첫 반복이 안 나오면 끄고 다시 (최대 3 번)
kill_tree() { local p; for p in $(pgrep -P $1); do kill_tree $p; done; kill -9 $1 2>/dev/null; }
run_watch() {   # $1 로그, $2 제한 초, 나머지 = 명령
  local log=$1 to=$2; shift 2
  timeout -s INT $to "$@" > $log 2>&1 < /dev/null &
  local pid=$! i
  for i in $(seq 60); do sleep 10; grep -aq "Learning iteration" $log && break; kill -0 $pid 2>/dev/null || break; done
  grep -aq "Learning iteration" $log || { echo "$(date +%H:%M) 시작 멈춤 -> 끄고 다시"; kill_tree $pid; }
  wait $pid
}
dir_of() { ls -d logs/rsl_rl/grasp3_press/*_$1 2>/dev/null | tail -1; }

echo "$(date +%H:%M) 체인 시작: teacher $RUN ($ITERS 회, env $NE, 마감 $T_DEADLINE), student $S_RUN ($S_ITERS 회, 마감 $S_DEADLINE)"
LOG=$L/train_$RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $RUN)
  run_watch $LOG $(until_s $T_DEADLINE) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point --num_envs $NE \
    --max_iterations $ITERS --run_name $RUN --logger tensorboard agent.save_interval=50 $CLI
  grep -aq "Learning iteration" $LOG && break
  sleep 20
done
grep -aq "Training time" $LOG && echo "$(date +%H:%M) $RUN 학습 끝" || echo "$(date +%H:%M) $RUN 마감 (마지막 저장본으로)"
D=$(dir_of $RUN); C=$(ls -v $D/model_*.pt | tail -1)
for t in 1 2 3; do
  EVAL_TAG=$RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_cfg_entry_point \
    --checkpoint $C --num_envs 1024 > $L/eval_$RUN.log 2>&1 < /dev/null
  grep -aq "==== 평가" $L/eval_$RUN.log && break
  sleep 10
done
echo "== teacher $RUN ($C)"; grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_$RUN.log
NPZ=$(ls $D/p4_traj_*_$RUN.npz 2>/dev/null | tail -1)
mkdir -p $D/video
for K in succ fail; do
  [ -n "$NPZ" ] || break
  timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $RUN --out $D/video/${RUN}_$K.mp4 > $L/render_${RUN}_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_${RUN}_$K.log
done

SL=$L/train_$S_RUN.log
for t in 1 2 3; do
  rm -rf $(dir_of $S_RUN)
  run_watch $SL $(until_s $S_DEADLINE) ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/train.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs $NE \
    --max_iterations $S_ITERS --run_name $S_RUN --logger tensorboard --load_run $(basename $D) --checkpoint $(basename $C)
  grep -aq "Learning iteration" $SL && break
  sleep 20
done
grep -aq "Training time" $SL && echo "$(date +%H:%M) $S_RUN 학습 끝" || echo "$(date +%H:%M) $S_RUN 마감 (마지막 저장본으로)"
SD=$(dir_of $S_RUN); SC=$(ls -v $SD/model_*.pt 2>/dev/null | tail -1)
if [ -n "$SC" ]; then
  for t in 1 2 3; do
    EVAL_TAG=$S_RUN RECORD_POSE=1 timeout 2400 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point \
      --checkpoint $SC --num_envs 1024 > $L/eval_$S_RUN.log 2>&1 < /dev/null
    grep -aq "==== 평가" $L/eval_$S_RUN.log && break
    sleep 10
  done
  echo "== student $S_RUN ($SC)"; grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_$S_RUN.log
  NPZ=$(ls $SD/p4_traj_*_$S_RUN.npz 2>/dev/null | tail -1); mkdir -p $SD/video
  for K in succ fail; do
    [ -n "$NPZ" ] || break
    timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p4_render.py --headless --npz $NPZ --kind $K --title $S_RUN --out $SD/video/${S_RUN}_$K.mp4 > $L/render_${S_RUN}_$K.log 2>&1 < /dev/null
    grep -a "\[render\] env\|저장\|Error" $L/render_${S_RUN}_$K.log
  done
  if [ -f $SD/exported/policy.pt ]; then
    timeout 1800 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/export_deploy_bundle.py --headless --task $T --policy $SD/exported/policy.pt --out deploy/bundles/$S_RUN --check > $L/bundle_$S_RUN.log 2>&1 < /dev/null
    tail -5 $L/bundle_$S_RUN.log
    if [ -f deploy/bundles/$S_RUN/bundle.json ]; then
      mkdir -p deploy/bundles/${S_RUN}_tact0; cp deploy/bundles/$S_RUN/policy.pt deploy/bundles/${S_RUN}_tact0/
      python3 -c "import json;b=json.load(open('deploy/bundles/$S_RUN/bundle.json'));b['tactile_off']=True;b['note']='$S_RUN + 촉각 0 (sim 촉각이 실기와 달라 OOD 방지, 12-14)';json.dump(b,open('deploy/bundles/${S_RUN}_tact0/bundle.json','w'),ensure_ascii=False,indent=1)"
      echo "$(date +%H:%M) 묶음: deploy/bundles/$S_RUN, ${S_RUN}_tact0"
    fi
  fi
fi
echo "$(date +%H:%M) 체인 모두 끝"
