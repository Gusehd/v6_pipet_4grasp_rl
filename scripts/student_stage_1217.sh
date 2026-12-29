#!/bin/bash
# 12-17: student 단계만 (chain_1217_rr0c7350_S.sh 를 인자로 받게 고친 것). 환경변수 T RUN S_RUN NE S_ITERS S_DEADLINE D C 필수.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
L=logs/p4
until_s() { local e=$(date -d "$1" +%s); [ "$e" -lt "$(date +%s)" ] && e=$(date -d "tomorrow $1" +%s); echo $(( e - $(date +%s) )); }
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
S_ITERS=${S_ITERS:-300}; S_DEADLINE=${S_DEADLINE:-23:30}; : ${T:?} ${RUN:?} ${S_RUN:?} ${NE:?} ${D:?} ${C:?}
echo "$(date +%H:%M) student $S_RUN 시작 (teacher $C)"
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
