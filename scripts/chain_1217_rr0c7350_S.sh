#!/bin/bash
# 12-17 09:3x: P4H_rr0c teacher 는 7350 (별도 평가 77.7 %) 이 최고, 이후 7750 39.6 % 로 무너짐 -> 체인이 마지막 (7750) 으로 만든 student 30.6 %.
# 최고 teacher (model_7350) 로 student 만 다시. chain_1215_r2s_train.sh 의 student 부분 복사.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
T=${T:-Pipet-Grasp4Press-P4Hd2R2S-Direct-v0}; RUN=${RUN:-P4H_r2s}; S_RUN=${RUN}_S
ITERS=${ITERS:-600}; NE=${NE:-4096}; T_DEADLINE=${T_DEADLINE:-03:00}; S_ITERS=${S_ITERS:-300}; S_DEADLINE=${S_DEADLINE:-05:15}
CLI=${CLI:---resume --load_run 2026-12-12_15-03-19_P4H_d2 --checkpoint model_6050.pt}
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
T=Pipet-Grasp4Press-P4Hrr0T0HC-Direct-v0; RUN=P4H_rr0c; S_RUN=P4H_rr0c7350_S; NE=6144; S_ITERS=300; S_DEADLINE=${S_DEADLINE:-13:30}
D=logs/rsl_rl/grasp3_press/2026-12-16_22-03-13_P4H_rr0c; C=$D/model_7350.pt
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
