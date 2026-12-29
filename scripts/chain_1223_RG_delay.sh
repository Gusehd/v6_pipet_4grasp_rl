#!/bin/bash
# 12-23 새벽: 관측 지연 0-2 step 랜덤화 하나만 추가. RG2a -> RG2d (선생, 300 회) -> RGSd (학생, 400 회) -> 지연 0/1/2 평가. 시간이 남으면 RGSe = RG2a 에서 학생만 지연 (원인 가르기)
# 까닭: RGSa 연결 94.0 / 지연1 78.3 / 지연2 57.1, RG2a (선생) 98.5 / 96.9 / 76.1. 실기 손은 sim 보다 1-2 step 늦게 따라간다 (추정)
# 예측: RGSd 지연0 92+, 지연1 90+, 지연2 80+
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; AD=rsl_rl_rma_adapt_cfg_entry_point; D="env.dr_obs_delay=2"
dir_of() { ls -d logs/rsl_rl/regrasp/*_$1 2>/dev/null | tail -1; }
last() { ls -v $(dir_of $1)/model_*.pt | tail -1; }
train() { local run=$1 task=$2 ag=$3 it=$4; shift 4
  for t in 1 2 3; do echo "$(date +%H:%M) $run 시작 (시도 $t, env $NE, $it 회)"
    $IS -p scripts/rsl_rl/train.py --headless --task $task --agent $ag --num_envs $NE --max_iterations $it --run_name $run --logger tensorboard agent.save_interval=50 "$@" > $L/train_$run.log 2>&1 < /dev/null
    grep -aq "Learning iteration" $L/train_$run.log && break; sleep 20; done
  grep -aq "Training time" $L/train_$run.log && echo "$(date +%H:%M) $run 학습 끝" || { echo "$(date +%H:%M) $run 중간에 멈춤"; exit 1; }; }
ev() { local tag=$1 C=$2; shift 2
  timeout 900 $IS -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --out $L/rb_$tag.npz "$@" > $L/rb_$tag.log 2>&1 < /dev/null
  echo "$(date +%H:%M) 평가 $tag: $(grep -a 'rgeval. 연결 성공' $L/rb_$tag.log | cut -c10-) | $(grep -a '정책 끝 자세' $L/rb_$tag.log | cut -c10-)"; }
ev3() { local r=$1; shift; local C=$(last $r); ev ${r}_delay0 $C --traj 64 "$@"; for d in 1 2; do ev ${r}_delay$d $C --set dr_obs_delay=$d dr_obs_delay_fixed=True "$@"; done; }
A=$(dir_of RG2a)
train RG2d Pipet-RG2-Direct-v0 rsl_rl_rma_cfg_entry_point 300 --eval_interval 100 --resume --load_run $(basename $A) --checkpoint $(basename $(last RG2a)) $D
ev3 RG2d
C=$(last RG2d)
train RGSd Pipet-RG1-Direct-v0 $AD 400 --load_run $(basename $(dirname $C)) --checkpoint $(basename $C) $D
ev3 RGSd --agent $AD
for m in "fric06 --set rg_friction=(0.6,0.6)" "fric15 --set rg_friction=(1.5,1.5)"; do set -- $m; n=$1; shift; ev RGSd_$n $(last RGSd) --agent $AD "$@"; done
echo "$(date +%H:%M) 지연 본편 끝"
if [ $((10#$(date +%H%M))) -lt 820 ]; then train RGSe Pipet-RG1-Direct-v0 $AD 250 --load_run $(basename $A) --checkpoint $(basename $(last RG2a)) $D; ev3 RGSe --agent $AD; fi
echo "$(date +%H:%M) 지연 체인 끝"
