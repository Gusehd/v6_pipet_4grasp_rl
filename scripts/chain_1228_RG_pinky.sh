#!/bin/bash
# 12-28 밤: 새끼 4 관절 전류 상한 150 mA (정책 구간) 하나만 추가. RG2h -> RG2p (선생 300 회) -> RGSp (학생 400 회) -> 평가 (모두 상한 150 에서)
# 까닭: 실기 재파지에서 새끼 J2 가 피펫에 막혀 300 mA 로 포화 (1 초당 발열의 약 21 %). 상한만 낮추면 sim 성공 90 -> 67 % (RGSd), 97 -> 71 % (RGSh), 마찰 0.05 -> 낮은 상한에 맞춰 다시 배운다
# 예측: 마찰 0.05 에서 연결 성공 90 % 이상 회복. 실기 새끼 발열은 줄고 (포화 몫 최대 1/4), 전체는 0.227 -> 0.19 쯤. sim 발열은 거의 그대로일 수 있다 (sim 은 새끼 막힘을 재현 못 함)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; AD=rsl_rl_rma_adapt_cfg_entry_point;
H="env.dr_obs_delay=2 env.rg_hand_jf=[0.0186,0.08] env.rg_hand_kd=[0.05,0.12] env.rg_pinky_ma=150.0"; PK="rg_pinky_ma=150.0"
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
# ev3() { local r=$1; shift; local C=$(last $r); ev ${r}_delay0 $C --traj 64 "$@"; for d in 1 2; do ev ${r}_delay$d $C --set dr_obs_delay=$d dr_obs_delay_fixed=True "$@"; done; }
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 2; done
evh() { local r=$1; shift; local C=$(last $r)
  for f in 0.03 0.05 0.08; do ev ${r}_jf$f $C --traj 64 --set "rg_hand_jf=($f,$f)" $PK "$@"; done
  ev ${r}_base $C --set $PK "$@"; ev ${r}_delay1 $C --set dr_obs_delay=1 dr_obs_delay_fixed=True "rg_hand_jf=(0.05,0.05)" $PK "$@"; }
B=$(last RG2h)
train RG2p Pipet-RG2-Direct-v0 rsl_rl_rma_cfg_entry_point ${IT1:-300} --eval_interval 100 --resume --load_run $(basename $(dirname $B)) --checkpoint $(basename $B) $H
evh RG2p
C=$(last RG2p)
train RGSp Pipet-RG1-Direct-v0 $AD ${IT2:-400} --load_run $(basename $(dirname $C)) --checkpoint $(basename $C) $H
evh RGSp --agent $AD
echo "$(date +%H:%M) 새끼 전류 체인 끝"
