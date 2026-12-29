#!/bin/bash
# 12-28: 행동 변화율 벌점 하나만 20 배 (0.001 -> 0.02). RG2d -> RG2e (선생, 300 회) -> RGSs (학생, 400 회) -> 지연 0/1/2 평가
# 까닭: 실기 손 목표 뒤집기 sim 20 -> 실기 63 회/5 s, 1 초당 발열 sim 0.054 -> 실기 0.226 A2. RG2d 도 step 당 변화 0.146 으로 이미 흔들린다
# 예측: 목표 뒤집기 절반 이하, 연결 성공 90 % 근처 유지, sim 발열은 거의 그대로
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; AD=rsl_rl_rma_adapt_cfg_entry_point; W=${W:-0.02}; T=${T:-RG2e}; ST=${ST:-RGSs}; I1=${I1:-300}; I2=${I2:-400}
X="env.dr_obs_delay=2 env.reward.w_action_rate=$W"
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
B=$(last RG2d)
train $T Pipet-RG2-Direct-v0 rsl_rl_rma_cfg_entry_point $I1 --eval_interval 100 --resume --load_run $(basename $(dirname $B)) --checkpoint $(basename $B) $X
ev3 $T
C=$(last $T)
train $ST Pipet-RG1-Direct-v0 $AD $I2 --load_run $(basename $(dirname $C)) --checkpoint $(basename $C) $X
ev3 $ST --agent $AD
echo "$(date +%H:%M) 떨림 줄이기 체인 끝"
