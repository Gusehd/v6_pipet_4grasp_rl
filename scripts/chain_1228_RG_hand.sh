#!/bin/bash
# 12-28: 손 모터 안쪽 마찰·감쇠를 env·관절마다 다르게 (마찰 0.0186-0.08 N·m, 감쇠 0.05-0.12) 하나만 추가. RG2d -> RG2h (선생 300 회) -> RGSh (학생 400 회) -> 평가
# 까닭: 지금 정책 RGSd 는 sim 마찰만 0.10 으로 키워도 1 초당 발열 0.043 -> 0.159 A2 (실기 0.213), 연결 성공 89 -> 30 %. 실기 빈손 전류 (741 mA) 는 마찰 0.04-0.05 쯤에서 맞는다
# 예측: 마찰 0.05 에서 RGSd 보다 발열 낮고 연결 성공 80 % 이상, 기본 마찰에서 88 % 근처 유지
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; AD=rsl_rl_rma_adapt_cfg_entry_point;
H="env.dr_obs_delay=2 env.rg_hand_jf=[0.0186,0.08] env.rg_hand_kd=[0.05,0.12]"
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
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 2; done
evh() { local r=$1; shift; local C=$(last $r); ev ${r}_base $C --traj 64 "$@"; for f in 0.05 0.08; do ev ${r}_jf$f $C --traj 64 --set "rg_hand_jf=($f,$f)" "$@"; done; ev ${r}_delay1 $C --set dr_obs_delay=1 dr_obs_delay_fixed=True "$@"; }
B=$(last RG2d)
train RG2h Pipet-RG2-Direct-v0 rsl_rl_rma_cfg_entry_point 300 --eval_interval 100 --resume --load_run $(basename $(dirname $B)) --checkpoint $(basename $B) $H
evh RG2h
C=$(last RG2h)
train RGSh Pipet-RG1-Direct-v0 $AD 400 --load_run $(basename $(dirname $C)) --checkpoint $(basename $C) $H
evh RGSh --agent $AD
evh RGSd --agent $AD
echo "$(date +%H:%M) 손 마찰 체인 끝"
