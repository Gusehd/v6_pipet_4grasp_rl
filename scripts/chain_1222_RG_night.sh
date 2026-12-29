#!/bin/bash
# 12-22 밤 (사용자: 내일 10 시까지 알아서): RG2a (연결까지, RG1a 최신에서) -> 연결 평가 -> student (RG1 env 5 s 에서 증류, 600 회) -> 연결 평가 + 눈 가리기
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; A=${A:-a}; I2=${I2:-500}; IS_=${ISTU:-600}; GATE=${GATE:-60}; FROM=${FROM:?}
dir_of() { ls -d logs/rsl_rl/regrasp/*_$1 2>/dev/null | tail -1; }
last() { ls -v $(dir_of $1)/model_*.pt | tail -1; }
train() { local run=$1 task=$2 ag=$3 it=$4; shift 4
  for t in 1 2 3; do echo "$(date +%H:%M) $run 시작 (시도 $t, env $NE, $it 회)"
    $IS -p scripts/rsl_rl/train.py --headless --task $task --agent $ag --num_envs $NE --max_iterations $it --run_name $run --logger tensorboard agent.save_interval=50 "$@" > $L/train_$run.log 2>&1 < /dev/null
    grep -aq "Learning iteration" $L/train_$run.log && break; sleep 20; done
  grep -aq "Training time" $L/train_$run.log && echo "$(date +%H:%M) $run 학습 끝" || echo "$(date +%H:%M) $run 중간에 멈춤"; }
ev() { local tag=$1 C=$2; shift 2
  for t in 1 2; do timeout 1500 $IS -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --out $L/eval_$tag.npz "$@" > $L/eval_$tag.log 2>&1 < /dev/null; grep -aq "연결 성공" $L/eval_$tag.log && break; done
  echo "$(date +%H:%M) 평가 $tag: $(grep -a '연결 성공' $L/eval_$tag.log | cut -c10-200)"; echo "   $(grep -a '정책 끝 자세' $L/eval_$tag.log | cut -c10-230)"; }
train RG2$A Pipet-RG2-Direct-v0 rsl_rl_rma_cfg_entry_point $I2 --eval_interval 100 --resume --load_run $(basename $(dirname $FROM)) --checkpoint $(basename $FROM)
C=$(last RG2$A); ev RG2$A $C
p=$(grep -a "연결 성공" $L/eval_RG2$A.log | sed 's/.*연결 성공 \([0-9.]*\).*/\1/')
python3 -c "import sys; sys.exit(0 if float('${p:-0}') >= $GATE else 1)" || { echo "$(date +%H:%M) 연결 ${p:-?} % < $GATE % -> student 로 가지 않음"; exit 1; }
AD=rsl_rl_rma_adapt_cfg_entry_point
train RGS$A Pipet-RG1-Direct-v0 $AD $IS_ --load_run $(basename $(dirname $C)) --checkpoint $(basename $C)
S=$(last RGS$A); ev RGS$A $S --agent $AD; ev RGS${A}_blind $S --agent $AD --shuffle_obs
echo "$(date +%H:%M) 밤 체인 끝"
