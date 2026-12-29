#!/bin/bash
# 12-22 재파지 residual (RG, 사용자 승인): 1 단계 teacher (정책 5 s) -> 연결 평가 -> 2 단계 이어 학습 (다음 규칙 동작까지) -> 연결 평가
# 통과 기준 (계획서): 1 단계 자세 성공이 같은 속도 규칙보다 20 %p 이상 높지 않으면 2 단계로 가지 않는다 (GATE = 그 하한 %)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 RESUME_LR=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/rg; NE=${NE:-4096}; I1=${I1:-1000}; I2=${I2:-500}; GATE=${GATE:?}; R=${R:-RG1a}
dir_of() { ls -d logs/rsl_rl/regrasp/*_$1 2>/dev/null | tail -1; }
train() { # run task iters 나머지
  local run=$1 task=$2 it=$3; shift 3
  for t in 1 2 3; do
    echo "$(date +%H:%M) $run 시작 (시도 $t, env $NE, $it 회)"
    $IS -p scripts/rsl_rl/train.py --headless --task $task --agent rsl_rl_rma_cfg_entry_point --num_envs $NE --max_iterations $it --run_name $run \
      --logger tensorboard --eval_interval 100 agent.save_interval=50 "$@" > $L/train_$run.log 2>&1 < /dev/null
    grep -aq "Learning iteration" $L/train_$run.log && break; sleep 20
  done
  grep -aq "Training time" $L/train_$run.log && echo "$(date +%H:%M) $run 학습 끝" || echo "$(date +%H:%M) $run 중간에 멈춤"
}
ev() { # run -> 마지막 저장본 연결 평가
  local C=$(ls -v $(dir_of $1)/model_*.pt | tail -1)
  timeout 1500 $IS -p scripts/rg_eval.py --headless --num_envs 1024 --checkpoint $C --out $L/eval_$1.npz > $L/eval_$1.log 2>&1 < /dev/null
  grep -a "^\[rgeval\]" $L/eval_$1.log | cut -c1-260
}
train $R Pipet-RG1-Direct-v0 $I1; ev $R
p=$(grep -a "자세 10/10" $L/eval_$R.log | sed 's/.*자세 10\/10 \([0-9.]*\).*/\1/')
python3 -c "import sys; sys.exit(0 if float('${p:-0}') >= $GATE else 1)" || { echo "$(date +%H:%M) 1 단계 자세 성공 ${p:-?} % < $GATE % -> 2 단계로 가지 않음"; exit 1; }
D=$(dir_of $R); C=$(basename $(ls -v $D/model_*.pt | tail -1))
train ${R/1/2} Pipet-RG2-Direct-v0 $I2 --resume --load_run $(basename $D) --checkpoint $C; ev ${R/1/2}
echo "$(date +%H:%M) RG 체인 끝"
