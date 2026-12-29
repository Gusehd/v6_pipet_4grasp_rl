#!/bin/bash
# 12-29 밤 (사용자 승인 11:30): 재파지 체인 ($1 = PID) 뒤에 검지 고정 엄지 누르기. P4Ht3c 그대로, INDEX_RULE=1 (검지 행동 0) 하나만 바꿈
# teacher t3cs2 7999 에서 400 회 -> student 600 회 -> 묶음 -> 안 밀린 시작 (r2s) 과 밀어서 만든 시작 (push) 에서 1024 회 평가
# 까닭: 실기는 검지를 고정하고 쓰는데 학습은 검지를 움직이며 했다 (sim 95 -> 84 %). 예측: 안 밀린 상태 눌림 90 -> 95 % 이상, 10 mm 넘게 밀린 구간은 비슷
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 INDEX_RULE=1
echo "$(date +%H:%M) 재파지 체인 ($1) 기다림"; while kill -0 $1 2>/dev/null; do sleep 20; done
T=Pipet-Grasp4Press-P4Ht3c-Direct-v0; G=logs/rsl_rl/grasp3_press
T=$T RUN=P4H_t3cIr ITERS=${IT1:-400} LOAD_RUN=2026-12-19_10-27-25_P4H_t3cs2 CKPT=model_7999.pt TO_H=5 EW_STEP=200 bash scripts/chain_1221_teacher.sh
D=$(ls -d $G/*_P4H_t3cIr 2>/dev/null | tail -1); C=$(ls -v $D/model_*.pt 2>/dev/null | tail -1); [ -n "$C" ] || { echo "teacher 저장본 없음"; exit 1; }
it=$(basename $C .pt | sed 's/model_//'); SR=P4H_t3cIr${it}_S600
T=$T RUN=P4H_t3cIr S_RUN=$SR NE=6144 S_ITERS=600 D=$D C=$C S_DEADLINE=$(date -d "+6 hours" +%H:%M) bash scripts/student_stage_1220.sh
SC=$(ls -v $(ls -d $G/*_$SR | tail -1)/model_*.pt | tail -1)
RECORD_POSE=1 EVAL_TAG=push_Ir timeout 900 ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/rsl_rl/eval_policy.py --headless --task $T --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 env.h2_snapshot=$PWD/logs/p4/snap_push_1229.pt > logs/p4/eval_push_Ir.log 2>&1 < /dev/null
echo "$(date +%H:%M) 밀린 시작: $(grep -a '딸깍 진단' logs/p4/eval_push_Ir.log | cut -c1-40)"; echo "$(date +%H:%M) 밤 끝"
