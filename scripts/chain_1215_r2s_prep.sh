#!/bin/bash
# 12-15 밤 1 단계: 실기 손 안 피펫 자세 -> 새 시작 상태 -> 판정 시험 -> 재학습 없이 P4H_d2_S 평가. 학습은 결과를 보고 따로 (chain_1215_r2s_train.sh).
#   scripts/chain_1215_r2s_prep.sh <inhand.json> <real_q.npz>
# 예측 (원인이 손 안 피펫 자세라면): 규칙 그대로 4 s 외란 놓침 ~50 % -> ~0 %, 회전 작음 (실기 녹화 값 근처), sim 촉각 0 -> 실기처럼 여러 패드.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; FIT=$1; Q=$2
[ -f "$FIT" ] && [ -f "$Q" ] || { echo "사용: $0 <inhand.json> <real_q.npz>"; exit 1; }
echo "$(date +%H:%M) 새 시작 상태 ($FIT, $Q)"
$IS -p scripts/p0d_make_snap.py --headless --num_envs 1024 --inhand_json $FIT --hand_q $Q --out $L/snap_r2s_1215.pt > $L/snap_r2s_1215.log 2>&1 < /dev/null
grep -a "\[snapd\]" $L/snap_r2s_1215.log
[ -f $L/snap_r2s_1215.pt ] || { echo "저장본 실패"; exit 1; }
for H in 0 0.7; do
  for TK in P4Hd2 P4Hd2R2S; do
    $IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-$TK-Direct-v0 --num_envs 1024 --secs 4 --h3 $H --real $Q --out $L/r2s_judge_${TK}_h$H.npz > $L/r2s_judge_${TK}_h$H.log 2>&1 < /dev/null
    echo "== $(date +%H:%M) 판정 $TK 외란 $H"; grep -a "놓침\|  t=[0-9]" $L/r2s_judge_${TK}_h$H.log
    [ "$H" = 0 ] && sed -n '/^촉각 패드/,/Palm_03/p' $L/r2s_judge_${TK}_h$H.log
  done
done
SC=$(ls -v logs/rsl_rl/grasp3_press/*_P4H_d2_S/model_*.pt | tail -1)
EVAL_TAG=P4H_d2_S_onR2S timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hd2R2S-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_P4H_d2_S_onR2S.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 재학습 없이 P4H_d2_S 를 새 시작 상태에서 (옛 시작 54.2 %)"; grep -a "^== 지표\|^딸깍 진단" $L/eval_P4H_d2_S_onR2S.log
echo "$(date +%H:%M) 준비 끝"
