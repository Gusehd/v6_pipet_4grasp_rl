#!/bin/bash
# 12-15 밤 2 (chain_1215_night.sh 고침): 오프셋 자세를 그대로 넣으면 손가락과 겹쳐 튕겨 나감 (시작 상태 0/1024, 밀림 23 mm).
# 대신 격자 판정에서 정착한 뒤 '실기 같은' (딸깍 + 안 밀림) env 의 실제 손 안 자세를 모아 시작 상태로 쓴다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 2400 --secs 6 --rule_push --pip_grid $L/pip_grid_1215d.npy --real $Q --out $L/r2s_judge_gridd.npz > $L/r2s_judge_gridd.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 격자 d"; python scripts/r2s_grid_summary.py $L/r2s_judge_gridd.npz $L/pip_grid_1215d.npy | tail -6; grep -a Traceback -A5 $L/r2s_judge_gridd.log | head -8
python scripts/r2s_pick_poses.py $L/r2s_judge_gridd.npz $L/r2s_good_poses.npz || exit 1
$IS -p scripts/p0d_make_snap.py --headless --num_envs 2048 --hand_q $Q --inhand_npz $L/r2s_good_poses.npz --pos_mm 1 --rot_deg 1.5 --max_slip_mm 3 --out $L/snap_r2s_1215.pt > $L/snap_r2s_1215.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 시작 상태"; grep -a "\[snapd\]" $L/snap_r2s_1215.log; grep -a Traceback -A5 $L/snap_r2s_1215.log | head -8
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2R2S-Direct-v0 --num_envs 1024 --secs 6 --rule_push --real $Q --out $L/r2s_judge_R2S.npz > $L/r2s_judge_R2S.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 판정 새 시작 상태 (규칙 누르기, 옛 시작 = 딸깍 0 %)"; python scripts/r2s_judge_summary.py $L/r2s_judge_R2S.npz; grep -a Traceback -A5 $L/r2s_judge_R2S.log | head -8
SC=$(ls -v logs/rsl_rl/grasp3_press/*_P4H_d2_S/model_*.pt | tail -1)
EVAL_TAG=P4H_d2_S_onR2S RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hd2R2S-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_P4H_d2_S_onR2S.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 대조: 재학습 없는 P4H_d2_S 를 새 시작 상태에서 (옛 시작 54.2 %)"; grep -a "^== 지표\|^딸깍 진단" $L/eval_P4H_d2_S_onR2S.log; grep -a Traceback -A5 $L/eval_P4H_d2_S_onR2S.log | head -8
echo "$(date +%H:%M) 재학습 시작"
bash scripts/chain_1215_r2s_train.sh
