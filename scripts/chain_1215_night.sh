#!/bin/bash
# 12-15 밤 (22:2x): 격자 판정 a/b/c -> sim 규칙 엄지가 이젝터를 누르는 영역 (피펫 손바닥 +z 12-16, +y 4-8 mm, 축 0-30°) 으로 시작 상태 분포를 만들고
# 1) 판정 (규칙 누르기) 2) 재학습 없는 P4H_d2_S 평가 (대조) 3) P4H_r2s 재학습 (chain_1215_r2s_train.sh: teacher 6050 에서 600 회 -> student 300 -> 묶음)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; Q=real_data/1215/real_rdy_all.npz; S=$L/r2s_snaps; mkdir -p $S
i=0
for O in "0 4 12 15" "-4 4 12 15" "0 8 12 30" "0 4 16 15" "4 4 16 0" "0 8 16 0"; do
  i=$((i+1)); python scripts/r2s_offset_json.py $O $S/off$i.json > /dev/null
  $IS -p scripts/p0d_make_snap.py --headless --num_envs 1024 --hand_q $Q --inhand_json $S/off$i.json --pos_mm 2 --rot_deg 3 --max_slip_mm 6 --out $S/snap$i.pt > $S/snap$i.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 시작 상태 $i ($O)"; grep -a "살아 있고\|손가락 힘" $S/snap$i.log
done
python - <<'PY'
import torch, glob
fs = sorted(glob.glob("logs/p4/r2s_snaps/snap*.pt")); D = [torch.load(f, weights_only=False) for f in fs]; D = [d for d in D if d["joint_pos"].shape[0] > 0]
out = {k: (torch.cat([d[k] for d in D]) if torch.is_tensor(D[0][k]) else D[0][k]) for k in D[0]}
torch.save(out, "logs/p4/snap_r2s_1215.pt"); print("[merge] snap_r2s_1215.pt", out["joint_pos"].shape[0], "개 (", [d["joint_pos"].shape[0] for d in D], ")")
PY
$IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2R2S-Direct-v0 --num_envs 1024 --secs 6 --rule_push --real $Q --out $L/r2s_judge_R2S.npz > $L/r2s_judge_R2S.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 판정 새 시작 상태 (규칙 누르기)"; python scripts/r2s_judge_summary.py $L/r2s_judge_R2S.npz
SC=$(ls -v logs/rsl_rl/grasp3_press/*_P4H_d2_S/model_*.pt | tail -1)
EVAL_TAG=P4H_d2_S_onR2S RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hd2R2S-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_P4H_d2_S_onR2S.log 2>&1 < /dev/null
echo "== $(date +%H:%M) 대조: 재학습 없는 P4H_d2_S 를 새 시작 상태에서 (옛 시작 54.2 %)"; grep -a "^== 지표\|^딸깍 진단" $L/eval_P4H_d2_S_onR2S.log
echo "$(date +%H:%M) 재학습 시작"
bash scripts/chain_1215_r2s_train.sh
