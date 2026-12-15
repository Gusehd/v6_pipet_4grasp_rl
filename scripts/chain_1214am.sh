#!/bin/bash
# 12-14 오전 (사용자: 오전에도 GPU 돌리자). 설계 변경 없음.
# 1) 공정 비교: P4H_d2_S 를 P4Hd4 판정 (밀림을 버튼 1 mm 시점부터) 으로 평가 -> d4 의 성공률 하락이 판정 탓인지 정책 탓인지 가른다
# 2) P4H_d2_S 영상 (성공·실패) 렌더 -> 실기 주력 정책 설명용
# 3) "왜" 실험: student 를 300 -> 1000 회로 길게 (P4H_d2 teacher model_6050 에서). teacher 62.8 vs student 54.2 격차가 학습 부족 탓이면 줄어야 한다
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
L=logs/p4; G=logs/rsl_rl/grasp3_press; IS=~/IsaacLab_3.0.0/isaaclab.sh
D2S=$G/2026-12-13_07-04-10_P4H_d2_S; D2=$G/2026-12-12_15-03-19_P4H_d2
echo "$(date +%H:%M) 1) P4H_d2_S @ P4Hd4 판정"
EVAL_TAG=P4H_d2_S_onD4 RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hd4-Direct-v0 \
  --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $D2S/model_299.pt --num_envs 1024 > $L/eval_P4H_d2_S_onD4.log 2>&1 < /dev/null
grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_P4H_d2_S_onD4.log
echo "$(date +%H:%M) 2) P4H_d2_S 영상"
mkdir -p $D2S/video
for K in succ fail; do
  timeout 1800 $IS -p scripts/p4_render.py --headless --npz $D2S/p4_traj_1024_P4H_d2_S.npz --kind $K --title P4H_d2_S --out $D2S/video/P4H_d2_S_$K.mp4 > $L/render_P4H_d2_S_$K.log 2>&1 < /dev/null
  grep -a "\[render\] env\|저장\|Error" $L/render_P4H_d2_S_$K.log
done
echo "$(date +%H:%M) 3) student P4H_d2_S1k (1000 회)"
timeout 30000 $IS -p scripts/rsl_rl/train.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --agent rsl_rl_rma_adapt_cfg_entry_point --num_envs 4096 \
  --max_iterations 1000 --run_name P4H_d2_S1k --logger tensorboard --load_run $(basename $D2) --checkpoint model_6050.pt > $L/train_P4H_d2_S1k.log 2>&1 < /dev/null
SD=$(ls -d $G/*_P4H_d2_S1k | tail -1); SC=$(ls -v $SD/model_*.pt | tail -1)
echo "$(date +%H:%M) student 끝 ($SC)"
EVAL_TAG=P4H_d2_S1k RECORD_POSE=1 timeout 2400 $IS -p scripts/rsl_rl/eval_policy.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 \
  --agent rsl_rl_rma_adapt_cfg_entry_point --checkpoint $SC --num_envs 1024 > $L/eval_P4H_d2_S1k.log 2>&1 < /dev/null
grep -a "^== \|^성공\|^딸깍 진단\|^버튼 실제" $L/eval_P4H_d2_S1k.log
echo "$(date +%H:%M) 체인 모두 끝"
