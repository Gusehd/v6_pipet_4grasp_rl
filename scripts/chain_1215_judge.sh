#!/bin/bash
# 12-15 밤 판정 시험: sim 에서 실기와 같은 규칙 누르기 (손가락 규칙, 엄지 2 s 뒤 push_tip 800 mA) 를 시작 상태 후보마다.
# 실기 정답 (12-15 저녁 규칙 4 회): 딸깍 4/4, 누를 때 피펫 거의 안 움직임 (3 회째만 "손 안으로 당겨짐").
# 가설: sim 규칙 엄지가 버튼을 못 누르는 것은 엄지-피펫 틈 (~10 mm, 실기는 엄지가 머리에 닿아 71.5° 에서 막힘) 때문.
# 예측: S0 (지금 시작) 딸깍 낮음, S1 (엄지가 머리에 닿게 맞춘 자세 + 실기 손 q) 딸깍 높음·밀림 작음. S2 (실기 손 q 만) 는 S0 근처.
# (12-15 21:3x: 앞 체인 대기 줄은 뺌 — 띄운 셸 명령줄이 같은 글자를 담아 pgrep 이 자기 부모에 걸림)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source ~/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
IS=~/IsaacLab_3.0.0/isaaclab.sh; L=logs/p4; R=real_data/1215; Q=$R/real_rdy_all.npz
echo "$(date +%H:%M) 시작 상태 만들기"
$IS -p scripts/p0d_make_snap.py --headless --num_envs 1024 --hand_q $Q --out $L/snap_r2s_S2_realq.pt > $L/snap_r2s_S2.log 2>&1 < /dev/null; grep -a "\[snapd\]" $L/snap_r2s_S2.log
$IS -p scripts/p0d_make_snap.py --headless --num_envs 1024 --hand_q $Q --inhand_json $R/contact_fit_thumb_free.json --out $L/snap_r2s_S1_thumb.pt > $L/snap_r2s_S1.log 2>&1 < /dev/null; grep -a "\[snapd\]" $L/snap_r2s_S1.log
for S in S0:snap_ces_rdy S2:snap_r2s_S2_realq S1:snap_r2s_S1_thumb; do
  n=${S%%:*}; f=${S#*:}
  [ -f $L/$f.pt ] || { echo "== $n 저장본 없음"; continue; }
  $IS -p scripts/real2sim_probe.py --headless --task Pipet-Grasp4Press-P4Hd2-Direct-v0 --num_envs 1024 --secs 6 --rule_push --set h2_snapshot=$L/$f.pt --real $Q --out $L/r2s_judge_$n.npz > $L/r2s_judge_$n.log 2>&1 < /dev/null
  echo "== $(date +%H:%M) 판정 $n ($f)"; grep -a "놓침\|규칙 누르기\|엄지 J03\|  t=6" $L/r2s_judge_$n.log
done
echo "$(date +%H:%M) 판정 끝"
