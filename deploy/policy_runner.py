"""학습한 정책을 sim 밖 (실기) 에서 돌리는 부분. Isaac 없이 torch + numpy 만 쓴다.

env (pipet_lab/tasks/grasp3_press/env.py) 의 정책 step 한 번을 그대로 옮긴 것:
    센서 값 -> 관측 (114 또는 120) + 관절 이력 30 x 40 -> 정책 (TorchScript) -> 행동 (20 또는 21) -> 저역 통과 -> 참조 자세 + 행동 x 보정 범위 -> 손 목표·전류 상한
정책 파일과 표 (참조 자세, 전류, 한계 ..) 는 scripts/export_deploy_bundle.py 가 만든 묶음 (bundle.json + policy.pt) 에서 읽는다.
같은 계산을 하는지는 scripts/export_deploy_bundle.py --check 가 sim 과 대조한다 (관측·목표 최대 오차를 찍는다).

단위: 관절각 rad (URDF), 실기 손 deg 와는 deg = rad x deg_per_rad (관절마다 다름). 전류 mA. 촉각은 압력 hPa 또는 힘 N.

출처: v6_core_rl (브랜치 3rd_sprint_eddie) pipet_rl_deploy/policy_core/policy_runner.py 를 2026-12-10 복사.
바꾼 것 (P4G, 4지 π4): 행동 16 = 검지~소지 (act_four_only, 관측의 직전 행동도 16), 엄지 행동 0 (policy_fingers four),
보정 범위 관절별 배율 (검지 x residual_index_scale), 시작 = 누르기 준비 자세 도착 (start_from, 시각 k_start 564).
실기에서 엄지는 이 runner 의 목표를 쓰지 않고 규칙 push_tip (약 800 mA) 으로 움직인다 (sim 은 엄지 대신 이젝터에 외력).
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
import torch


class PolicyRunner:
    def __init__(self, bundle_dir: str, device: str = "cpu"):
        with open(os.path.join(bundle_dir, "bundle.json"), encoding="utf-8") as f:
            b = json.load(f)
        self.b = b
        torch.set_num_threads(1)                                         # 12-23: 기본 (코어 전부) 이면 다른 프로그램과 겹칠 때 한 step 이 200 ms 까지 늘어 루프가 멈춘다. 1 이면 겹쳐도 2 ms
        self.policy = torch.jit.load(os.path.join(bundle_dir, "policy.pt"), map_location=device).eval()
        if "obs_dim" in b and not b.get("warp_max"):                     # 첫 계산 (약 20 ms) 을 미리 해 둔다
            with torch.no_grad():
                for _ in range(3):
                    self.policy(torch.zeros(1, int(b["obs_dim"]) + int(b["hist_len"]) * 40, device=device))
        self.device = device
        a = lambda k: np.asarray(b[k], dtype=np.float64)   # noqa: E731
        self.ref, self.ref_ma, self.relax_w = a("ref"), a("ref_ma"), a("relax_w")
        self.lower, self.upper, self.q_ready = a("lower"), a("upper"), a("q_ready")
        self.kp_ma_per_rad, self.deg_per_rad, self.relax_rad = a("kp_ma_per_rad"), a("deg_per_rad"), a("relax_rad")
        self.tact_thr_n = a("tactile_thr_n")
        self.k0, self.n_policy, self.n_act = int(b["k0"]), int(b["n_policy"]), int(b["n_act"])
        self.relax_k0 = int(b["relax_k0"])
        self.index_rule = bool(b.get("index_rule", False))               # 12-22: 묶음이 검지 고정으로 학습됐으면 켬 (실행기 --index-rule 로도 켬)
        # 2026-11-24 (task R11 / R12): 촉각 개수 (13 = 예전, 18 = 실기 채널 순서 그대로), 빨리 감기 (행동 21 번째). 예전 묶음에는 없는 값 -> 기본 0
        self.n_tact = len(b["tactile_thr_n"])
        self.warp_max = int(b.get("warp_max", 0))
        # 넘겨 밀기 (task R14 부터, env._push_update 와 같은 규칙). 예전 묶음에는 없다
        self.push_k0, self.push_k1 = int(b.get("push_k0", -1)), int(b.get("push_k1", -1))
        if self.push_k0 >= 0:
            self.push_w, self.push_goal, self.push_p = a("push_w"), a("push_goal"), b["push"]
        self.k_start = int(b.get("k_start", b["k0"]))                    # 쥐기 시작 (손 루프가 도는 첫 step). k0 = 정책이 움직이기 시작하는 step (R12 는 들기 뒤)
        self.k_hold0 = int(b.get("k_hold0", 0))                          # 들기가 끝나는 정책 step (빨리 감기는 여기부터 딸깍 전까지)
        self.hist_len = int(b["hist_len"])
        # 3지만 학습한 정책 (task O2): 행동 12 개 = 손 관절 8-19. 관측의 직전 행동도 그 12 개. 예전 묶음에는 없다 -> 20
        self.act_lo = 8 if b.get("act_three_only", False) else (4 if b.get("act_four_only", False) else 0)
        self.rscale = np.ones(20)                                        # env._rscale (P4: 검지 x 2)
        self.rscale[4:8] = float(b.get("residual_index_scale", 1.0))
        self.rscale[0:4] = float(b.get("residual_thumb_scale", 1.0))
        self.reset()

    def start_from(self, hand_target, k=None, hist=None, prev_action=None, act_used=None, ref_delta=None, push_off=None):
        """P4G: 규칙 동작으로 누르기 준비 자세 (rdy_push_tip) 에 도착한 순간 넘겨받는다 (sim 저장본 복원과 같은 상태).
        hand_target = 그 순간 손에 보낸 목표 (rad 20). hist = 직전 30 step [관절각 20, 목표 20] (없으면 첫 관측으로 채움)."""
        self.reset()
        self.k = int(self.b.get("k_snap", self.k_start)) if k is None else int(k)
        self.hand_target = np.asarray(hand_target, dtype=np.float64).copy()
        if hist is not None:
            self.hist = np.asarray(hist, dtype=np.float64).reshape(self.hist_len, 40).copy()
        if prev_action is not None:
            self.prev_action = np.asarray(prev_action, dtype=np.float64).copy()
        if act_used is not None:
            self.act_used = np.asarray(act_used, dtype=np.float64).copy()
        self.relax_done = True                                           # 저장본 복원 (env_h3._restore) 과 같게: 고쳐 잡기는 이미 지남
        self.ref_delta = np.asarray(self.b.get("snap_ref_delta", np.zeros(20)) if ref_delta is None else ref_delta, dtype=np.float64).copy()
        self.push_off = np.asarray(self.b.get("snap_push_off", np.zeros(20)) if push_off is None else push_off, dtype=np.float64).copy()

    # ---- 상태 ----
    def reset(self):
        """손이 ready 자세로 approach 에 도착했을 때 부른다 (sim 의 정책 step k0 = 쥐기 시작)."""
        self.k = self.k_start
        self.last_ma = np.full(20, float(self.b["hand_current_ma"]))
        self.prev_warp_raw = 0.0
        self.hand_target = self.q_ready.copy()
        self.prev_action = np.zeros(20)
        self.act_used = np.zeros(20)
        self.ref_delta = np.zeros(20)
        self.relax_done = False
        self.push_off, self.push_last, self.push_cnt = np.zeros(20), np.zeros(20), 0
        self.p3_need, self.p3_off = True, np.zeros(20)                  # P4H_c: 첫 step 3지 넘겨 밀기 (env start_push3_deg)
        self.__dict__.pop("thumb_base", None)                            # 12-18: 엄지 규칙 기준은 시행마다 새로 (sim env_h3 리셋 버그와 같은 꼴 방지: 한 프로세스에서 여러 번 돌릴 때)
        self.prev_warp = 0.0
        self.warped = 0                                                  # 빨리 감기로 넘긴 정책 step 수
        self.hist = None
        self.last_obs = None

    @property
    def done(self) -> bool:
        return self.k >= self.n_act

    @property
    def clicking(self) -> bool:
        return self.k >= self.n_policy

    def time_s(self) -> float:
        return (self.k - self.k_start) * float(self.b["step_dt"])

    # ---- 관측 ----
    def contact(self, tactile: np.ndarray, kind: str) -> np.ndarray:
        """촉각 (13 또는 18 개, 묶음의 tactile_thr_n 길이) -> 관측 값. kind = "hpa" (실기 압력, 센서 13 개 순서로 이미 고른 것) / "force" (N, sim 대조용)."""
        if self.b.get("tactile_off", False):                             # 촉각을 안 보는 정책 (H2g, 2026-11-30): π3·π2 모두 촉각 0
            return np.zeros(self.n_tact)
        if kind == "hpa":
            if not self.b["tactile_binary"]:
                raise ValueError("이 정책은 촉각을 힘 [N] 으로 본다 (tactile_obs=force) - 실기 압력으로는 못 넣는다")
            thr = self.contact_abs_vec if getattr(self, "contact_abs_vec", None) is not None else float(self.b["contact_abs_hpa"])
            return (np.asarray(tactile) > thr).astype(np.float64)
        t = np.asarray(tactile, dtype=np.float64)
        return (t > self.tact_thr_n).astype(np.float64) if self.b["tactile_binary"] else np.clip(t, None, 20.0) * 0.1

    def observe(self, q, qd, cur_ma, tactile, tactile_kind="hpa") -> np.ndarray:
        """관측 = [관절각 20, 속도 x 0.1 20, 손 목표 20, 토크 20, 촉각 13 / 18, 진행도 1, 직전 행동 20 (3지만이면 12)] (+ 직전 빨리 감기). 이력도 갱신한다."""
        q, qd, cur_ma = (np.asarray(v, dtype=np.float64) for v in (q, qd, cur_ma))
        tau = cur_ma / self.kp_ma_per_rad * float(self.b["stiffness_nm_per_rad"]) / float(self.b["tau_ref_nm"])   # 전류 -> 토크 (sim 과 같은 환산)
        prog = np.clip((self.k - self.k0) / max(1, getattr(self, "prog_n_act", self.n_act) - self.k0), 0.0, 1.0)
        obs = np.concatenate([q, qd * 0.1, self.hand_target, tau, self.contact(tactile, tactile_kind), [prog], self.prev_action[self.act_lo:]]
                             + ([[self.prev_warp]] if self.warp_max > 0 else []))
        obs = np.clip(np.nan_to_num(obs), -20.0, 20.0)
        f = np.concatenate([obs[0:20], obs[40:60]])
        self.hist = np.tile(f, (self.hist_len, 1)) if self.hist is None else np.vstack([self.hist[1:], f])
        self.last_obs = obs
        return obs

    # ---- 한 step ----
    def step(self, q, qd, cur_ma, tactile, tactile_kind="hpa", action=None):
        """센서 값 -> (손 목표 rad 20, 전류 상한 mA 20). action 을 주면 정책 대신 그 행동을 쓴다 (0 = 기준 동작)."""
        obs = self.observe(q, qd, cur_ma, tactile, tactile_kind)
        if self.k < self.k0:                                             # 정책이 시작하기 전 (R12: 쥐기·들기) 은 기준 동작 그대로
            action = np.zeros(21 if self.warp_max > 0 else 20)
        if action is None:
            x = torch.tensor(np.concatenate([obs, self.hist.reshape(-1)]), dtype=torch.float32, device=self.device)[None]
            with torch.no_grad():
                action = self.policy(x)[0].cpu().numpy().astype(np.float64)
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        n_a = 20 - self.act_lo if a.shape[0] < 20 else 20               # 3지만이면 정책 행동 12 (+ 빨리 감기 1). 20 개가 들어오면 (행동 0, sim 대조) 그대로
        w_raw = float(a[n_a]) if a.shape[0] > n_a else 0.0
        a = a[:n_a]
        if n_a < 20:
            a = np.concatenate([np.zeros(20 - n_a), a])
        if self.warp_max > 0:                                            # 빨리 감기 (env._pre_physics_step 과 같다): 들기 뒤 ~ 딸깍 전에만, 참조 시각을 더 넘긴다
            w = w_raw
            in_hold = self.k_hold0 <= self.k < self.n_policy
            if in_hold:
                k_new = min(self.k + int(np.round(max(w, 0.0) * self.warp_max)), self.n_policy)
                self.warped += k_new - self.k
                self.k = k_new
            self.prev_warp = w if in_hold else 0.0
            self.prev_warp_raw = w
        if self.b["policy_fingers"] == "three":
            a[:8] = 0.0
        if self.b["policy_fingers"] == "four":                           # P4: 엄지 = 기준 동작 (실기는 규칙 push_tip 이 덮어씀)
            a[:4] = 0.0
        if getattr(self, "index_rule", False):                          # 12-22 --index-rule: 검지 4 관절 행동 0 = 검지 목표가 시작 자세 (rdy_push_tip) 그대로 (env INDEX_RULE=1 과 같은 자리, 직전 행동 관측도 0)
            a[4:8] = 0.0
        k = self.k
        self.act_raw = a.copy()                                          # win 을 곱하기 전 (sim 대조용)
        if self.b.get("win") is not None:                                # 12-23 RG 재파지: 행동 x win (정책 끝에서 0 -> 넘길 때 손 목표 = 규칙 grasp4). env_rg._pre_physics_step 과 같다
            a = a * float(self.b["win"][min(k + 1, len(self.b["win"]) - 1)])
        raw = a.copy()
        if k > self.k0 and float(self.b["action_ema"]) < 1.0:            # 첫 step 은 그대로, 그 뒤는 저역 통과
            a = float(self.b["action_ema"]) * a + (1.0 - float(self.b["action_ema"])) * self.act_used
        self.act_used = a
        kk = min(k + 1, self.n_act)
        ref = self.ref[kk].copy()
        if self.relax_k0 >= 0:                                           # 고쳐 잡기: 그 순간의 실제 자세에서 네 손가락을 푼다
            if k >= self.relax_k0 and not self.relax_done:              # 빨리 감기로 그 step 을 건너뛰어도 지나는 순간 잰다
                self.relax_done = True
                self.ref_delta = np.asarray(q, dtype=np.float64) - self.relax_rad - self.ref[self.relax_k0]
                if not self.b.get("relax_thumb_actual", False):      # R14 부터: 엄지 목표 = 그 순간의 실제 자세
                    self.ref_delta[:4] = 0.0
            ref = ref + self.relax_w[kk] * self.ref_delta
        if self.push_k0 >= 0:
            self._push_update(k, np.asarray(q, dtype=np.float64))
            ref = ref + self.push_w[kk] * self.push_off
        sp3 = float(self.b.get("start_push3_deg", 0.0))                 # P4H_c (12-11): 넘겨받은 뒤 첫 step 에 3지 중 목표에서 3° 넘게 막힌 관절의 목표를 sp3 더 (실기 push_deg 와 같은 뜻)
        if sp3 > 0:
            if self.p3_need:
                err = ref - np.asarray(q, dtype=np.float64)
                off = np.where(np.abs(err) >= np.radians(3.0), np.sign(err) * np.radians(sp3), 0.0)
                off[:8] = 0.0
                self.p3_off, self.p3_need = off, False
            ref = ref + self.p3_off
        rmax = float(self.b["residual_max_click_rad"]) if k + 1 > self.n_policy else float(self.b["residual_max_rad"])
        tgt = ref + a * rmax * self.rscale
        fj = self.b.get("free_joints", [])                                # P4H (12-10): 엄지·검지 = 참조 없이 목표 += a x free_delta_rad (env 와 같은 순서: residual 뒤, 한계 자르기 전)
        if fj:
            fj = list(fj)
            tgt[fj] = self.hand_target[fj] + a[fj] * float(self.b["free_delta_rad"])
        p4 = self.b.get("thumb_rule_push4")                              # P4H_rr (12-16): 엄지 = 규칙 push_tip (딸깍 구간부터 step 당 최대 free_delta) + 정책 보정 ± thumb_res_rad (env 와 같은 순서)
        if p4 is not None:
            if k <= self.k0 or not hasattr(self, "thumb_base"):
                self.thumb_base = self.hand_target[:4].copy()
            if k + 1 > self.n_policy:
                fd = float(self.b["free_delta_rad"])
                self.thumb_base = self.thumb_base + np.clip(np.asarray(p4) - self.thumb_base, -fd, fd)
            tgt[:4] = self.thumb_base + a[:4] * float(self.b["thumb_res_rad"])
        self.hand_target = np.clip(tgt, self.lower, self.upper)
        self.prev_action = raw
        if k < self.n_policy:
            ma = self.ref_ma[kk].copy()
            self.last_ma = ma.copy()
        else:                                                            # 딸깍 구간: 직전 전류 상한 그대로 + 엄지만 큰 전류 (env._click_begin)
            ma = self.last_ma.copy()
            ma[:4] = float(self.b["thumb_current_ma"])
        self.k += 1
        return self.hand_target.copy(), ma

    def _push_update(self, k, q):
        """유지 구간에서 0.3 초 동안 안 움직였으면, 목표에 tol 넘게 못 미친 관절의 보내는 목표를 1.5° 씩 (최대 ±cap) 더 넘긴다. 손 deg 단위."""
        if not (self.push_k0 <= k <= self.push_k1):
            return
        p, dpr = self.push_p, self.deg_per_rad
        qd = q * dpr
        if k == self.push_k0 or np.abs(qd - self.push_last * dpr).max() > p["move_deg"]:
            self.push_last, self.push_cnt = q.copy(), 0
        else:
            self.push_cnt += 1
        if self.push_cnt >= p["stall_steps"]:
            err = self.push_goal * dpr - qd
            stuck = np.abs(err) >= p["tol_deg"]
            off = np.clip(self.push_off * dpr + np.sign(err) * p["step_deg"], -p["cap_deg"], p["cap_deg"])
            self.push_off = np.where(stuck, off / dpr, self.push_off)
            self.push_cnt = 0

    # ---- 단위 ----
    def rad_to_deg(self, q_rad):
        return np.asarray(q_rad) * self.deg_per_rad

    def deg_to_rad(self, q_deg):
        return np.asarray(q_deg) / self.deg_per_rad


class PressTuner:
    """누르기 손보기 (2026-12-04 사용자: 규칙 엄지를 실기에서 같이 맞춰 보기). 넘겨받은 뒤 루프를 끝내지 않고 피펫을 쥔 채로,
    터미널 명령으로 엄지 누르기 자세·속도·전류를 바꿔 가며 여러 번 누른다. 3지는 π3 가 4 초 돈 뒤 그 목표에서 멈춘다.
    누르기: 엄지 목표 = push_tip + 오프셋 쪽으로 관절마다 step 당 speed_deg 씩, press_s 초 동안 press_ma 로 → 준비 자세로 돌아감 (base_ma)."""

    HELP = ("[손보기] 명령 (Enter 로 보냄):\n"
            "   p          누르기 (지금 값으로)            q      끝내기 (넘겨주기로)\n"
            "   0 +3       엄지 J0 오프셋 +3° (J0-J3 = 0-3; 0 좌우, 1 돌림, 2 굽힘 깊이, 3 끝마디). J0 은 준비 자세에서도 바로 움직임\n"
            "   v 2        속도 ° / step (기본 4.6 = 규칙 그대로)   c 600  누를 때 엄지 전류 mA   t 2.0  누르는 시간 s\n"
            "   s          지금 값 보기                     z      오프셋 0 으로\n"
            "   w          지금 엄지 자세를 '거쳐 갈 자세' 로 저장 (그 뒤 누르기 = 이 자세에서 J2 를 굽힘, 파일로도 남김 -> 다음 실행 --press-aim)")

    def __init__(self, ready8, push8, dt, speed_deg=4.6, press_ma=800.0, press_s=2.0, base_ma=400.0, log_path=None, lower4=None, upper4=None):
        self.ready8, self.push8 = np.asarray(ready8, dtype=np.float64), np.asarray(push8, dtype=np.float64)
        self.lo4 = np.degrees(lower4) if lower4 is not None else np.full(4, -1e9)   # 엄지 관절 한계 (목표는 runner 가 여기서 자른다)
        self.up4 = np.degrees(upper4) if upper4 is not None else np.full(4, 1e9)
        self.dt, self.speed_deg, self.press_ma, self.press_s, self.base_ma = dt, speed_deg, press_ma, press_s, base_ma
        self.off = np.zeros(4)
        self.aim = None                                                  # 거쳐 갈 엄지 자세 (rad 4, w 로 저장). 있으면 누르기 = 이 자세에서 J2 만 굽힘 (+ 오프셋)
        self.aim_path = None
        self.state, self.t_press, self.quit, self.n_press = "ready", 0, False, 0
        self.log_path = log_path
        self._lock = threading.Lock()

    def status(self):
        g = np.degrees(self.press_goal4())
        lim = "".join(" (J%d 한계 %.0f° 에 걸림)" % (j, np.clip(g[j], self.lo4[j], self.up4[j])) for j in range(4) if not self.lo4[j] <= g[j] <= self.up4[j])
        return ("%s오프셋 J0-J3 %s° -> 누르는 목표 %s°%s | 속도 %.1f °/step, 전류 %.0f mA, %.1f s, 지금 %s" % (
            "[거쳐 갈 자세 %s°] " % " ".join("%.0f" % v for v in np.degrees(self.aim)) if self.aim is not None else "",
            " ".join("%+.0f" % v for v in self.off), " ".join("%.0f" % v for v in g), lim, self.speed_deg, self.press_ma, self.press_s, self.state))

    def _log(self, msg):
        print("[손보기] " + msg, flush=True)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))

    def command(self, line):
        w = line.strip().split()
        if not w:
            return
        if len(w) == 1 and len(w[0]) > 1 and w[0][0] in "0123" and w[0][1] in "+-":   # "0+3" 처럼 붙여 써도
            w = [w[0][0], w[0][1:]]
        if len(w) == 1 and w[0] in ("0", "1", "2", "3"):
            print("[손보기] 얼마나? 예: %s +3 (또는 %s -3)" % (w[0], w[0]), flush=True)
            return
        with self._lock:
            try:
                if w[0] == "q":
                    self.quit = True
                    self._log("끝")
                elif w[0] == "p":
                    if self.state == "ready":
                        self.state, self.t_press = "press", 0
                        self.n_press += 1
                        self._log("누르기 #%d: %s" % (self.n_press, self.status()))
                    else:
                        print("[손보기] 지금 %s - 준비 자세로 돌아온 뒤 다시" % self.state)
                elif w[0] in "0123" and len(w[0]) == 1:
                    self.off[int(w[0])] = float(np.clip(self.off[int(w[0])] + float(w[1]), -25.0, 25.0))
                    self._log(self.status())
                elif w[0] == "v":
                    self.speed_deg = float(np.clip(float(w[1]), 0.3, 6.0))
                    self._log(self.status())
                elif w[0] == "c":
                    self.press_ma = float(np.clip(float(w[1]), 100.0, 800.0))
                    self._log(self.status())
                elif w[0] == "t":
                    self.press_s = float(np.clip(float(w[1]), 0.3, 6.0))
                    self._log(self.status())
                elif w[0] == "z":
                    self.off[:] = 0.0
                    self._log(self.status())
                elif w[0] == "w":
                    self.save_aim()
                elif w[0] == "s":
                    print("[손보기] " + self.status(), flush=True)
                else:
                    print(self.HELP, flush=True)
            except (IndexError, ValueError):
                print(self.HELP, flush=True)

    def aim_now(self):
        a = self.ready8[:4].copy() if self.aim is None else self.aim.copy()
        a[0] += np.radians(self.off[0])
        return a

    def save_aim(self):
        """지금 준비 자세 (J0 오프셋 포함) 를 거쳐 갈 자세로. 오프셋 J0 은 0 으로 (자세에 들어갔으므로)."""
        self.aim = self.aim_now()
        self.off[0] = 0.0
        if self.aim_path:
            with open(self.aim_path, "w", encoding="utf-8") as f:
                json.dump({"aim_thumb_rad": [float(v) for v in self.aim], "aim_thumb_deg_sim": [round(float(v), 2) for v in np.degrees(self.aim)],
                           "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=1)
        self._log("거쳐 갈 자세 저장 (sim 각도 %s°)%s - 이제 p = 이 자세에서 J2 를 굽혀 누름" % (
            " ".join("%.1f" % v for v in np.degrees(self.aim)), (" -> " + self.aim_path) if self.aim_path else ""))

    def press_goal4(self):
        if self.aim is None:
            return self.push8[:4] + np.radians(self.off)
        g = self.aim.copy()
        g[0] += np.radians(self.off[0])
        g[1] += np.radians(self.off[1])
        g[2] = self.push8[2] + np.radians(self.off[2])                  # 굽힘 깊이 = 규칙 누르기와 같은 J2 (한계)
        g[3] += np.radians(self.off[3])
        return g

    def target(self, cur8):
        """지금 엄지·검지 목표 (rad 8) -> 다음 목표, 엄지 전류 상한."""
        with self._lock:
            if self.state == "press":
                self.t_press += 1
                if self.t_press * self.dt >= self.press_s:
                    self.state = "back"
            goal = self.push8.copy()
            if self.state == "press":
                goal[:4] = self.press_goal4()
            else:
                goal[:4] = self.aim_now()                               # J0 (엄지가 바라보는 방향) 오프셋은 준비 자세에도 바로 -> 눈으로 맞춘 뒤 p
            step = np.radians(self.speed_deg)
            nxt = cur8 + np.clip(goal - cur8, -step, step)
            if self.state == "back" and np.abs(nxt[:4] - goal[:4]).max() < 1e-3:
                self.state = "ready"
            return nxt, (self.press_ma if self.state == "press" else self.base_ma)


class DualRunner(PolicyRunner):
    """H2 (3rd sprint, 2026-11-27): 고정 3지 정책 π3 + 엄지·검지 누르기 정책 π2. env_h2.Grasp3PressH2Env 의 정책 step 을 옮긴 것.
    k < n_policy (604, 누르기 준비 자세 2 초 대기 끝까지): PolicyRunner 그대로 (π3 = policy.pt, 엄지·검지 = 참조).
    k >= n_policy: π3 는 계속 (진행도는 H1-hold 기준), 엄지·검지 목표 += π2 행동 x delta_rad (잔차 없음), n_end (684) 까지.
    pi2_action = "policy" (pi2.pt) / "zero" (멈춤) / "rule" (push_tip 쪽으로, sim 94 % 성공한 기준)."""

    def __init__(self, bundle_dir: str, device: str = "cpu", pi2_action: str = "policy"):
        super().__init__(bundle_dir, device)
        h = self.b["h2"]
        self.h2 = h
        self.pi2 = torch.jit.load(os.path.join(bundle_dir, "pi2.pt"), map_location=device).eval() if pi2_action == "policy" else None
        self.pi2_action = pi2_action
        self.n_end = int(h["n_end"])
        self.delta_rad = float(h["delta_rad"])
        self.push_tip_ti = np.asarray(h["push_tip_ti"], dtype=np.float64)
        self.tuner = None                                                # 누르기 손보기 (run_policy_core --press-tune): 넘겨받을 때 만든다
        self.tune_kw = None
        self.aim = None                                                  # --press-aim: 규칙 엄지가 거쳐 갈 엄지 자세 (rad 4). 먼저 이 자세로, 그다음 J2 를 굽혀 누름
        self.aim_reached = False

    @property
    def done(self) -> bool:
        if self.tuner is not None:
            return self.tuner.quit
        return self.k >= self.n_end

    def step(self, q, qd, cur_ma, tactile, tactile_kind="hpa", action=None):
        if self.k < self.n_policy:
            return super().step(q, qd, cur_ma, tactile, tactile_kind, action)
        if self.tune_kw is not None:
            return self._tune_step(q, qd, cur_ma, tactile, tactile_kind)
        obs3 = self.observe(q, qd, cur_ma, tactile, tactile_kind)       # π3 관측 111 (진행도 = H1-hold 기준), 이력 갱신
        hist = self.hist.reshape(-1)
        nt = 80 + self.n_tact
        prog2 = np.clip((self.k - self.n_policy) / max(1, self.n_end - self.n_policy), 0.0, 1.0)
        obs2 = np.clip(np.nan_to_num(np.concatenate([obs3[:nt], [prog2], self.prev_action[:8]])), -20.0, 20.0)
        self.last_obs2 = obs2
        if action is not None:                                           # 행동을 주면 (20 개: 엄지·검지 8 + 3지 12) 그대로
            a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            a2, a3 = a[:8], a[8:20]
        else:
            with torch.no_grad():
                a3 = self.policy(torch.tensor(np.concatenate([obs3, hist]), dtype=torch.float32, device=self.device)[None])[0].cpu().numpy().astype(np.float64)
                if self.pi2_action == "policy":
                    a2 = self.pi2(torch.tensor(np.concatenate([obs2, hist]), dtype=torch.float32, device=self.device)[None])[0].cpu().numpy().astype(np.float64)
                elif self.pi2_action == "rule":
                    goal = self.push_tip_ti.copy()
                    if self.aim is not None:                             # 거쳐 갈 자세 먼저 (1° 안), 그다음 J2 만 굽힘
                        if not self.aim_reached:
                            goal[:4] = self.aim
                            self.aim_reached = bool(np.abs(self.hand_target[:4] - self.aim).max() < np.radians(1.0))
                        else:
                            goal[:4] = self.aim
                            goal[2] = self.push_tip_ti[2]
                    a2 = (goal - self.hand_target[:8]) / self.delta_rad
                else:
                    a2 = np.zeros(8)
            a2, a3 = np.clip(a2, -1.0, 1.0), np.clip(a3, -1.0, 1.0)
        ema = float(self.b["action_ema"])
        used3 = ema * a3 + (1.0 - ema) * self.act_used[8:]
        self.act_used = np.concatenate([a2, used3])
        kk = min(self.k + 1, self.n_act)                                 # π3 참조: H1-hold 표 (딸깍 램프 뒤는 마지막 자세)
        tgt = self.hand_target.copy()
        tgt[8:] = self.ref[kk][8:] + used3 * float(self.b["residual_max_click_rad"])
        tgt[:8] = self.hand_target[:8] + a2 * self.delta_rad
        self.hand_target = np.clip(tgt, self.lower, self.upper)
        self.prev_action = np.concatenate([a2, a3])
        ma = self.last_ma.copy()
        ma[:4] = float(self.b["thumb_current_ma"])
        self.k += 1
        return self.hand_target.copy(), ma

    def _tune_step(self, q, qd, cur_ma, tactile, tactile_kind):
        """손보기: 3지 = π3 (n_end 까지, 그 뒤 마지막 목표 그대로), 엄지·검지 = PressTuner."""
        if self.tuner is None:
            kw = dict(self.tune_kw)
            aim_path = kw.pop("aim_path", None)
            self.tuner = PressTuner(self.hand_target[:8].copy(), self.push_tip_ti, float(self.b["step_dt"]),
                                    lower4=self.lower[:4], upper4=self.upper[:4], **kw)
            self.tuner.aim_path = aim_path
            if self.aim is not None:
                self.tuner.aim = self.aim.copy()
            print("\n[손보기] 넘겨받음 - 피펫을 쥔 채 기다린다. 엄지 준비 자세 %s°\n%s\n[손보기] %s" % (
                " ".join("%.0f" % v for v in np.degrees(self.tuner.ready8[:4])), PressTuner.HELP, self.tuner.status()), flush=True)
        obs3 = self.observe(q, qd, cur_ma, tactile, tactile_kind)
        tgt = self.hand_target.copy()
        if self.k < self.n_end - 1:                                      # π3 는 학습한 4 초만
            with torch.no_grad():
                a3 = self.policy(torch.tensor(np.concatenate([obs3, self.hist.reshape(-1)]), dtype=torch.float32, device=self.device)[None])[0].cpu().numpy().astype(np.float64)
            a3 = np.clip(a3, -1.0, 1.0)
            ema = float(self.b["action_ema"])
            used3 = ema * a3 + (1.0 - ema) * self.act_used[8:]
            self.act_used = np.concatenate([np.zeros(8), used3])
            tgt[8:] = self.ref[min(self.k + 1, self.n_act)][8:] + used3 * float(self.b["residual_max_click_rad"])
            self.prev_action = np.concatenate([np.zeros(8), a3])
            self.k += 1
        tgt[:8], thumb_ma = self.tuner.target(self.hand_target[:8])
        self.hand_target = np.clip(tgt, self.lower, self.upper)
        ma = self.last_ma.copy()
        ma[:4] = thumb_ma
        return self.hand_target.copy(), ma


class SwitchRunner(PolicyRunner):
    """스킬 3 조각 (2026-12-01): π1 (3지 재파지, pi1.pt) -> n_policy (604, 누르기 준비 자세 2 초 대기 끝) 에서 π3 (3지 버티기, policy.pt) 로 바꾼다.
    엄지·검지 = 규칙 기반 누르기 (π2 = 참조 그대로). 참조·전류·넘겨 밀기 표는 π3 (H3, 684 step) 묶음 것 — π1 묶음 (639 step) 과 겹치는 구간은 같다.
    진행도 관측만 정책마다 학습 때 기준이 다르다: π1 = switch.pi1_n_act (639), π3 = n_act (684)."""

    def __init__(self, bundle_dir: str, device: str = "cpu", pi2_action: str = "rule"):
        super().__init__(bundle_dir, device)
        sw = self.b["switch"]
        self.pi3 = self.policy
        self.pi1 = torch.jit.load(os.path.join(bundle_dir, sw.get("pi1_file", "pi1.pt")), map_location=device).eval()
        self.pi1_n_act = int(sw["pi1_n_act"])
        self.k_switch = int(sw.get("k_switch", self.n_policy))           # 2026-12-01: 564 (누르기 준비 자세 도착) 로 당길 수 있다. 기본 604
        self.pi2_action = "zero" if pi2_action == "zero" else "rule"    # zero = 누르지 않음 (2026-12-01 사용자): 엄지·검지는 전환 직전 목표·전류 그대로
        self.ti_hold = None

    def step(self, q, qd, cur_ma, tactile, tactile_kind="hpa", action=None):
        first = self.k < self.k_switch
        self.policy = self.pi1 if first else self.pi3
        self.prog_n_act = self.pi1_n_act if first else self.n_act
        tgt, ma = super().step(q, qd, cur_ma, tactile, tactile_kind, action)
        if self.pi2_action == "zero":
            if first:
                self.ti_hold = (tgt[:8].copy(), ma[:8].copy())           # 마지막 = 전환 직전 (누르기 준비 자세)
            else:
                tgt[:8], ma[:8] = self.ti_hold
                self.hand_target = tgt.copy()
        return tgt, ma


class ChainRunner(DualRunner):
    """체인 3 조각 (2026-12-03): 기준 동작 (쥐기·들기, k < k0 124) -> π1 (H1q4: 손 20 관절 목표 변화량, pi1.pt) -> π3 ∥ π2 (DualRunner 그대로).
    env_h1q.Grasp3PressH1qEnv (+ env.py action_mode delta) 와 scripts/h1q_end_snapshots.py 의 넘겨주기를 옮긴 것.
      π1 구간 (k0 <= k < k_end - 1): 관측 119 (직전 행동 20, 진행도 = (k - k0) / (chain.pi1_n_act - k0)), 저역 통과 action_ema,
        목표 += 행동 x delta_max_rad (관절 한계로 자름), 그 뒤 끝 squeeze_s 초 동안 3지 목표를 ref[n_policy+1] ± rmax, 엄지·검지를 q_goal ± ti_rmax 로 선형으로 조임.
        전류 상한 = chain.ma_fix (기준 동작 π1 구간의 관절별 최대, 시각에 따라 안 바뀜).
      넘겨주기 (π1 이 k_end - 2 에서 마지막 행동을 낸 뒤): 시각을 n_policy (604) 로 옮기고, 3지 직전 행동·저역 통과 값 = (π1 3지 목표 − ref[n_policy+1]) / 0.3 (±1 로 자름),
        엄지·검지 칸 0, 손 목표·관절 이력은 그대로 (sim 저장본 snap_end_* 와 같은 규칙).
      π3 ∥ π2 구간 (n_policy <= k < n_end): DualRunner.step (π3 = policy.pt 잔차, π2 = pi2.pt 적분, 엄지 전류 thumb_current_ma).
    k 는 기준 동작의 시각표 번호라 넘겨줄 때 건너뛴다 (실제 step 수 = (k_end - 1 - k_start) + (n_end - n_policy))."""

    def __init__(self, bundle_dir: str, device: str = "cpu", pi2_action: str = "policy"):
        super().__init__(bundle_dir, device, pi2_action)
        c = self.b["chain"]
        self.chain = c
        self.pi3 = self.policy
        self.pi1 = torch.jit.load(os.path.join(bundle_dir, c.get("pi1_file", "pi1.pt")), map_location=device).eval()
        self.pi1_n_act, self.k_end = int(c["pi1_n_act"]), int(c["k_end"])
        self.k_full, self.n_sq = int(c["k_full"]), float(c["n_squeeze"])
        self.sq_rmax, self.sq_ti_rmax = float(c["squeeze_rmax"]), float(c["squeeze_ti_rmax"])
        self.q_goal, self.ma_fix = np.asarray(c["q_goal"], dtype=np.float64), np.asarray(c["ma_fix"], dtype=np.float64)
        self.delta_max, self.pi1_ema, self.pi3_rmax = float(c["delta_max_rad"]), float(c["pi1_action_ema"]), float(c["pi3_rmax"])
        assert self.k0 < self.k_end - 1 < self.n_policy

    def reset(self):
        super().reset()
        self.handed_over = False
        self.act_lo = 8                                                  # 기준 동작·π3 구간 관측의 직전 행동 = 3지 12 (π3 묶음). π1 구간만 20

    @property
    def n_steps(self) -> int:                                           # 실제 루프 step 수 (쥐기 시작부터)
        return (self.k_end - 1 - self.k_start) + (self.n_end - self.n_policy)

    def step(self, q, qd, cur_ma, tactile, tactile_kind="hpa", action=None):
        if self.k < self.k0:                                             # 기준 동작 (쥐기·들기)
            return PolicyRunner.step(self, q, qd, cur_ma, tactile, tactile_kind, action)
        if self.k >= self.n_policy:                                      # π3 ∥ π2
            return DualRunner.step(self, q, qd, cur_ma, tactile, tactile_kind, action)
        # π1 (env_h1q + env.py delta)
        self.act_lo, self.prog_n_act = 0, self.pi1_n_act
        obs = self.observe(q, qd, cur_ma, tactile, tactile_kind)
        self.act_lo, self.prog_n_act = 8, self.n_act
        if action is None:
            x = torch.tensor(np.concatenate([obs, self.hist.reshape(-1)]), dtype=torch.float32, device=self.device)[None]
            with torch.no_grad():
                action = self.pi1(x)[0].cpu().numpy().astype(np.float64)
        a = np.clip(np.asarray(action, dtype=np.float64)[:20], -1.0, 1.0)
        raw = a.copy()
        k = self.k
        if k > self.k0 and self.pi1_ema < 1.0:
            a = self.pi1_ema * a + (1.0 - self.pi1_ema) * self.act_used
        self.act_used = a
        tgt = np.clip(self.hand_target + a * self.delta_max, self.lower, self.upper)
        s = np.clip((k + 1.0 - (self.k_full - self.n_sq)) / self.n_sq, 0.0, 1.0) if self.n_sq > 0 else 0.0
        if self.n_sq > 0:
            ref3 = self.ref[self.n_policy + 1][8:]
            w = (1.0 - s) * 3.2 + s * self.sq_rmax
            tgt[8:] = np.maximum(np.minimum(tgt[8:], ref3 + w), ref3 - w)
            if self.sq_ti_rmax > 0.0:
                g2 = self.q_goal[:8]
                w2 = (1.0 - s) * 3.2 + s * self.sq_ti_rmax
                tgt[:8] = np.maximum(np.minimum(tgt[:8], g2 + w2), g2 - w2)
        self.hand_target = tgt
        self.prev_action = raw
        self.pi1_raw = raw                                               # π1 이 낸 행동 (넘겨주기로 prev_action 이 바뀌어도 남김, sim 대조·로그용)
        ma = self.ma_fix.copy()
        self.last_ma = ma.copy()
        self.k += 1
        if self.k >= self.k_end - 1:                                     # 넘겨주기 (h1q_end_snapshots.py 와 같은 규칙)
            a3 = np.clip((self.hand_target[8:] - self.ref[self.n_policy + 1][8:]) / self.pi3_rmax, -1.0, 1.0)
            self.handover_clip = bool((np.abs((self.hand_target[8:] - self.ref[self.n_policy + 1][8:]) / self.pi3_rmax) > 1.0).any())
            self.act_used = np.concatenate([np.zeros(8), a3])
            self.prev_action = np.concatenate([np.zeros(8), a3])
            self.k = self.n_policy
            self.handed_over = True
        return self.hand_target.copy(), ma


class P4GPressRunner(PolicyRunner):
    """P4G 4지 정책 + 엄지 누르기 (2026-12-10 사용자: 규칙 엄지가 버튼 윗면을 못 누르던 문제 -> 실기에서 엄지 누르기를 같이 손본다).

    넘겨받기 (start_from, k 564) 뒤:
      - 검지~소지 = P4G 정책 (PolicyRunner.step), n_act (684) 까지 6 초. 그 뒤는 마지막 목표 그대로
      - 엄지 = PressTuner: 대기 2 초는 준비 자세 (+ J0 오프셋), k = n_policy (604) 에 자동으로 한 번 누름
        (push_tip 쪽으로 speed_deg °/step, press_ma, press_s 초) -> 준비 자세로 돌아감
      - mode "rule": 자동 한 번만 (press_s 기본 = 4 s = sim 외력 구간), 끝 = k 684
        mode "tune": 자동 한 번 뒤에도 끝내지 않고 터미널 명령 (PressTuner.HELP) 으로 다시 누름, 끝 = q
    freeze_thumb_obs: sim 학습 때 엄지는 준비 자세에 가만히 있고 외력이 이젝터를 눌렀다. 그래서 누르기 동안 정책 관측의
      엄지 관절각·속도·전류·촉각 (채널 0-2) 은 누르기 직전 값으로 고정해 넣는다 (정책이 본 적 없는 엄지 움직임을 안 보게).
      정책 관측의 손 목표도 엄지는 준비 자세 그대로 (실제 엄지 명령은 반환값에만)."""

    def __init__(self, bundle_dir: str, device: str = "cpu", mode: str = "rule", tune_kw: dict | None = None,
                 aim=None, freeze_thumb_obs: bool = True):
        super().__init__(bundle_dir, device)
        assert self.b.get("act_four_only", False), "P4G (4지) 묶음이 아니다"
        assert mode in ("rule", "tune")
        self.mode, self.freeze, self.aim0 = mode, freeze_thumb_obs, aim
        self.tune_kw = dict(tune_kw or {})
        self.push4 = np.asarray(self.b["push_tip_rad"], dtype=np.float64)[:4]
        self.tuner = None

    def start_from(self, hand_target, **kw):
        super().start_from(hand_target, **kw)
        kw_t = dict(self.tune_kw)
        aim_path = kw_t.pop("aim_path", None)
        log_path = kw_t.pop("log_path", None)
        kw_t.setdefault("press_s", (self.n_act - self.n_policy) * float(self.b["step_dt"]))
        kw_t.setdefault("base_ma", float(self.ref_ma[min(self.k + 1, self.n_act)][0]))
        ht = self.hand_target
        self.tuner = PressTuner(ht[:8].copy(), np.concatenate([self.push4, ht[4:8]]), float(self.b["step_dt"]),
                                lower4=self.lower[:4], upper4=self.upper[:4], log_path=log_path, **kw_t)
        self.tuner.aim_path = aim_path
        if self.aim0 is not None:
            self.tuner.aim = np.asarray(self.aim0, dtype=np.float64).copy()
        self.thumb_cmd = ht[:4].copy()
        self.frozen = None
        self.hold_tgt, self.hold_ma = None, None
        if self.mode == "tune":
            print("[손보기] P4G: 4지 정책 6 초, 엄지는 2 초 뒤 자동으로 한 번 누름. 그 뒤 명령으로 다시\n" + PressTuner.HELP + "\n[손보기] " + self.tuner.status(), flush=True)

    @property
    def done(self) -> bool:
        if self.mode == "tune":
            return self.tuner is not None and self.tuner.quit
        return self.k >= self.n_act

    def command(self, line: str):
        """터미널 한 줄 (tune 모드). 다른 스레드에서 불러도 된다."""
        if self.tuner is not None:
            self.tuner.command(line)

    def step(self, q, qd, cur_ma, tactile, tactile_kind="hpa", action=None):
        """센서 -> (손 목표 rad 20, 전류 상한 mA 20). 엄지 4 칸도 채워 돌려준다 (그대로 손에 보내면 된다)."""
        assert self.tuner is not None, "start_from 을 먼저"
        q, qd, cur = (np.asarray(v, dtype=np.float64).copy() for v in (q, qd, cur_ma))
        tact = np.asarray(tactile, dtype=np.float64).copy()
        k = self.k
        if self.freeze:
            if k < self.n_policy or self.frozen is None:
                self.frozen = (q[:4].copy(), cur[:4].copy(), tact[:3].copy())
            else:
                q[:4], cur[:4], tact[:3] = self.frozen
                qd[:4] = 0.0
        if k < self.n_act:
            tgt, ma = super().step(q, qd, cur, tact, tactile_kind, action)
            self.hold_tgt, self.hold_ma = tgt.copy(), ma.copy()
        else:                                                            # 정책 6 초 끝: 4지는 마지막 목표 그대로
            tgt, ma = self.hold_tgt.copy(), self.hold_ma.copy()
        if k == self.n_policy and self.tuner.state == "ready":          # 학습 때 외력이 걸리던 시각에 자동으로 한 번
            self.tuner.command("p")
        nxt, thumb_ma = self.tuner.target(np.concatenate([self.thumb_cmd, tgt[4:8]]))
        self.thumb_cmd = np.clip(nxt[:4], self.lower[:4], self.upper[:4])
        out, ma = tgt.copy(), ma.copy()
        out[:4], ma[:4] = self.thumb_cmd, thumb_ma
        return out, ma


def start_console(runner):
    """tune 모드: 터미널 입력을 받아 runner.command 로 넘기는 스레드 (데몬)."""
    def loop():
        while not runner.done:
            try:
                runner.command(input())
            except EOFError:
                return
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return th


def make_runner(bundle_dir: str, device: str = "cpu", pi2_action: str = "policy"):
    """묶음에 chain 이 있으면 ChainRunner (기준 동작 -> π1 -> π3 ∥ π2), h2 가 있으면 DualRunner, switch 가 있으면 SwitchRunner (π1 -> π3), 아니면 PolicyRunner."""
    with open(os.path.join(bundle_dir, "bundle.json"), encoding="utf-8") as f:
        b = json.load(f)
    if "chain" in b:
        return ChainRunner(bundle_dir, device, pi2_action)
    if "h2" in b:
        return DualRunner(bundle_dir, device, pi2_action)
    if "switch" in b:
        return SwitchRunner(bundle_dir, device, pi2_action)
    return PolicyRunner(bundle_dir, device)
