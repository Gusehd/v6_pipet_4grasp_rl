"""정책 한 step 계산 (torch + numpy 만). 관측 만들기 -> policy.pt -> 손 목표 [rad 20], 전류 상한 [mA 20].

deploy/policy_runner.py 의 PolicyRunner 를 그대로 옮긴 것 (계산은 한 글자도 안 바꿈). 다른 점 하나:
torch.set_num_threads(1) 을 여기서 부르지 않는다. 프로세스 전체에 걸려 SAM 같은 다른 torch 코드가 느려지기 때문이다. skills.py 가 정책이 도는 동안만 1 로 낮춘다.
고치지 말 것: 관측 순서·필터·시간표가 학습 환경과 짝이다. 고쳤으면 python -m pipet_skills.selftest 로 확인한다.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


class PolicyRunner:
    def __init__(self, bundle_dir: str, device: str = "cpu"):
        with open(os.path.join(bundle_dir, "bundle.json"), encoding="utf-8") as f:
            b = json.load(f)
        self.b = b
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
