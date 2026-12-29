"""재파지 residual (RG, 2026-12-22). 계획서: 재파지 정책 계획서 (artifact 7cXMCb1BRjNPi5EEJa8y1P). 설정·시각표는 rg_cfg.py.

RGRuleEnv = 거치대부터 규칙만. RGEnv = 고리 뗀 직후 저장본에서 시작, 정책 5 s, (rg_tail) 다음 규칙 동작까지.
손 목표 = 기준 동작 + w(t) x 행동 x 0.3 rad. w 는 정책 끝에서 0 -> 넘기는 손 목표는 학습 결과와 상관없이 규칙 grasp4.
"""
from __future__ import annotations

import torch

from pipet_regrasp.click import pipette_in_palm, quat_apply
from pipet_regrasp.demo import smooth

from .env import Grasp3PressEnv
from .env_h3 import Grasp3PressH3Env
from .env_insert import Grasp3PressInsertEnv
from .rg_cfg import RG_MARKS, T_POL, T_START


class RGRuleEnv(Grasp3PressInsertEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.hist = torch.zeros(self.num_envs, cfg.hist_len, 40, device=self.device)

    _hist_update = Grasp3PressEnv._hist_update                           # 관절각·목표만 (촉각 없음, 실행기와 같은 모양)


class RGEnv(Grasp3PressH3Env, RGRuleEnv):

    def __init__(self, cfg, render_mode=None, **kwargs):
        snap = torch.load(cfg.h2_snapshot, map_location="cpu")
        cfg.h3_k_start = int(snap["k"])
        super().__init__(cfg, render_mode, **kwargs)
        dev, N, dt = self.device, self.num_envs, self.step_dt
        self.k_pol, self.k_ready = self.k_of(T_POL), self.k_of(RG_MARKS["ready"])
        assert self.k_start == self.k_of(T_START), "저장본 시각이 index_out2 끝이 아니다"
        self.arm_stop = self.k_ready * cfg.decimation - self.ext0         # 팁 위에서 멈춘다 (내려가지 않음)
        self.n_hold, self.n_noz = int(round(cfg.rg_hold_s / dt)), int(round(cfg.rg_noz_hold_s / dt))
        self.k_end = self.k_ready + self.n_noz if cfg.rg_tail else self.k_pol
        assert self.k_end < self.n_policy
        win = torch.zeros(self.n_act + 2, device=dev)
        a, b = cfg.rg_fade_s
        for k in range(self.k_start + 1, self.k_pol + 1):
            left = (self.k_pol - k) * dt
            win[k] = 1.0 if left >= a else (0.0 if left <= b else smooth((left - b) / (a - b)))
        self.win = win
        if getattr(cfg, "rg_pinky_ma", None):                            # 참조 전류표를 고치므로 배포 묶음 (ref_ma) 에도 그대로 들어간다
            assert self.has_ref_ma
            self.ref_ma[self.k_start:self.k_pol + 1, 16:20] = self.ref_ma[self.k_start:self.k_pol + 1, 16:20].clamp(max=float(cfg.rg_pinky_ma))
            print("[RG] 새끼 전류 상한 %g mA (정책 구간)" % cfg.rg_pinky_ma)
        self.snap["tact_obs"][:] = 0.0
        full, n = self.snap, self.n_snap
        nt = int(n * 0.85)
        self.snaps = {"train": {k: v[:nt] for k, v in full.items() if v.dim() and len(v) == n}, "eval": {k: v[nt:] for k, v in full.items() if v.dim() and len(v) == n}}
        self.snap, self.n_snap = self.snaps["train"], nt
        self.eval_mode, self.level, self.rate_ema, self.rate_n = False, 0, 0.0, 0
        z = lambda *s, d=torch.float32: torch.zeros(N, *s, device=dev, dtype=d)   # noqa: E731
        self.pose_cnt, self.pose_cnt5, self.noz_cnt = (z(d=torch.long) for _ in range(3))
        self.pose_ok, self.pose_ok5 = z(d=torch.bool), z(d=torch.bool)
        self.pol_mm, self.pol_deg, self.pol_qerr = (torch.full((N,), float("nan"), device=dev) for _ in range(3))
        self.H_pol, self.i2t_pol = z(), z()
        self.cut = torch.full((N,), 10 ** 9, dtype=torch.long, device=dev)      # rg_desync: 이 step 에서 자른다 (첫 에피소드만)
        self.g_e, self.g_th = z() + 1e3, z() + 180.0
        self.center = torch.tensor(cfg.rg_center, device=dev)
        self._zax = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
        self.has_pose_target = True
        if cfg.rg_friction != (1.0, 1.0):
            self.set_friction(pipette=torch.empty(N).uniform_(*cfg.rg_friction))
        self.rg_ready = True
        print("[RG] 시작 학습 %d / 평가 %d, step %d -> 정책 끝 %d (%.1f s) -> 끝 %d, 목표 %s %s, 노즐 중심 %s" % (
            nt, n - nt, self.k_start, self.k_pol, (self.k_pol - self.k_start) * dt, self.k_end, cfg.pose_target_p, cfg.pose_target_q, cfg.rg_center))

    def _k0(self):
        return getattr(self, "k_start", None) or super()._k0()

    def set_eval(self, on: bool):
        self.eval_mode = bool(on)
        self.snap = self.snaps["eval" if on else "train"]
        self.n_snap = len(self.snap["joint_pos"])

    # ---------- 행동 ----------
    def _pre_physics_step(self, actions):
        w = self.win[(self.episode_length_buf + 1).clamp(max=len(self.win) - 1)]
        super()._pre_physics_step(actions.clamp(-1.0, 1.0) * w[:, None])

    def heat_H(self):
        h = super().heat_H()
        return torch.where(self.episode_length_buf > self.k_pol, self.H_pol, h) if hasattr(self, "rg_ready") else h

    # ---------- 판정 ----------
    def _get_dones(self):
        c, k = self.cfg, self.episode_length_buf
        rp, rq = pipette_in_palm(self)
        mm = torch.nan_to_num((rp - self.pose_tp).norm(dim=-1) * 1e3, nan=1e3)
        deg = torch.nan_to_num(torch.rad2deg(2.0 * torch.acos((rq * self.pose_tq).sum(-1).abs().clamp(max=1.0))), nan=180.0)
        tol = c.rg_tols[c.rg_eval_level if self.eval_mode else self.level]
        pol = k <= self.k_pol
        cnt = lambda n, ok: torch.where(pol, torch.where(ok, n + 1, torch.zeros_like(n)), n)   # noqa: E731
        self.pose_cnt, self.pose_cnt5 = cnt(self.pose_cnt, (mm < tol[0]) & (deg < tol[1])), cnt(self.pose_cnt5, (mm < 5.0) & (deg < 5.0))
        at = k == self.k_pol
        if bool(at.any()):
            self.pol_p = torch.where(at[:, None], rp, getattr(self, "pol_p", rp))   # 정책 끝 손 안 자세 (평가 기록)
            self.pol_q = torch.where(at[:, None], rq, getattr(self, "pol_q", rq))
            self.pol_hq = torch.where(at[:, None], self.hand_q, getattr(self, "pol_hq", self.hand_q))      # 넘길 때 손 실제 관절각
            self.pose_ok = torch.where(at, self.pose_cnt >= self.n_hold, self.pose_ok)
            self.pose_ok5 = torch.where(at, self.pose_cnt5 >= self.n_hold, self.pose_ok5)
            self.pol_mm, self.pol_deg = torch.where(at, mm, self.pol_mm), torch.where(at, deg, self.pol_deg)
            self.pol_qerr = torch.where(at, torch.rad2deg((self.hand_q - self.ref[self.k_pol]).abs().max(-1).values), self.pol_qerr)
            self.H_pol = torch.where(at, super().heat_H(), self.H_pol)
            i2 = self.ep_t2_j.sum(-1) * (c.tau_ref_nm / 1.125) ** 2 * self.step_dt        # Σ_관절 I² dt [A²s], I = τ / 1.125
            self.i2t_pol = torch.where(at, i2, self.i2t_pol)
        p, q = self.nozzle_in_base()
        self.g_e = torch.nan_to_num((p[:, :2] - self.center).norm(dim=-1) * 1e3, nan=1e3).clamp(max=1e3)
        self.g_th = torch.nan_to_num(torch.rad2deg(torch.acos(quat_apply(q, self._zax)[:, 2].clamp(-1.0, 1.0))), nan=180.0)
        noz = (k > self.k_ready) & (self.g_e < c.rg_noz_mm) & (self.g_th < c.rg_noz_deg)
        self.noz_cnt = torch.where(noz, self.noz_cnt + 1, torch.zeros_like(self.noz_cnt))
        ff = self.finger_force()
        self.force_over = torch.where((ff > c.max_finger_force_n).any(-1) & pol, self.force_over + self.step_dt, torch.zeros_like(self.force_over))
        bad = ~torch.isfinite(self.robot.data.joint_pos.torch).all(-1) | ~torch.isfinite(rp).all(-1)
        dropped, tilted, forced = rp.norm(dim=-1) > 0.2, pol & (deg > c.rg_fail_deg), (self.force_over > c.max_force_s) | bad
        self.fail_reason = torch.where(dropped, 1, torch.where(tilted, 2, torch.where(forced, 3, 0)))
        self.failed = dropped | tilted | forced
        end = k >= self.k_end
        self.success = end & ~self.failed & ((self.noz_cnt >= self.n_noz) if c.rg_tail else self.pose_ok)
        self.click_done = end
        self.fail_in_click = torch.zeros_like(self.failed)
        self.force_finger = torch.where(forced, ff.argmax(-1), self.force_finger)
        term = self.failed | end
        return term, (k >= self.cut) & ~term

    def _pose_update(self, rp, rq):
        super()._pose_update(rp, rq)
        self.pose_on = self.pose_on * (self.episode_length_buf <= self.k_pol).float()      # 자세 보상은 정책 구간만

    def _get_observations(self):
        obs = super()._get_observations()
        ff = torch.nan_to_num(self.finger_force()).clamp(max=20.0) * 0.1
        obs["priv"] = torch.cat([obs["priv"], ff], dim=-1)               # teacher 특권: 손가락별 접촉력 5 (피펫 자세는 이미 있다)
        return obs

    # ---------- 끝·시작 ----------
    def eval_extra(self, ids):
        alive = self.fail_reason[ids] == 0
        nan = torch.full_like(self.g_e[ids], float("nan"))
        w = lambda x: torch.where(alive, x[ids], nan)                    # noqa: E731
        out = {"g_pol_mm": self.pol_mm[ids], "g_pol_deg": self.pol_deg[ids], "g_qerr_deg": self.pol_qerr[ids], "g_ok10": self.pose_ok[ids].float(),
               "g_ok5": self.pose_ok5[ids].float(), "g_H": self.H_pol[ids], "g_i2t": self.i2t_pol[ids], "g_ok_alive": alive.float()}
        if self.cfg.rg_tail:
            out.update({"g_noz_mm": w(self.g_e), "g_noz_deg": w(self.g_th), "g_ok_conn": self.success[ids].float()})
        return out

    def _hand_dr(self, ids):
        """12-28: 손 모터 감쇠 (늦게 따라옴)·안쪽 마찰을 env 마다 다르게 (cfg rg_hand_kd, rg_hand_jf). 저장본 dr_* 이 덮어쓰지 않게 여기서 따로 뽑는다."""
        c = self.cfg
        if (c.rg_hand_kd is None and c.rg_hand_jf is None) or not len(ids):
            return
        rnd = lambda r: torch.empty(len(ids), 20, device=self.device).uniform_(*r)      # noqa: E731
        if c.rg_hand_kd is not None:
            act, kd = self.robot.actuators["hand"], rnd(c.rg_hand_kd)
            self.robot.write_joint_damping_to_sim_index(damping=kd, joint_ids=self.hand_idx, env_ids=ids)
            if not hasattr(self, "_kd_col"):
                hi, ji = [int(i) for i in self.hand_idx], act.joint_indices
                ji = list(range(self.robot.num_joints))[ji] if isinstance(ji, slice) else [int(i) for i in ji]
                self._kd_col = torch.tensor([ji.index(i) for i in hi], device=self.device)
            act.damping[ids[:, None], self._kd_col[None]] = kd           # applied_torque (전류·발열 지표) 계산에도 같은 값
        if c.rg_hand_jf is not None:
            jf = rnd(c.rg_hand_jf)
            self.robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=jf, joint_dynamic_friction_coeff=jf * 0.8, joint_ids=self.hand_idx, env_ids=ids)

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ready, log = hasattr(self, "rg_ready"), {}
        if ready and len(ids):
            j = ids[self.ep_steps[ids] > 0]
            if len(j):
                got = j[torch.isfinite(self.pol_mm[j])]
                med = lambda x: float(x.median()) if x.numel() else float("nan")      # noqa: E731
                log = {"task/rg_pol_mm": med(self.pol_mm[got]), "task/rg_pol_deg": med(self.pol_deg[got]), "task/rg_qerr_deg": med(self.pol_qerr[got]),
                       "task/rg_pose_ok": float(self.pose_ok[j].float().mean()), "task/rg_pose_ok5": float(self.pose_ok5[j].float().mean()),
                       "task/rg_i2t": med(self.i2t_pol[got]), "task/rg_level": float(self.level)}
                if self.cfg.rg_tail:
                    log["task/rg_noz_mm"] = med(self.g_e[j[self.fail_reason[j] == 0]])
                if not self.eval_mode:
                    w = min(1.0, len(j) / max(1.0, float(self.num_envs)))
                    self.rate_ema += w * (float(self.pose_ok[j].float().mean()) - self.rate_ema)
                    self.rate_n += len(j)
                    if self.rate_ema > self.cfg.rg_up_rate and self.rate_n > 3 * self.num_envs and self.level + 1 < len(self.cfg.rg_tols):
                        self.level, self.rate_ema, self.rate_n = self.level + 1, 0.0, 0
                        print("[RG] 난이도 올림: %s" % (self.cfg.rg_tols[self.level],), flush=True)
        super()._reset_idx(env_ids)
        if not ready:
            return
        if log and "log" in self.extras:
            self.extras["log"].update(log)
        self._hand_dr(ids)
        self.cut[ids] = 10 ** 9
        if self.cfg.rg_desync and not self.eval_mode and len(ids) == self.num_envs:        # 전체 reset (학습 시작, 평가 뒤)
            self.cut[:] = torch.randint(self.k_start + 1, self.k_end + 1, (self.num_envs,), device=self.device)
        self.relax_done[ids] = False                                     # H3 는 '고쳐 잡기' 뒤에서 시작해 True 로 두지만, 여기는 그 전이다
        self.ref_delta[ids], self.push_off[ids] = 0.0, 0.0
        for b in (self.pose_cnt, self.pose_cnt5, self.noz_cnt):
            b[ids] = 0
        self.pose_ok[ids], self.pose_ok5[ids] = False, False
        for b in (self.pol_mm, self.pol_deg, self.pol_qerr):
            b[ids] = float("nan")
