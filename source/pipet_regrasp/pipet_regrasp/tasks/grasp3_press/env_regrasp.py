"""재파지 (G 계열, 2026-12-04): 팔은 팁 위에 고정, 손가락만 움직여 노즐을 목표 원 중심에. 계획서 = docs/plan_regrasp_1204.html

시작 = 규칙 동작의 'ready' (팁 위에서 살짝 풀었다 다시 쥔 직후) 저장본 가운데 잘 쥔 것 (scripts/regrasp_snapshots.py).
목표 = 명목 중심 (저장본 노즐 xy 의 중앙) + 반경 tgt_r 원판에서 뽑은 (dx, dy). tgt_r 은 성공률이 g_up_rate 를 넘으면 g_levels_mm 을 따라 넓어진다.
좌표: 로봇 받침이 기본 자리에 있을 때의 world (env_insert.nozzle_in_base). 팔 자세가 고정이라 손바닥 기준과는 일정한 회전만 다르다.
관측 = H1-hold 관측 + 남은 (dx, dy) 2 개. 촉각은 앞 과제와 같은 문턱의 0/1.
"""
from __future__ import annotations

import math

import torch

from pipet_regrasp.click import quat_apply

from .env_h3 import Grasp3PressH3Env
from .env_insert import Grasp3PressInsertEnv
from .regrasp_cfg import MARKS, RegraspEnvCfg

THR_MM = (1.0, 2.0, 3.0, 5.0)


class RegraspEnv(Grasp3PressH3Env, Grasp3PressInsertEnv):
    cfg: RegraspEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        snap = torch.load(cfg.h2_snapshot, map_location="cpu")
        cfg.h3_k_start = int(snap["k"])
        super().__init__(cfg, render_mode, **kwargs)
        dev, N = self.device, self.num_envs
        assert not cfg.g_check_ready or self.k_start == self.k_of(MARKS["ready"]), "저장본 시각이 지금 규칙 동작의 ready 와 다르다 - 저장본을 다시 만들 것"
        # 팔은 규칙 동작의 ready 자세에 세운다 (재파지·떼기·skill 2 내내). k_start 로 하면 skill 2 (k_start = 재파지 끝) 에서 팔이 규칙 동작의
        # 그 시각 (내려가는 중) 자세로 한 번에 움직여 피펫이 50 mm 떨어졌다 (12-07 smoke)
        self.arm_stop = self.k_of(MARKS["ready"]) * cfg.decimation - self.ext0
        self.n_short, self.n_hold = int(round(cfg.g_s / self.step_dt)), int(round(cfg.g_hold_s / self.step_dt))
        # 2026-12-07 (2nd sprint): 재파지 n_short 뒤 규칙 떼기 (엄지·검지 목표 -> 시작 때 3지 자세 g_h0, g_release_s) + 대기 (g_settle_s).
        # 떼는 동안에도 정책은 나머지 관절을 움직인다 (엄지·검지만 규칙이 덮어쓴다). 성공 = 끝 g_hold_s 동안 범위 안 -> 떼고 난 뒤에 판정
        self.n_rel, self.n_set = int(round(cfg.g_release_s / self.step_dt)), int(round(cfg.g_settle_s / self.step_dt))
        self.k_rel = self.k_start + self.n_short
        self.n_total = self.n_short + self.n_rel + self.n_set
        self.k_end = self.k_start + self.n_total
        assert self.k_end < self.n_policy
        # 저장본을 학습용 / 평가용으로 나눈다 (저장할 때 이미 섞었다)
        full, n = self.snap, self.n_snap
        nt = int(n * 0.85)
        self.snaps = {"train": {k: v[:nt] for k, v in full.items() if v.dim() and len(v) == n},
                      "eval": {k: v[nt:] for k, v in full.items() if v.dim() and len(v) == n}}
        self.snap, self.n_snap = self.snaps["train"], nt
        self.center = full["center"].to(dev)
        self.eval_mode = False
        self.level = int(cfg.g_level0)
        self.rate_ema, self.rate_n = 0.0, 0
        z = lambda *s: torch.zeros(N, *s, device=dev)                    # noqa: E731
        self.g_tgt, self.g_d, self.g_h0, self.g_d0 = z(2), z(2), z(20), z(2)
        self.g_e, self.g_th, self.g_dz, self.g_z0, self.g_e0 = z(), z(), z(), z(), z()
        self.g_min = torch.full((N,), 1e3, device=dev)
        self.g_in = torch.zeros(N, dtype=torch.bool, device=dev)
        self.g_streak = torch.zeros(N, len(THR_MM), dtype=torch.long, device=dev)
        self.g_cnt = torch.zeros(N, dtype=torch.long, device=dev)
        self.g_tin = torch.full((N,), float("nan"), device=dev)          # 처음으로 1 초 머문 때 [s]
        self._zax = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
        self.rel_from = torch.zeros(N, 8, device=dev)                    # 떼기 시작 때 엄지·검지 목표
        self.has_pose_target = True                                      # 평가 코드의 6DoF 자리에 (노즐 오차 mm, 기울기 deg) 를 넣는다 (_pose_update)
        self.g_ready = True
        print("[G] 시작 상태 학습 %d / 평가 %d 개, 시작 step %d, 에피소드 %d step, 성공 = 끝 %d step 동안 %.1f mm · %.1f deg 안, 명목 중심 %s mm, 행동 %d"
              % (nt, n - nt, self.k_start, self.n_total, self.n_hold, cfg.g_tol_mm, cfg.g_tol_deg, [round(float(x) * 1e3, 1) for x in self.center], cfg.action_space))

    def _k0(self):
        return getattr(self, "k_start", None) or super()._k0()

    # ---------- 목표 ----------
    @property
    def tgt_r(self):
        return (self.cfg.g_eval_r_mm if self.eval_mode else self.cfg.g_levels_mm[self.level]) * 1e-3

    def set_eval(self, on: bool):
        """train_eval 이 평가 앞뒤에 부른다: 평가용 시작 상태와 고정 반경. 부른 쪽이 바로 reset 한다."""
        self.eval_mode = bool(on)
        self.snap = self.snaps["eval" if on else "train"]
        self.n_snap = len(self.snap["joint_pos"])

    # ---------- 행동 ----------
    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        r = self.cfg.g_range_rad
        self.hand_target = torch.max(torch.min(self.hand_target, self.g_h0 + r), self.g_h0 - r)
        if self.n_rel > 0:                                               # 규칙 떼기: 엄지·검지 (손 관절 0-7) 목표를 g_h0 로 선형으로
            k1 = self.episode_length_buf + 1                             # 이번 행동이 만드는 step
            first = k1 == self.k_rel + 1
            if bool(first.any()):
                self.rel_from[first] = self.hand_target[first, 0:8]
            s_ = ((k1 - self.k_rel).float() / self.n_rel).clamp(0.0, 1.0)[:, None]
            on = (k1 > self.k_rel)[:, None]
            self.hand_target[:, 0:8] = torch.where(on, self.rel_from + (self.g_h0[:, 0:8] - self.rel_from) * s_, self.hand_target[:, 0:8])

    # ---------- 재기 ----------
    def _measure(self):
        p, q = self.nozzle_in_base()
        self.g_d = self.g_tgt - p[:, :2]                                 # 남은 (dx, dy) [m]: 노즐이 이만큼 더 가야 한다
        self.g_e = torch.nan_to_num(self.g_d.norm(dim=-1) * 1e3, nan=1e3).clamp(max=1e3)
        ax = quat_apply(q, self._zax)
        self.g_th = torch.nan_to_num(torch.rad2deg(torch.acos(ax[:, 2].clamp(-1.0, 1.0))), nan=180.0)
        self.g_dz = torch.nan_to_num((p[:, 2] - self.g_z0) * 1e3, nan=1e3)

    def _get_dones(self):
        k = self.episode_length_buf
        self._measure()
        c = self.cfg
        up = self.g_th < c.g_tol_deg
        self.g_in = (self.g_e < c.g_tol_mm) & up
        thr = torch.tensor(THR_MM, device=self.device)
        ok = (self.g_e[:, None] < thr) & up[:, None]
        self.g_streak = torch.where(ok, self.g_streak + 1, torch.zeros_like(self.g_streak))
        self.g_cnt = torch.where(self.g_in, self.g_cnt + 1, torch.zeros_like(self.g_cnt))
        self.g_min = torch.minimum(self.g_min, self.g_e)
        t = (k - self.k_start).float() * self.step_dt
        self.g_tin = torch.where(torch.isnan(self.g_tin) & (self.g_cnt >= self.n_hold), t, self.g_tin)
        ff = self.finger_force()
        self.force_over = torch.where((ff > c.max_finger_force_n).any(-1), self.force_over + self.step_dt, torch.zeros_like(self.force_over))
        bad = ~torch.isfinite(self.robot.data.joint_pos.torch).all(-1) | ~torch.isfinite(self.pip.data.root_pos_w.torch).all(-1)
        dropped, tilted, forced = self.g_dz.abs() > c.g_fail_z_mm, self.g_th > c.g_fail_tilt_deg, (self.force_over > c.max_force_s) | bad
        self.fail_reason = torch.where(dropped, 1, torch.where(tilted, 2, torch.where(forced, 3, 0)))
        self.failed = dropped | tilted | forced
        end = k >= self.k_end
        self.success = end & ~self.failed & (self.g_cnt >= self.n_hold)
        self.click_done = end
        self.fail_in_click = torch.zeros_like(self.failed)
        self.force_finger = torch.where(forced, ff.argmax(-1), self.force_finger)
        term = self.failed | end
        return term, torch.zeros_like(term)

    def _pose_update(self, rp, rq):
        self.pose_err_mm, self.pose_err_deg = self.g_e, self.g_th
        self.pose_on = torch.ones_like(self.g_e)
        self.ep_pose_mm += self.g_e
        self.ep_pose_deg += self.g_th
        self.ep_pose_in += self.g_in.float()
        self.ep_pose_n += 1.0

    # ---------- 관측 ----------
    def _get_observations(self):
        fresh = self.fresh.clone()
        if bool(fresh.any()):                                            # 이력의 촉각에도 이번 에피소드의 끊김을
            i = 40
            self.hist[fresh, :, i:i + self.n_tact] *= self.tact_keep[fresh][:, None, :]
        obs = super()._get_observations()
        self._measure()
        d = torch.nan_to_num((self.g_d * 100.0).clamp(-5.0, 5.0))        # 10 mm = 1
        if self.cfg.g_xy_once:                                           # 2026-12-07: 정책은 처음 받은 (dx, dy) 만 (오케스트레이터가 한 번 준다), 지금 남은 값은 특권
            d0 = torch.nan_to_num((self.g_d0 * 100.0).clamp(-5.0, 5.0))
            obs["policy"] = torch.cat([obs["policy"], d0], dim=-1)
            obs["critic"] = torch.cat([obs["critic"], d0, d], dim=-1)
            obs["priv"] = torch.cat([obs["priv"], d], dim=-1)
        else:
            obs["policy"] = torch.cat([obs["policy"], d], dim=-1)
            obs["critic"] = torch.cat([obs["critic"], d], dim=-1)
        ff = torch.nan_to_num(self.finger_force()).clamp(max=20.0) * 0.1
        obs["priv"] = torch.cat([obs["priv"], ff], dim=-1)               # teacher 특권: 손가락별 피펫 접촉력 5 (피펫 자세는 이미 있다)
        return obs

    # ---------- 끝·시작 ----------
    def eval_extra(self, ids):
        """평가용 에피소드 값 (reset 직전). 실패한 것은 거리 nan 이 아니라 성공 못 한 것으로만 센다."""
        alive = self.fail_reason[ids] == 0
        nan = torch.full_like(self.g_e[ids], float("nan"))
        out = {"g_end_mm": torch.where(alive, self.g_e[ids], nan), "g_end_deg": torch.where(alive, self.g_th[ids], nan),
               "g_min_mm": torch.where(alive, self.g_min[ids], nan), "g_start_mm": self.g_e0[ids], "g_time_s": self.g_tin[ids],
               "g_dz_mm": torch.where(alive, self.g_dz[ids].abs(), nan)}
        for j, th in enumerate(THR_MM):
            out["g_ok%d" % th] = (alive & (self.g_streak[ids, j] >= self.n_hold)).float()
        return out

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ready = hasattr(self, "g_ready")
        log = {}
        if ready and len(ids):
            ran = self.ep_steps[ids] > 0
            if bool(ran.any()):
                j = ids[ran]
                ok, alive = self.success[j].float(), self.fail_reason[j] == 0
                med = lambda x: float(x.median()) if x.numel() else float("nan")      # noqa: E731
                log = {"task/g_end_mm": med(self.g_e[j][alive]), "task/g_end_deg": med(self.g_th[j][alive]), "task/g_min_mm": med(self.g_min[j][alive]),
                       "task/g_start_mm": med(self.g_e0[j]), "task/g_level_mm": float(self.cfg.g_levels_mm[self.level])}
                if not self.eval_mode:                                   # 난이도: 끝난 에피소드 성공률의 이동 평균 (약 num_envs 개 평균)
                    w = min(1.0, len(j) / max(1.0, float(self.num_envs)))
                    self.rate_ema += w * (float(ok.mean()) - self.rate_ema)
                    self.rate_n += len(j)
                    if self.rate_ema > self.cfg.g_up_rate and self.rate_n > 3 * self.num_envs and self.level + 1 < len(self.cfg.g_levels_mm):
                        self.level += 1
                        self.rate_ema, self.rate_n = 0.0, 0
                        print("[G] 난이도 올림: 목표 반경 %.0f mm" % self.cfg.g_levels_mm[self.level], flush=True)
        super()._reset_idx(env_ids)
        if not ready:
            return
        if log and "log" in self.extras:
            self.extras["log"].update(log)
        n = len(ids)
        # 저장본 복원 (H3._restore) 이 끝난 뒤: 목표, 시작값
        self.g_h0[ids] = self.hand_target[ids]
        noz = self.snap["noz"][self.snap_id[ids]]
        r, a = self.tgt_r * torch.sqrt(torch.rand(n, device=self.device)), 2 * math.pi * torch.rand(n, device=self.device)
        self.g_tgt[ids] = self.center[None] + torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)
        self.g_z0[ids] = noz[:, 2]
        self.g_e0[ids] = (self.g_tgt[ids] - noz[:, :2]).norm(dim=-1) * 1e3
        self.g_d0[ids] = self.g_tgt[ids] - noz[:, :2]                   # 오케스트레이터가 처음 주는 (dx, dy) [m]
        self.g_min[ids] = 1e3
        self.g_streak[ids] = 0
        self.g_cnt[ids] = 0
        self.g_tin[ids] = float("nan")
