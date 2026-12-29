"""보상 항의 계산. 항 하나 = 함수 하나 (env 상태 -> (N,) 텐서, 가중치·부호 포함). 설계 (cfg.rewards) 에서 가중치가 0 인 항은 계산하지 않는다.

env 가 재 두는 값 (여기서는 읽기만): heat_acc / spread_acc (정책 step 동안의 토크 제곱 평균), inhand_w / inhand_v (손바닥 기준 피펫 각속도·속도),
ck_now_slip / ck_now_ok (딸깍 판정), act_rate / act_acc (행동 변화율·2 차 차분), success / click_done / failed (종료 판정), ep_steps.
항을 새로 만들 때: cfg.py 에 가중치를 넣고, 여기에 @term("이름", "가중치 이름") 함수를 넣는다. wandb 에는 reward/<이름> 으로 남는다.
"""
from __future__ import annotations

import torch

from pipet_regrasp.click import THREE, pipette_in_palm, prejudge

TERMS: list = []                                                         # (이름, 켜는 가중치 이름들, 함수). 적힌 순서대로 계산·기록


def term(name: str, *weights: str):
    """weights 가운데 하나라도 0 이 아니면 (True 면) 그 항을 쓴다. 빈 목록 = 항상."""
    def deco(fn):
        TERMS.append((name, weights, fn))
        return fn
    return deco


class Shared:
    """여러 항이 같이 쓰는 값 (한 step 에 한 번만 계산)."""

    def __init__(self, env):
        self.env, self._c = env, {}

    def _get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    @property
    def in_click(self):                                                  # 딸깍 구간의 step 인가 (N,) 0/1
        e = self.env                                                     # 12-21 P4HtR: 복귀 구간 (k > k_ret) 은 누르기 구간이 아니다 (끔이면 k_ret 이 아주 큼)
        return self._get("in_click", lambda: ((e.episode_length_buf > e.n_policy) & (e.episode_length_buf <= getattr(e, "k_ret", 10 ** 9))).float())

    @property
    def depth(self):                                                     # 버튼 눌림 / 성공 기준 깊이, 0..1
        e = self.env
        return self._get("depth", lambda: (e.button_pos()[:, e.press_idx] / e.click_cfg["pressed_m"]).clamp(0.0, 1.0))

    @property
    def thumb_gate(self):                                                # H2t: 엄지가 버튼을 밀고 검지는 안 닿음 (N,) 0/1
        return self._get("thumb_gate", lambda: self.env.thumb_press_gate().float())

    @property
    def done_ok(self):                                                   # 성공으로 끝난 step
        return self._get("done_ok", lambda: (self.env.success & self.env.click_done).float())


# ---------- 전력 ----------
@term("heat", "heat_lambda")
def heat(env, rc, s):
    return -rc.heat_lambda * env.heat_acc


@term("peak4", "w_peak4")
def peak4(env, rc, s):
    """12-18 P4Ht2 (사용자: 총량은 제곱 벌점, 그리고 맥스가 튀지 않게): 4지 관절 |τ|/τ_ref (정책 step 평균) 의 에피소드 최대가
    새로 올라간 step 에 증가분만큼 벌점. 합 = − w x 에피소드 최대. 피크를 만든 그 step 에 신호가 간다 (끝에 한 번 주는 것보다 신용 할당이 쉬움)."""
    m = env.t4abs_acc.max(-1).values
    inc = (m - env.peak4_M).clamp(min=0.0)
    env.peak4_M = torch.max(env.peak4_M, m)
    return -rc.w_peak4 * inc


@term("torque3", "torque3_lambda")
def torque3(env, rc, s):
    return -rc.torque3_lambda * env.heat3_acc


@term("cur4", "w_cur4")
def cur4(env, rc, s):
    return -rc.w_cur4 * env.cur4_a


@term("heat4", "w_heat4")
def heat4(env, rc, s):
    """P4G (2026-12-09): 라그랑주 열 제약. -(λ_합 x 4지 ∑I²dt / 목표 + λ_최대 x 가장 뜨거운 관절 I²dt / 목표). λ 는 env 가 갱신 (env_p4f.py)."""
    c = env.cfg
    i2 = env.i2_step
    hot = i2.gather(1, env.ep_i2j.argmax(-1, keepdim=True)).squeeze(-1)  # 지금까지 가장 뜨거운 관절의 이번 step 열
    return -rc.w_heat4 * (env.lam[0] * i2.sum(-1) / c.heat4_target + env.lam[1] * hot / c.hot4_target)


@term("spread", "spread_mu")
def spread(env, rc, s):
    return -rc.spread_mu * (env.spread3_acc if rc.spread_fingers == "three" else env.spread_acc)


# ---------- 쥐기 ----------
@term("contact3", "w_contact3")
def contact3(env, rc, s):
    n3 = (env.finger_force()[:, THREE] > env.click_cfg["contact_threshold_n"]).float().sum(-1) / 3.0
    return rc.w_contact3 * n3


@term("support3", "w_support3")
def support3(env, rc, s):
    f = env.finger_force()[:, THREE] / rc.support3_ref_n                 # 중지·약지·소지 피펫 접촉력 / 기준
    f = f.clamp(0.0, 1.0)
    r = f.mean(dim=-1) if rc.support3_mode == "mean" else f.min(dim=-1).values
    return rc.w_support3 * r * env.pose_on


@term("pre_dist", "w_pre_dist")
def pre_dist(env, rc, s):
    d, _, _ = prejudge(env, env.click_cfg)
    near = torch.exp(-d / rc.pre_dist_scale_m)
    if rc.pre_dist_last_s > 0:                                           # 누르기 직전과 딸깍 구간에만 (그 전에는 규칙 기반 엄지가 다른 일을 한다)
        near = near * (env.episode_length_buf >= env.n_policy - int(round(rc.pre_dist_last_s / env.step_dt))).float()
    return rc.w_pre_dist * near


@term("tilt", "w_tilt")
def tilt(env, rc, s):
    return -rc.w_tilt * env.tilt()


@term("inhand_vel", "w_inhand_vel")
def inhand_vel(env, rc, s):
    return -rc.w_inhand_vel * torch.nan_to_num(env.inhand_w + 10.0 * env.inhand_v).clamp(max=5.0) * env.inhand_on


# ---------- 손 안 6DoF (H 계열) ----------
@term("pose", "w_pose_pos", "w_pose_rot")
def pose(env, rc, s):
    """env 가 매 step 잰 정답 대비 오차 (pose_err_mm, pose_err_deg) 로. pose 구간 (env_cfg pose_from_s 뒤) 에만."""
    def k(x, sc):
        return torch.exp(-x / sc) if rc.pose_coarse <= 0 else 0.5 * (torch.exp(-x / sc) + torch.exp(-x / (rc.pose_coarse * sc)))
    r = rc.w_pose_pos * k(env.pose_err_mm * 1e-3, rc.pose_pos_scale_m) + rc.w_pose_rot * k(env.pose_err_deg, rc.pose_rot_scale_deg)
    return torch.nan_to_num(r) * env.pose_on


# ---------- 노즐을 목표 원 중심에 (G 계열) ----------
@term("noz_xy", "w_noz_xy")
def noz_xy(env, rc, s):
    return rc.w_noz_xy * 0.5 * (torch.exp(-env.g_e / rc.noz_fine_mm) + torch.exp(-env.g_e / rc.noz_coarse_mm))


@term("noz_tilt", "w_noz_tilt")
def noz_tilt(env, rc, s):
    return rc.w_noz_tilt * torch.exp(-(env.g_th - rc.noz_tilt_free_deg).clamp(min=0.0) / rc.noz_tilt_scale_deg)


@term("noz_in", "w_noz_in")
def noz_in(env, rc, s):
    return rc.w_noz_in * env.g_in.float()


@term("tact_center", "w_tact_center")
def tact_center(env, rc, s):
    on = (env.tact_ema > env.tactile_thr).float().sum(-1)
    return rc.w_tact_center * on.clamp(max=3.0) / 3.0


@term("ti_contact", "w_ti_contact")
def ti_contact(env, rc, s):
    return -rc.w_ti_contact * (env.finger_force()[:, :2] > env.cfg.h_ti_contact_n).any(-1).float()


@term("pose_dead", "w_pose_dead")
def pose_dead(env, rc, s):
    d = ((env.hand_target[:, 8:] - env.g_h0[:, 8:]).abs() - rc.pose_dead_rad).clamp(min=0.0) / rc.pose_dead_rad
    return -rc.w_pose_dead * d.mean(-1)


@term("noz_z", "w_noz_z")
def noz_z(env, rc, s):
    return -rc.w_noz_z * (env.g_dz.abs() / 5.0).clamp(max=1.0)


# ---------- 누르기 ----------
@term("click_depth", "w_click_depth")
def click_depth(env, rc, s):
    gate = s.thumb_gate if getattr(env.cfg, "h2_thumb_only", False) else 1.0   # H2t: 엄지로 누른 깊이만
    return rc.w_click_depth * s.depth * s.in_click * gate


@term("index_cap", "w_index_cap")
def index_cap(env, rc, s):
    return -rc.w_index_cap * (env.ejector_force()[:, 1] >= 0.5).float() * s.in_click


@term("index_ref", "w_index_ref")
def index_ref(env, rc, s):
    ref = env.ref[(env.episode_length_buf).clamp(max=env.n_act)][:, 4:8]
    return -rc.w_index_ref * (env.hand_q[:, 4:8] - ref).abs().mean(-1) * s.in_click


@term("ti_ready", "w_ti_ready")
def ti_ready(env, rc, s):
    """H1q (2026-12-02): 짧은 π1 이 끝날 때 엄지·검지가 누르기 준비 자세 (기준 동작 n_policy 의 자세) 근처에 있게.
    + w x 진행 비율 x exp(−평균 |오차| / 0.15 rad) — 처음에는 엄지·검지로 피펫을 옮겨도 되고 끝으로 갈수록 그 자세로."""
    ready = env.ref[env.n_policy][:8]
    prog = ((env.episode_length_buf - env.k_start).float() / env.n_short).clamp(0.0, 1.0)
    return rc.w_ti_ready * prog * torch.exp(-(env.hand_q[:, :8] - ready).abs().mean(-1) / 0.15)


@term("hand_ready", "w_hand_ready")
def hand_ready(env, rc, s):
    """H1q2 (2026-12-02): 끝 hand_ready_last_s 초 동안 손 20 관절이 π3 시작 손 자세 (snap_pi1 평균: 3지 쥔 자세, 엄지 누르기 준비) 근처에 있게.
    + w x 램프 (0 -> 1) x exp(−평균 |관절 오차| / 0.15 rad). 그 전에는 0 (엄지·검지로 피펫을 옮겨도 된다)."""
    n = max(1, int(round(rc.hand_ready_last_s / env.step_dt)))
    ramp = ((env.episode_length_buf - (env.k_end - n)).float() / n).clamp(0.0, 1.0)
    return rc.w_hand_ready * ramp * torch.exp(-(env.hand_q - env.q_goal).abs().mean(-1) / 0.15)


@term("rot_progress", "w_rot_progress")
def rot_progress(env, rc, s):
    """H1q2r: 자세 진척 보상 (퍼텐셜 방식, Φ = −자세 오차 / 30°): step 마다 w x (직전 자세 오차 − 지금) / 30°.
    거리와 상관없이 1° 줄일 때마다 같은 양 (6DoF 항은 30° 대에서 기울기가 작다). 에피소드 첫 step 은 0."""
    cur = torch.nan_to_num(env.pose_err_deg, nan=0.0)
    prev = env.rot_prev
    r = torch.where(torch.isnan(prev), torch.zeros_like(cur), (prev - cur) / 30.0)
    env.rot_prev = cur.clone()
    return rc.w_rot_progress * r


@term("pre_press", "w_pre_press")
def pre_press(env, rc, s):
    return -rc.w_pre_press * s.depth * (1.0 - s.in_click)


@term("click_slip", "w_click_slip")
def click_slip(env, rc, s):
    return -rc.w_click_slip * env.ck_now_slip.clamp(max=rc.click_slip_clamp) * s.in_click


@term("onset_slip", "w_onset_slip")
def onset_slip(env, rc, s):
    """P4H_d4 (2026-12-13 사용자 동의): 대기 구간에 버튼이 press_onset_mm 넘게 눌린 뒤부터 딸깍 구간 전까지 매 step
    − w x min((누르기 시작 순간 대비 손 안 밀림 mm / 기준 + 회전 deg / 기준) / 2, clamp). 딸깍 구간은 click_slip 이 같은 기준으로 이어 잼"""
    on = getattr(env, "onset_set", None)
    if on is None:
        return torch.zeros(env.num_envs, device=env.device)
    p, q = pipette_in_palm(env)
    mm = (p - env.onset_p0).norm(dim=-1) * 1e3
    deg = torch.rad2deg(2.0 * torch.acos((q * env.onset_q0).sum(-1).abs().clamp(max=1.0)))
    c = env.click_cfg
    v = 0.5 * (mm / c["max_slip_mm"] + deg / c["max_slip_deg"])
    return -rc.w_onset_slip * v.clamp(max=rc.click_slip_clamp) * on.float() * (1.0 - s.in_click)


@term("click_hold6", "w_click_hold6")
def click_hold6(env, rc, s):
    return rc.w_click_hold6 * torch.exp(-env.ck_now_slip.clamp(max=4.0)) * s.in_click


@term("ring", "w_ring")
def ring(env, rc, s):
    f = env.finger_force()[:, THREE[1]] / rc.ring_ref_n                    # 약지
    return rc.w_ring * f.clamp(0.0, 1.0) * env.pose_on


@term("index_press", "w_index_press")
def index_press(env, rc, s):
    """P4Ht4i (12-21): 누르는 동안 검지가 피펫을 받치면 + (검지는 자유 관절인데 판정·보상에 쓸 이유가 없어 0.9 N 만 씀)."""
    f = env.finger_force()[:, 1] / rc.index_press_ref_n                   # 검지
    return rc.w_index_press * f.clamp(0.0, 1.0) * s.in_click


@term("index_hook", "w_index_hook")
def index_hook(env, rc, s):
    """P4Ht4h (12-21 사용자): 쥘 때 검지를 걸던 자리 (헤드 아랫면 catch 점) 에 검지를 걸어 둔 채 누르기. 가까울수록, 닿아 있으면 더."""
    on = (env.finger_force()[:, 1] > env.click_cfg["contact_threshold_n"]).float()
    return rc.w_index_hook * torch.exp(-env.index_hook_dist() / rc.index_hook_scale_m) * (0.3 + 0.7 * on)


@term("ret_pose", "w_ret_pose")
def ret_pose(env, rc, s):
    """12-21 P4HtR: 복귀 구간에 손 안 피펫 자세를 시작 자세로 (위치·각도 오차 exp)."""
    if not hasattr(env, "in_ret"):
        return torch.zeros(env.num_envs, device=env.device)
    pm, pd = torch.nan_to_num(env.pose_err_mm, nan=1e3), torch.nan_to_num(env.pose_err_deg, nan=1e3)
    return rc.w_ret_pose * torch.exp(-pm / rc.ret_pose_scale_mm) * torch.exp(-pd / rc.ret_pose_scale_deg) * env.in_ret.float()


@term("ret_joint", "w_ret_joint")
def ret_joint(env, rc, s):
    """12-21 P4HtR: 복귀 구간에 손 목표를 시작 목표 (다음 규칙 모션이 이어받을 rdy_push_tip) 로 (최대 관절 차 exp)."""
    if not hasattr(env, "in_ret"):
        return torch.zeros(env.num_envs, device=env.device)
    return rc.w_ret_joint * torch.exp(-env.ret_jerr_deg / rc.ret_joint_scale_deg) * env.in_ret.float()


@term("click_ok", "w_click_ok")
def click_ok(env, rc, s):
    return rc.w_click_ok * env.ck_now_ok * s.in_click


# ---------- 부드러움 ----------
@term("action_rate", "w_action_rate")
def action_rate(env, rc, s):
    return -rc.w_action_rate * env.act_rate


@term("action_acc", "w_action_acc")
def action_acc(env, rc, s):
    return -rc.w_action_acc * env.act_acc


@term("hold_speed", "w_hold_speed")
def hold_speed(env, rc, s):
    kk = env.episode_length_buf
    in_hold = (kk * env.cfg.decimation > env.n_close + env.n_lift) & (kk <= env.n_policy)
    return -rc.w_hold_speed * env.robot.data.joint_vel.torch[:, env.hand_idx].abs().mean(-1) * in_hold.float()


# ---------- 끝날 때 ----------
@term("success")
def success(env, rc, s):
    return rc.succ_reward * s.done_ok


@term("eff_bonus", "w_eff_bonus")
def eff_bonus(env, rc, s):
    """12-17 P4Hs (사용자 승인): 성공했을 때만 B x clamp(1 - H/H_rule, -1, 1) (규칙보다 덜 쓰면 +, 더 쓰면 -). 매 step 열 벌점은 '성공 확률을 조금 팔고 전류를 확실히 줄이기' 를 이득으로 만든다
    (P4H_r 7350 -> 7650: 성공 93.9 -> 80.7 %, 4지 토크 6.80 -> 4.97). 실패하면 아낀 전류의 가치가 0 이라 그 거래가 손해가 된다."""
    # 하한 -1 (0 이 아님): 출발점 (7350 H 0.31 > 규칙 0.27) 에서 max(0, .) 이면 기울기가 0 이라 방향을 모른다. 성공했을 때만이라 실패보다는 늘 낫다
    return rc.w_eff_bonus * (1.0 - env.heat_H() / rc.heat_H_rule).clamp(min=-1.0) * s.done_ok


@term("unpressed", "w_unpressed")
def unpressed(env, rc, s):
    """12-16 P4Hh: 끝까지 돌았는데 (click_done) 버튼을 기준 깊이 (pressed_m) 만큼 못 누른 에피소드 벌점.
    P4H_rr0z/rr0s 가 '덜 누르면 밀림 벌점도 작다' 로 빠짐 (10 mm 도달 95.7 -> 13 %, 실패로 안 끝나서 벌점 0)."""
    miss = env.click_done & ~env.success & (env.btn_max < env.click_cfg["pressed_m"])
    return -rc.w_unpressed * miss.float()


@term("fast", "w_fast")
def fast(env, rc, s):
    saved = (env.max_episode_length - env.ep_steps - 1).clamp(min=0)
    return rc.w_fast * saved * s.done_ok


@term("fail", "fail_penalty", "fail_heat_remaining", "fail_remaining_per_step")
def fail(env, rc, s):
    f = env.failed.float()
    pen = torch.full_like(f, rc.fail_penalty)
    if rc.fail_penalty_click is not None:                                # 딸깍 구간의 실패는 따로
        pen = torch.where(env.episode_length_buf > env.n_policy, torch.full_like(f, rc.fail_penalty_click), pen)
    out = -pen * f
    if rc.fail_remaining_per_step:                                       # 남은 step 마다 벌점 (일찍 떨어뜨리기가 버티기보다 싸지 않게)
        left = (env.max_episode_length - env.episode_length_buf).clamp(min=0).float()
        out = out - f * left * rc.fail_remaining_per_step
    if rc.fail_heat_remaining:                                           # 남은 step 동안 지금 발열이 계속된 것으로
        left = (env.max_episode_length - env.episode_length_buf).clamp(min=0).float()
        out = out - f * left * (rc.heat_lambda * env.heat_acc + rc.spread_mu * (env.spread3_acc if rc.spread_fingers == "three" else env.spread_acc))
    return out


def active(rc) -> list:
    """이 설계가 쓰는 항 이름 (계산 순서)."""
    return [n for n, ws, _ in TERMS if not ws or any(bool(getattr(rc, w)) for w in ws)]


def compute_terms(env) -> dict:
    """항별 보상 {이름: (N,)}. 합이 그 step 의 보상이다."""
    rc, s = env.cfg.rewards, Shared(env)
    return {n: fn(env, rc, s) for n, ws, fn in TERMS if not ws or any(bool(getattr(rc, w)) for w in ws)}


@term("face_hold", "w_face_hold")
def face_hold(env, rc, s):
    """P4H: 버튼 누르는 점을 엄지가 누를 수 있는 자리 (손바닥 기준 시작 자리) 에 두기. 끌어당기든 밀든 거리로만."""
    return rc.w_face_hold * torch.exp(-env.face_err_mm * 1e-3 / rc.face_hold_scale_m)


@term("rg_pose_ok", "w_rg_pose_ok")
def rg_pose_ok(env, rc, s):
    """RG 2 단계 (12-22): 정책 구간이 끝나는 step 에 손 안 자세가 목표 범위에 머물렀으면 한 번."""
    return rc.w_rg_pose_ok * (env.pose_ok & (env.episode_length_buf == env.k_pol)).float()


@term("rg_noz", "w_rg_noz")
def rg_noz(env, rc, s):
    """RG 2 단계 (12-22): 다음 규칙 동작까지 돌린 끝에서 노즐이 팁 위 중심에 가까울수록 한 번."""
    return rc.w_rg_noz * torch.exp(-env.g_e / rc.rg_noz_mm) * (env.click_done & ~env.failed).float()
