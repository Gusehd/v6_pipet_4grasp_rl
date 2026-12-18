"""학습 도중 평가 (2026-11-24 사용자: 학습을 멈추지 않고 자동으로 영상을 찍어 진행 정도를 보고 싶다, wandb 에도 올라가야 한다).

이 PC 는 RAM 30 GB 라 학습 중에 Isaac 프로세스를 하나 더 띄울 수 없다 -> 학습 프로세스 안에서 한다:
학습을 eval_interval 회씩 끊어 돌리고, 그 사이에 같은 env (전부) 로 결정적 정책 (잡음 없음) 의 에피소드 하나를 돌려
  - 성공률·실패 원인·버튼 깊이를 재고 (eval/* 로 wandb·tensorboard 에)
  - env 0 의 영상 (촉각·버튼 패널 포함, OverlayVideo) 을 <run>/videos/eval/iter_<n>.mp4 로 남기고 wandb 에 올린다.
학습 로그의 task/is_success 는 탐색 잡음이 섞인 값이고 회마다 끝나는 env 가 달라 크게 흔들린다. eval/success 가 진행 척도다.

평가 뒤에는 env 가 모두 같은 step 에 있으므로, 다음 학습 구간은 처음처럼 에피소드 위치를 흩어 놓고 시작한다 (learn 의 init_at_random_ep_len).
"""
from __future__ import annotations

import os
import time

import torch


def eval_episode(env, policy, video=None):
    """env: RslRlVecEnvWrapper, policy: 결정적 정책. env 마다 첫 에피소드 하나. video: OverlayVideo (없으면 영상 없이)."""
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    rec = {k: torch.full((n,), float("nan"), device=dev) for k in ("success", "fail", "btn_mm", "hold_s", "steps", "torque_sum")}
    orig = u._reset_idx

    # 12-16 진단: EVAL_EPISODE=k 면 env 마다 k 번째 에피소드를 센다 (기본 1). 학습은 2 번째 이후 에피소드를 계속 도는데
    # 평가는 첫 에피소드만 봐서, 저장본 reset 이 무언가를 덜 복원하면 둘이 다른 상황을 본다 (P4H_rr0z 학습 로그 30-50 % vs 평가 6 %).
    want = int(os.environ.get("EVAL_EPISODE", "1"))
    nseen = torch.zeros(n, dtype=torch.long, device=dev)

    def hooked(env_ids):
        ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long) if env_ids is not None else torch.arange(n, device=dev)
        ids = ids[torch.isnan(rec["success"][ids])]
        nseen[ids] += 1
        ids = ids[nseen[ids] >= want]
        if len(ids):
            rec["success"][ids] = u.success[ids].float()
            rec["fail"][ids] = u.fail_reason[ids].float()
            rec["btn_mm"][ids] = u.btn_max[ids] * 1e3
            rec["hold_s"][ids] = u.hold_max[ids].float() * u.physics_dt
            rec["steps"][ids] = u.ep_steps[ids].float()               # 실제로 돈 정책 step (빨리 감기를 쓰면 episode_length_buf 보다 짧다)
            rec["torque_sum"][ids] = u.ep_tau_sum[ids]
            if getattr(u, "has_pose_target", False):                     # H 계열 (2026-11-26): 정답 6DoF 대비 오차
                pn, cn = u.ep_pose_n[ids], u.ck_pose_n[ids]                     # 0 이면 (그 구간 전에 실패) nan -> 평균에서 빠진다
                for k, v in (("pose_in", u.ep_pose_in[ids] / pn), ("pose_mm", u.ep_pose_mm[ids] / pn), ("pose_deg", u.ep_pose_deg[ids] / pn),
                             ("pose_click_in", u.ck_pose_in[ids] / cn), ("torque_three", u.ep_tau_j[ids][:, 8:].sum(-1))):
                    rec.setdefault(k, torch.full((n,), float("nan"), device=dev))[ids] = v
                # 2026-12-02: 끝 순간 오차 (실패 안 한 것만, 중앙·p90 — 평균은 터진 env 몇 개에 끌려간다)
                alive = u.fail_reason[ids] == 0
                for k, v in (("end_mm", u.pose_err_mm[ids]), ("end_deg", u.pose_err_deg[ids])):
                    rec.setdefault(k, torch.full((n,), float("nan"), device=dev))[ids] = torch.where(alive, v, torch.full_like(v, float("nan")))
            if hasattr(u, "eval_extra"):                                 # 재파지 (G 계열) 지표
                for k, v in u.eval_extra(ids).items():
                    rec.setdefault(k, torch.full((n,), float("nan"), device=dev))[ids] = v
        orig(env_ids)

    if hasattr(u, "set_eval"):
        u.set_eval(True)
    try:
        with torch.inference_mode():                                     # env 버퍼가 inference tensor 라 reset 도 이 안에서 해야 한다
            obs, _ = env.reset()
            u._reset_idx = hooked                                        # reset 뒤에 건다 (reset 자체는 세지 않는다)
            for _ in range(want * (int(u.max_episode_length) + 2)):
                obs, _, _, _ = env.step(policy(obs))
                if video is not None:
                    video._write()
                if not torch.isnan(rec["success"]).any():
                    break
    finally:
        u._reset_idx = orig
        if hasattr(u, "set_eval"):
            u.set_eval(False)                                            # 부른 쪽 (learn_with_eval) 이 _stagger_restart 로 reset 한다
        if video is not None:
            video.close_video()
    done = ~torch.isnan(rec["success"])
    r = {k: v[done] for k, v in rec.items()}
    m = lambda x: float(x.mean()) if x.numel() else float("nan")         # noqa: E731
    ok = r["success"] > 0.5
    mn = lambda x: float(x[torch.isfinite(x)].mean()) if bool(torch.isfinite(x).any()) else float("nan")   # noqa: E731
    extra = {"eval/" + k: mn(r[k]) for k in ("pose_in", "pose_mm", "pose_deg", "pose_click_in", "torque_three") if k in r}
    if "end_mm" in r:
        em, ed = r["end_mm"], r["end_deg"]
        f = torch.isfinite(em) & torch.isfinite(ed)
        if bool(f.any()):
            em, ed = em[f], ed[f]
            extra.update({"eval/end_mm_med": float(em.median()), "eval/end_deg_med": float(ed.median()),
                          "eval/end_mm_p90": float(em.quantile(0.9)), "eval/end_deg_p90": float(ed.quantile(0.9)),
                          "eval/end_in10": float(((em < 10) & (ed < 10)).float().mean()), "eval/end_in6": float(((em < 6) & (ed < 6)).float().mean()),
                          "eval/end_in3": float(((em < 3.3) & (ed < 3.5)).float().mean())})
    for k in [k for k in r if k.startswith("g_")]:                       # ok* 는 전체 비율, 나머지는 중앙값 (+ 끝 거리 p90)
        v = r[k][torch.isfinite(r[k])]
        extra["eval/" + k] = (m(v) if k.startswith("g_ok") else float(v.median())) if v.numel() else float("nan")
        if k == "g_end_mm" and v.numel():
            extra["eval/g_end_mm_p90"] = float(v.quantile(0.9))
    return {**extra, "eval/success": m(r["success"]), "eval/press_peak_mm": m(r["btn_mm"]), "eval/hold_s": m(r["hold_s"]),
            "eval/fail_drop": m((r["fail"] == 1).float()), "eval/fail_tilt": m((r["fail"] == 2).float()), "eval/fail_force": m((r["fail"] == 3).float()),
            "eval/episode_s": m(r["steps"]) * float(u.step_dt), "eval/success_time_s": m(r["steps"][ok]) * float(u.step_dt), "eval/torque_sum_nms": m(r["torque_sum"]),
            "eval/env0_success": float(rec["success"][0]) if bool(done[0]) else float("nan"), "eval/n": int(done.sum()), "_ok": int(ok.sum())}


def _stagger_restart(env):
    """모든 env 를 새 에피소드로 (reset) 시작하고, 시각 (episode_length_buf) 을 내려오기 구간 (정책 행동 0, 손이 피펫에 닿기 전) 안에서만 흩는다.
    rollout 이 env 마다 다른 단계를 보게 (배치 다양성) 하면서 상태와 시각이 어긋나지 않게. 내려오기가 없으면 흩지 않는다."""
    u = env.unwrapped
    with torch.inference_mode():
        env.reset()
        n_app = int(getattr(u, "n_app", 0)) // int(u.cfg.decimation)
        n_app = int(getattr(u, "stagger_steps", n_app))                  # H2: 저장한 상태에서 시작하는 env 는 흩지 않는다 (0)
        if n_app > 1:
            u.episode_length_buf[:] = torch.randint(0, n_app, (u.num_envs,), device=u.device)


def _set_render(env, on: bool):
    """offscreen 렌더를 켜고 끈다. DirectRLEnv.step 은 sim.is_rendering 이면 정책 step 마다 화면을 그린다 (--enable_cameras 면 항상 참)."""
    sim = env.unwrapped.sim
    if not hasattr(sim, "_offscreen_wanted"):
        sim._offscreen_wanted = bool(getattr(sim, "_has_offscreen_render", False))
    if hasattr(sim, "_has_offscreen_render"):
        sim._has_offscreen_render = bool(on and sim._offscreen_wanted)


def learn_with_eval(runner, env, max_iterations: int, interval: int, video_dir: str | None, view: str = "button", every: int = 2, scale: float = 0.6):
    """runner.learn 을 interval 회씩 끊어 돌리고 사이사이 eval_episode. video_dir 가 있으면 영상도 (env 는 render_mode rgb_array 여야 한다)."""
    lg = runner.logger
    real_init, real_stop = lg.init_logging_writer, lg.stop_logging_writer
    state = {"init": False}

    def init_once():                                                     # learn 을 여러 번 불러도 wandb run 은 하나
        if not state["init"]:
            real_init()
            state["init"] = True

    lg.init_logging_writer, lg.stop_logging_writer = init_once, (lambda: None)
    use_wandb = str(runner.cfg.get("logger", "")).lower() == "wandb"
    done, first = 0, True
    try:
        while done < max_iterations:
            n = min(interval, max_iterations - done)
            _set_render(env, False)                                      # 학습 구간에는 화면을 그리지 않는다 (그리면 1 회가 2 배 느리다)
            # 2026-11-26: 평가 뒤에는 env 를 새로 시작하고 시각만 내려오기 구간 안에서 흩는다 (_stagger_restart).
            # 예전 (init_at_random_ep_len=True) 은 상태는 그대로 두고 시각만 에피소드 전체에서 뽑아, 피펫이 거치대에 있는데 '들기 끝' 시각인 env 가
            # 바로 실패했다 -> 평가 뒤 20 회쯤 성공률이 떨어지고 (O2), H1-reach 는 value loss 21 로 튀며 정책이 무너졌다 (100 -> 200 회, 놓침 96 %)
            # 첫 구간도 같게 (처음 20 회쯤의 실패 -10 구간이 없어진다)
            _stagger_restart(env)
            runner.learn(num_learning_iterations=n, init_at_random_ep_len=False)
            runner.current_learning_iteration += 1                       # learn 은 마지막으로 돈 회 번호를 남긴다 -> 다음 구간이 그 번호를 다시 쓰지 않게
            done += n
            it = runner.current_learning_iteration
            try:                                                         # 평가·영상이 실패해도 학습은 계속한다
                t0 = time.time()
                video, path = None, None
                if video_dir:
                    _set_render(env, True)
                    from pipet_regrasp.video_overlay import OverlayVideo
                    video = OverlayVideo(env.env, video_dir, int(env.unwrapped.max_episode_length), name="iter_%05d_%s" % (it, view), every=every, scale=scale)
                    path = video.path
                res = eval_episode(env, runner.get_inference_policy(device=env.unwrapped.device), video)
                ok = res.pop("_ok")
                print("[eval] iter %d: 성공률 %.1f %% (%d / %d), 에피소드 %.1f 초 (성공한 것 %.1f 초), 버튼 최대 %.1f mm, 유지 %.2f s, 실패 놓침 %.1f / 기울기 %.1f / 힘 %.1f %%, env 0 %s, %.0f 초%s" % (
                    it, 100 * res["eval/success"], ok, res["eval/n"], res["eval/episode_s"], res["eval/success_time_s"], res["eval/press_peak_mm"], res["eval/hold_s"], 100 * res["eval/fail_drop"],
                    100 * res["eval/fail_tilt"], 100 * res["eval/fail_force"], "성공" if res["eval/env0_success"] > 0.5 else "실패", time.time() - t0,
                    ", 영상 " + path if path else ""), flush=True)
                if "eval/g_end_mm" in res:
                    print("[evalG] iter %d: 성공 %.1f %% (2 mm 5 deg 1 초), 1/2/3/5 mm %.1f / %.1f / %.1f / %.1f %%, 끝 거리 중앙 %.2f mm (p90 %.1f), 최소 거리 %.2f mm, 기울기 %.1f deg, 시작 %.1f mm, 걸린 시간 %.1f s, 높이 변화 %.1f mm, 학습 난이도 %.0f mm" % (
                        it, 100 * res["eval/success"], *(100 * res["eval/g_ok%d" % q] for q in (1, 2, 3, 5)), res["eval/g_end_mm"], res.get("eval/g_end_mm_p90", float("nan")), res.get("eval/g_min_mm", float("nan")),
                        res["eval/g_end_deg"], res["eval/g_start_mm"], res["eval/g_time_s"], res["eval/g_dz_mm"], env.unwrapped.cfg.g_levels_mm[env.unwrapped.level]), flush=True)
                if "eval/pose_in" in res:                                # H 계열: 1 순위 지표 (track_best.py 가 이 줄로 best 를 고른다)
                    print("[eval6] iter %d: 범위 안 %.1f %%, 위치 오차 %.1f mm, 자세 오차 %.1f deg, 누르는 동안 범위 안 %.1f %%, 3지 토크 합 %.2f N·m·s" % (
                        it, 100 * res["eval/pose_in"], res["eval/pose_mm"], res["eval/pose_deg"], 100 * res["eval/pose_click_in"], res["eval/torque_three"]), flush=True)
                if "eval/end_mm_med" in res:
                    print("[evalE] iter %d: 끝 오차 (살아 있는 것) 중앙 %.1f mm / %.1f deg, p90 %.1f / %.1f, 10/10 안 %.1f %%, 6/6 안 %.1f %%, 3.3/3.5 안 %.1f %%" % (
                        it, res["eval/end_mm_med"], res["eval/end_deg_med"], res["eval/end_mm_p90"], res["eval/end_deg_p90"],
                        100 * res["eval/end_in10"], 100 * res["eval/end_in6"], 100 * res["eval/end_in3"]), flush=True)
                if lg.writer is not None:
                    step = it - 1                                            # 마지막 학습 회와 같은 step (wandb step 은 줄어들 수 없다)
                    for k, v in res.items():
                        if k != "eval/n":
                            from torch.utils.tensorboard import SummaryWriter
                            SummaryWriter.add_scalar(lg.writer, k, v, global_step=step)
                    if use_wandb:
                        import wandb
                        payload = {k: v for k, v in res.items() if k != "eval/n"}
                        if path and os.path.isfile(path):
                            payload["eval/video"] = wandb.Video(path, format="mp4", caption="iter %d, env 0 %s, 성공률 %.0f %%" % (
                                it, "성공" if res["eval/env0_success"] > 0.5 else "실패", 100 * res["eval/success"]))
                        wandb.log(payload, step=step)
            except Exception as e:                                       # noqa: BLE001
                import traceback
                print("[eval] 실패 (학습은 계속):", repr(e), flush=True)
                traceback.print_exc()
            first = False
    finally:
        lg.init_logging_writer, lg.stop_logging_writer = real_init, real_stop
        if state["init"]:
            real_stop()
