"""영상에 촉각 센서 접촉과 버튼 눌림 깊이를 실시간으로 겹쳐 그린다 (2026-11-20 사용자 요청).

gym.wrappers.RecordVideo 대신 쓴다 (scripts/test_env.py --video, scripts/rsl_rl/play.py --video).
정책 step 마다 env 0 의 화면 (env.render()) 오른쪽에 패널을 붙여 mp4 로 쓴다 (20 fps = 실제 속도):
  - 촉각 센서 13 개 (손가락 5 x 2 + 손바닥 3) 막대: 밝은 색 = 센서 전체 접촉력 (실기 센서가 읽는 값),
    진한 색 = 그중 피펫과의 접촉. 8 N (실패 기준) 에 세로선, 넘으면 빨강
  - 이젝터 버튼 깊이 [mm] 그래프: 에피소드 처음부터 지금까지. 성공 기준 깊이 (가로 점선), 딸깍 구간 시작 (세로선),
    조건 유지 시간 / 기준, 성공 여부
무거운 모듈은 import 하지 않는다 (PIL, imageio 만).
"""
from __future__ import annotations

import os

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_W = 460
_FOLLOW = (-0.010, 0.0, 0.200)                     # 화면 가운데에 둘 점 (피펫 좌표: 헤드 아래, 손이 쥐는 곳) [m]. 거치대에서는 피펫이 기울어 있다
# 센서 18 개 (2026-11-24, 실기 채널 순서: 손가락마다 P1 끝·P2 가운데 마디·P3 안쪽 마디, 손바닥 P1 손가락 쪽 … P3 손목 쪽)
SENSOR_LABELS_18 = [f + s for f in ("엄지", "검지", "중지", "약지", "소지") for s in (" 끝", " 중간", " 안")] + ["손바닥 1", "손바닥 2", "손바닥 3"]
SENSOR_LABELS_18_EN = [f + s for f in ("T", "I", "M", "R", "P") for s in (" tip", " mid", " in")] + ["palm1", "palm2", "palm3"]
SENSOR_LABELS = ["엄지 끝", "엄지 안", "검지 끝", "검지 안", "중지 끝", "중지 안", "약지 끝", "약지 안", "소지 끝", "소지 안",
                 "손바닥 1", "손바닥 2", "손바닥 3"]
_FONTS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(size):
    for f in _FONTS:
        if os.path.isfile(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


class OverlayVideo(gym.Wrapper):
    """env 0 의 화면 + 촉각·버튼 패널을 mp4 로 저장. length 정책 step 을 쓰면 닫는다."""

    def __init__(self, env, folder: str, length: int, name: str = "overlay", force_max: float = 12.0, follow: bool = True,
                 every: int = 1, scale: float = 1.0):
        """every: 정책 step 몇 번마다 한 프레임 (재생 속도는 실제 그대로). scale: 저장 크기 배율 (학습 중 영상은 작게)."""
        super().__init__(env)
        self.folder, self.length, self.name, self.force_max = folder, int(length), name, force_max
        self.every, self.scale, self._calls = max(1, int(every)), float(scale), 0
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, name + ".mp4")
        self._writer, self._n = None, 0
        self._btn, self._t = [], []
        self._f1, self._f2, self._f3 = _font(22), _font(17), _font(14)
        ko = os.path.isfile(_FONTS[0]) or os.path.isfile(_FONTS[1])
        n_s = len(self.env.unwrapped.pc_sensor)
        if n_s == 18:
            self._labels = SENSOR_LABELS_18 if ko else SENSOR_LABELS_18_EN
        else:
            self._labels = SENSOR_LABELS if ko else ["T tip", "T in", "I tip", "I in", "M tip", "M in", "R tip", "R in", "P tip", "P in",
                                                     "palm1", "palm2", "palm3"]
        self._ko = ko
        # 카메라가 피펫을 따라간다 (2026-11-21 사용자: 거치대에서 쥘 때 손·피펫이 화면 밖이었다). 뷰의 방향 (eye - lookat) 은 그대로,
        # 보는 점 = 피펫 원점 + _FOLLOW (들어 올린 뒤의 기존 뷰와 같은 구도). 흔들리지 않게 조금씩 따라간다
        self.follow = follow
        self._look = None
        v = self.env.unwrapped.cfg.viewer
        self._eye_off = np.array(v.eye, dtype=float) - np.array(v.lookat, dtype=float)

    # ---- 데이터 (env 0) ----
    def _data(self):
        u = self.env.unwrapped
        tot = u.tact_ema[0].cpu().numpy()      # 센서 전체 접촉력
        pip = u.pip_contact()[0, u.pc_sensor].cpu().numpy()                                    # 피펫 접촉만
        btn = float(u.button_pos()[0, u.press_idx]) * 1e3
        k = int(u.episode_length_buf[0])
        return {"tot": tot, "pip": pip, "btn": btn, "k": k, "dt": float(u.step_dt), "n_policy": int(u.n_policy),
                "n_ep": int(u.max_episode_length), "goal": float(u.click_cfg["pressed_m"]) * 1e3,
                "hold": float(u.click_hold[0]) * float(u.physics_dt), "hold_goal": float(u.click_cfg.get("hold_s", 0.0)),
                "success": bool(u.success[0]), "limit": float(u.cfg.max_finger_force_n),
                "thr": u.tactile_thr.cpu().numpy()}

    # ---- 그리기 ----
    def _panel(self, d, h):
        im = Image.new("RGB", (PANEL_W, h), (24, 26, 30))
        g = ImageDraw.Draw(im)
        T = (lambda ko, en: ko if self._ko else en)
        g.text((16, 10), T("촉각 센서 접촉력 [N]", "Tactile force [N]"), font=self._f1, fill=(235, 235, 235))
        g.text((16, 38), T("점 = 접촉 (관측 0/1), 밝음 = 전체 힘, 진함 = 피펫", "dot = contact, light = total, dark = pipette"), font=self._f3, fill=(150, 150, 150))
        n = len(self._labels)
        x0, x1, y, row = 104, PANEL_W - 54, 64, (21 if n <= 13 else 18)
        sc = (x1 - x0) / self.force_max
        for i, lab in enumerate(self._labels):
            yy = y + i * row + (6 if i >= n - 3 else 0)
            tot, pip = float(d["tot"][i]), float(d["pip"][i])
            on = tot > float(d["thr"][i])                                   # 정책이 보는 값: 접촉 여부 (압력 상승 문턱)
            g.ellipse([x0 - 14, yy + 2, x0 - 4, yy + 12], fill=(90, 220, 120) if on else (60, 62, 70))
            g.text((12, yy - 2), lab, font=self._f3, fill=(235, 235, 235) if on else (150, 150, 150))
            g.rectangle([x0, yy, x1, yy + row - 7], fill=(44, 47, 54))
            over = tot > d["limit"]
            g.rectangle([x0, yy, x0 + min(tot, self.force_max) * sc, yy + row - 7], fill=(235, 120, 110) if over else (120, 190, 240))
            g.rectangle([x0, yy + 3, x0 + min(pip, self.force_max) * sc, yy + row - 10], fill=(190, 40, 40) if over else (30, 110, 200))
            g.text((x1 + 6, yy - 2), "%.1f" % tot, font=self._f3, fill=(235, 120, 110) if over else (200, 200, 200))
        xl = x0 + d["limit"] * sc
        g.line([xl, y - 4, xl, y + n * row + 4], fill=(230, 180, 60), width=1)
        g.text((xl - 16, y + n * row + 6), "%g N" % d["limit"], font=self._f3, fill=(230, 180, 60))

        # 버튼 깊이 그래프
        gy0 = y + n * row + 40
        g.text((16, gy0), T("이젝터 버튼 깊이 [mm]", "Ejector depth [mm]"), font=self._f1, fill=(235, 235, 235))
        px0, px1, py0, py1 = 52, PANEL_W - 18, gy0 + 40, h - 74
        ymax = max(12.5, d["goal"] * 1.25)
        tmax = d["n_ep"] * d["dt"]
        X = lambda t: px0 + (px1 - px0) * t / tmax                       # noqa: E731
        Y = lambda v: py1 - (py1 - py0) * max(0.0, min(v, ymax)) / ymax  # noqa: E731
        g.rectangle([px0, py0, px1, py1], fill=(34, 36, 42), outline=(90, 90, 90))
        tc = d["n_policy"] * d["dt"]
        g.rectangle([X(tc), py0 + 1, px1 - 1, py1 - 1], fill=(44, 44, 58))    # 딸깍 구간
        g.text((X(tc) + 4, py0 + 3), T("딸깍 구간", "click"), font=self._f3, fill=(160, 160, 200))
        for v in (0, 5, 10):
            g.line([px0, Y(v), px1, Y(v)], fill=(60, 62, 70))
            g.text((px0 - 30, Y(v) - 8), "%d" % v, font=self._f3, fill=(170, 170, 170))
        for xx in range(px0, px1, 10):                                   # 성공 기준 (점선)
            g.line([xx, Y(d["goal"]), xx + 5, Y(d["goal"])], fill=(90, 220, 120), width=2)
        g.text((px0 + 4, Y(d["goal"]) - 20), T("성공 기준 %g mm" % d["goal"], "goal %g mm" % d["goal"]), font=self._f3, fill=(90, 220, 120))
        if len(self._btn) > 1:
            g.line([(X(t), Y(v)) for t, v in zip(self._t, self._btn)], fill=(255, 200, 60), width=3)
        if self._btn:
            g.ellipse([X(self._t[-1]) - 4, Y(self._btn[-1]) - 4, X(self._t[-1]) + 4, Y(self._btn[-1]) + 4], fill=(255, 230, 120))
        g.text((px0, py1 + 4), "0 s", font=self._f3, fill=(170, 170, 170))
        g.text((px1 - 36, py1 + 4), "%.1f s" % tmax, font=self._f3, fill=(170, 170, 170))
        # 숫자 요약
        yb = h - 46
        g.text((16, yb), T("지금 %.1f mm" % d["btn"], "now %.1f mm" % d["btn"]), font=self._f1, fill=(255, 200, 60))
        ok = d["success"]
        g.text((190, yb), T("유지 %.2f / %.1f s" % (d["hold"], d["hold_goal"]), "hold %.2f / %.1f s" % (d["hold"], d["hold_goal"])),
               font=self._f2, fill=(90, 220, 120) if ok else (200, 200, 200))
        g.text((370, yb), T("성공", "OK") if ok else "", font=self._f1, fill=(90, 220, 120))
        g.text((16, yb + 26), "t = %.2f s" % (d["k"] * d["dt"]), font=self._f3, fill=(150, 150, 150))
        return im

    def _aim(self):
        u = self.env.unwrapped
        import torch
        from pipet_regrasp.click import quat_apply
        p, q = u.pipette_pose()
        want = (p[0] + quat_apply(q[0:1], torch.tensor([_FOLLOW], device=p.device))[0]).cpu().numpy().astype(float)
        self._look = want if self._look is None or np.linalg.norm(want - self._look) > 0.15 else self._look + 0.35 * (want - self._look)
        org = u.scene.env_origins[0].cpu().numpy().astype(float)
        eye, tgt = (org + self._look + self._eye_off).tolist(), (org + self._look).tolist()
        try:
            # 녹화 카메라 (Kit perspective). Lab 의 영상 캡처는 처음 한 번만 cfg 의 eye/lookat 을 넣으므로 매 프레임 직접 옮긴다
            from isaacsim.core.rendering_manager import ViewportManager
            ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=tgt)
        except Exception as e:                                           # 카메라 제어가 없으면 고정 뷰 그대로
            print("[overlay] 카메라 따라가기 끔:", repr(e))
            self.follow = False

    def reset(self, **kw):
        out = self.env.reset(**kw)
        if self.follow:
            self._look = None
            self._aim()
        return out

    def _write(self):
        if self._n >= self.length:
            return
        self._calls += 1
        if self.follow:
            self._aim()
        if (self._calls - 1) % self.every:
            return
        frame = self.env.render()
        if frame is None:
            return
        d = self._data()
        if d["k"] <= 1 and self._t and self._t[-1] > d["dt"] * 2:        # 새 에피소드: 그래프 비우기
            self._btn, self._t = [], []
        self._t.append(d["k"] * d["dt"])
        self._btn.append(d["btn"])
        frame = np.asarray(frame)[..., :3]
        h = frame.shape[0] - frame.shape[0] % 2
        out = Image.new("RGB", (frame.shape[1] + PANEL_W, h))
        out.paste(Image.fromarray(frame[:h]), (0, 0))
        out.paste(self._panel(d, h), (frame.shape[1], 0))
        if self.scale != 1.0:
            w2, h2 = int(out.width * self.scale) // 2 * 2, int(out.height * self.scale) // 2 * 2
            out = out.resize((w2, h2), Image.LANCZOS)
        if self._writer is None:
            import imageio.v2 as iio
            fps = max(1, int(round(1.0 / (d["dt"] * self.every))))
            self._writer = iio.get_writer(self.path, fps=fps, codec="libx264", quality=8, macro_block_size=2)
        self._writer.append_data(np.asarray(out))
        self._n += 1
        if self._n >= self.length:
            self.close_video()

    def step(self, action):
        # 에피소드 끝 step 은 env 가 바로 리셋하므로, 리셋 전 마지막 화면은 못 잡는다 (그 앞 step 까지가 영상)
        out = self.env.step(action)
        self._write()
        return out

    def close_video(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            print("[overlay] 영상:", self.path)

    def close(self):
        self.close_video()
        return super().close()
