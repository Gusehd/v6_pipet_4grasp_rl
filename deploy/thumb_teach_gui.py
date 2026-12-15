"""thumb_teach_gui.py — run_push_tip.py --teach-thumb 의 창 (tkinter). 엄지 push_tip 자세를 관절별 0.5° 단위로 고치고 800 mA 로 눌러 본다.

키보드: 1-4 관절 고르기, ↑/↓ ±0.5°, Shift+↑/↓ ±2°, p 눌러 보기, k/h/n 눌러 본 결과, r 목표 = 지금 실제, u 출발 자세 = 지금 목표, s 저장, Esc 끝.
목표는 엄지 rdy 에서 시작한다 (CES push 90° 에서 시작하면 버튼에 막힌 채 목표만 멀리 있어서 0.5° 바꿔도 안 움직였다, 2026-12-10).
고치는 동안 엄지는 고친 자세로 300 mA 로 따라간다 (눌러도 약하게). 손 읽기·쓰기는 모두 이 창의 스레드 (= 메인) 에서 한다.
"""
import time
import tkinter as tk

import numpy as np

MAX_DEV_DEG = 40.0                  # CES rdy·push_tip 엄지 범위에서 이만큼 밖까지만 고칠 수 있다
REFRESH_MS = 200


class ThumbTeachGUI:
    """io: MsFullHand / FakeHand, goal: 20 관절 목표 (4지는 이미 정해진 값, 이 창은 [:4] 만 바꾼다), rdy: rdy_push_tip 20,
    edit: 고칠 엄지 4 (시작값), press_fn(goal, edit) -> (q20, cur20): 눌러 보기, save_fn(memo) -> 저장 경로, back_fn(goal): 엄지 rdy 로 되돌리기.
    trials 에 눌러 본 결과를 쌓는다."""

    def __init__(self, io, goal, rdy, edit, ces_push, press_fn, save_fn, back_fn, trials, fingers_txt, follow_ma, up):
        self.io, self.goal, self.rdy, self.edit = io, goal, np.asarray(rdy, dtype=np.float64), edit
        self.ces_push = np.asarray(ces_push[:4], dtype=np.float64)
        self.press_fn, self.save_fn, self.back_fn, self.trials = press_fn, save_fn, back_fn, trials
        self.follow_ma, self.up = follow_ma, up                          # up: 출발 자세 (press_fn·back_fn 이 같은 배열을 본다)
        self.saved, self.pending, self.j, self.dirty = None, None, 2, True
        self.root = r = tk.Tk()
        r.title("엄지 push_tip 고치기")
        f_big, f_mid = ("Noto Sans CJK KR", 16, "bold"), ("Noto Sans CJK KR", 12)
        tk.Label(r, text=f"4지: {fingers_txt}   ·   CES push_tip 엄지 = " + " ".join(f"{v:g}" for v in self.ces_push), font=f_mid).grid(row=0, column=0, columnspan=9, pady=6)
        for c, h in enumerate(["", "관절", "목표", "", "", "", "", "실제", "전류 mA"]):
            tk.Label(r, text=h, font=f_mid).grid(row=1, column=c)
        self.sel = tk.IntVar(value=self.j)
        self.v_goal, self.v_q, self.v_cur = [], [], []
        for k in range(4):
            row = 2 + k
            tk.Radiobutton(r, variable=self.sel, value=k, command=lambda: setattr(self, "j", self.sel.get())).grid(row=row, column=0)
            tk.Label(r, text=f"J{k}", font=f_big).grid(row=row, column=1, padx=6)
            self.v_goal.append(tk.StringVar())
            tk.Label(r, textvariable=self.v_goal[k], font=f_big, width=7).grid(row=row, column=2)
            for c, d in enumerate([-2.0, -0.5, 0.5, 2.0]):
                tk.Button(r, text=f"{d:+g}", width=4, font=f_mid, command=lambda k=k, d=d: self.nudge(k, d)).grid(row=row, column=3 + c, padx=1)
            self.v_q.append(tk.StringVar())
            self.v_cur.append(tk.StringVar())
            tk.Label(r, textvariable=self.v_q[k], font=f_mid, width=7).grid(row=row, column=7)
            tk.Label(r, textvariable=self.v_cur[k], font=f_mid, width=7).grid(row=row, column=8)
        bar = tk.Frame(r)
        bar.grid(row=6, column=0, columnspan=9, pady=8)
        self.b_press = tk.Button(bar, text="눌러 보기 800 mA (p)", font=f_mid, bg="#f2c94c", command=self.press)
        self.b_press.pack(side="left", padx=4)
        tk.Button(bar, text="엄지 rdy 로", font=f_mid, command=self.to_rdy).pack(side="left", padx=4)
        tk.Button(bar, text="고친 자세로 (300 mA)", font=f_mid, command=self.follow).pack(side="left", padx=4)
        tk.Button(bar, text="목표 = 지금 실제 (r)", font=f_mid, command=self.sync).pack(side="left", padx=4)
        tk.Button(bar, text="목표 = CES push", font=f_mid, command=self.load_ces).pack(side="left", padx=4)
        tk.Button(bar, text="엄지 펴기 (J2·J3 = 0)", font=f_mid, command=self.open_thumb).pack(side="left", padx=4)
        upf = tk.Frame(r)
        upf.grid(row=11, column=0, columnspan=9, pady=4)
        self.v_up = tk.StringVar()
        tk.Label(upf, textvariable=self.v_up, font=f_mid).pack(side="left")
        tk.Button(upf, text="출발 자세 = 지금 목표 (u)", font=f_mid, command=self.set_up).pack(side="left", padx=4)
        self._show_up()
        res = tk.Frame(r)
        res.grid(row=7, column=0, columnspan=9)
        tk.Label(res, text="눌러 본 결과:", font=f_mid).pack(side="left")
        self.b_res = [tk.Button(res, text=t, font=f_mid, state="disabled", command=lambda t=t: self.judge(t))
                      for t in ["딸깍 끝까지 (k)", "반만 (h)", "안 눌림 (n)"]]
        for b in self.b_res:
            b.pack(side="left", padx=3)
        self.e_trial = tk.Entry(res, width=24, font=f_mid)
        self.e_trial.pack(side="left", padx=4)
        sv = tk.Frame(r)
        sv.grid(row=8, column=0, columnspan=9, pady=6)
        tk.Label(sv, text="저장 메모:", font=f_mid).pack(side="left")
        self.e_memo = tk.Entry(sv, width=36, font=f_mid)
        self.e_memo.pack(side="left", padx=4)
        tk.Button(sv, text="저장 (s)", font=f_mid, command=self.save).pack(side="left", padx=4)
        tk.Button(sv, text="끝 (Esc)", font=f_mid, command=self.quit).pack(side="left", padx=4)
        self.v_status = tk.StringVar(value="목표 = 엄지 rdy (지금 자세). 값을 바꾸면 바로 그 자세로 300 mA 로 따라갑니다")
        tk.Label(r, textvariable=self.v_status, font=f_mid, fg="#1f4e9a").grid(row=9, column=0, columnspan=9, pady=4)
        self.lst = tk.Listbox(r, width=90, height=6, font=("Noto Sans Mono CJK KR", 10))
        self.lst.grid(row=10, column=0, columnspan=9, padx=8, pady=6)
        for key, fn in [("<Up>", lambda e: self.nudge(self.j, 0.5)), ("<Down>", lambda e: self.nudge(self.j, -0.5)),
                        ("<Shift-Up>", lambda e: self.nudge(self.j, 2.0)), ("<Shift-Down>", lambda e: self.nudge(self.j, -2.0)),
                        ("<Escape>", lambda e: self.quit())]:
            r.bind(key, fn)
        r.bind("<Key>", self._key)
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self._show()
        r.after(REFRESH_MS, self._refresh)

    def _key(self, e):
        if isinstance(e.widget, tk.Entry):                                  # 메모 칸에 쓰는 글자는 단축키로 안 본다
            return
        c = (e.char or "").lower()
        if c in ("1", "2", "3", "4"):
            self.j = int(c) - 1
            self.sel.set(self.j)
        elif c == "p":
            self.press()
        elif c in ("k", "h", "n") and self.pending is not None:
            self.judge({"k": "딸깍 끝까지 (k)", "h": "반만 (h)", "n": "안 눌림 (n)"}[c])
        elif c == "s":
            self.save()
        elif c == "r":
            self.sync()
        elif c == "u":
            self.set_up()

    def _show(self):
        for k in range(4):
            self.v_goal[k].set(f"{self.edit[k]:.1f}")

    def _refresh(self):
        try:
            r = self.io.read()
            for k in range(4):
                self.v_q[k].set(f"{r['q_deg'][k]:.1f}")
                self.v_cur[k].set(f"{r['cur_ma'][k]:.0f}")
        except Exception as e:                                             # 읽기 실패는 창에 보이고 계속
            self.v_status.set(f"읽기 실패: {e}")
        self.root.after(REFRESH_MS, self._refresh)

    def nudge(self, k, d):
        lo = min(self.ces_push[k], self.rdy[k]) - MAX_DEV_DEG
        hi = max(self.ces_push[k], self.rdy[k]) + MAX_DEV_DEG
        self.edit[k] = float(np.clip(self.edit[k] + d, lo, hi))
        self._show()
        self.dirty = True
        self.follow()

    def _show_up(self):
        self.v_up.set("출발 자세 (분주 뒤 엄지를 들어 둘 자세, 눌러 보기도 여기서 출발): " + " ".join(f"{v:.1f}" for v in self.up))

    def set_up(self):
        self.up[:] = self.edit
        self.dirty = True
        self._show_up()
        self.v_status.set("출발 자세를 지금 목표로 정함 - 이제 누를 자세를 맞추세요")

    def sync(self):
        """목표를 지금 실제 엄지 각도로 (막혀서 목표만 저 멀리 가 있을 때 - 0.5° 바꿔도 안 움직이는 것처럼 보인다)."""
        q = self.io.read()["q_deg"]
        self.edit[:] = np.round(np.asarray(q[:4], dtype=np.float64) * 2) / 2
        self._show()
        self.dirty = True
        self.follow()

    def open_thumb(self):
        """엄지 J0·J1 은 그대로, 굽힘 J2·J3 를 0 으로 (버튼에서 떨어진 자리에서 다시 다가가며 맞출 때). 1 초 램프."""
        start = self.goal[:4].copy()
        self.edit[2:4] = 0.0
        self._show()
        self.dirty = True
        n = 20
        for i in range(1, n + 1):
            s = i / n
            self.goal[:4] = start + (self.edit - start) * s * s * (3 - 2 * s)
            self.io.write(self.goal, self.follow_ma)
            time.sleep(0.05)
        self.v_status.set("엄지 펴짐 - J2·J3 를 올리며 버튼에 다가가세요")

    def load_ces(self):
        self.edit[:] = self.ces_push
        self._show()
        self.dirty = True
        self.follow()

    def follow(self):
        self.goal[:4] = self.edit
        self.io.write(self.goal, self.follow_ma)
        self.v_status.set("고친 자세로 따라가는 중 (300 mA)")

    def to_rdy(self):
        self.back_fn(self.goal)
        self.v_status.set("엄지 rdy")

    def press(self):
        if self.pending is not None:
            self.v_status.set("먼저 앞 시도의 결과 (k / h / n) 를 골라 주세요")
            return
        self.v_status.set("출발 자세 -> 고친 자세 800 mA 로 누르는 중 (2.5 초) ...")
        self.root.update()
        q, cur = self.press_fn(self.goal, self.edit.copy())
        self.pending = {"t": time.strftime("%H:%M:%S"), "up_thumb_deg": [round(float(v), 2) for v in self.up], "push_thumb_deg": [round(float(v), 2) for v in self.edit],
                        "pressed_q_deg": [round(float(v), 2) for v in q], "pressed_cur_ma": [round(float(v), 1) for v in cur]}
        self.v_status.set("눌린 엄지 " + " ".join(f"{v:.1f}" for v in q[:4]) + "  전류 " + " ".join(f"{v:.0f}" for v in cur[:4])
                          + " mA  ->  결과를 골라 주세요 (엄지는 출발 자세로 돌아옴)")
        self.b_press.config(state="disabled")
        for b in self.b_res:
            b.config(state="normal")

    def judge(self, result):
        t = dict(self.pending, result=result.split(" (")[0], memo=self.e_trial.get().strip())
        self.trials.append(t)
        self.pending, self.dirty = None, True
        self.e_trial.delete(0, "end")
        self.lst.insert("end", f"{t['t']}  목표 {t['push_thumb_deg']}  -> 눌린 J0-3 {t['pressed_q_deg'][:4]}  {t['result']} {t['memo']}")
        self.b_press.config(state="normal")
        for b in self.b_res:
            b.config(state="disabled")
        self.v_status.set(f"기록함 ({len(self.trials)} 번째). 고치고 다시 눌러 보거나 저장")

    def save(self):
        if self.pending is not None:
            self.judge("결과 안 고름 (n)")
        self.saved = self.save_fn(self.e_memo.get().strip())
        self.dirty = False
        self.v_status.set(f"저장 {self.saved}")

    def quit(self):
        if self.dirty:                                                     # 저장 뒤 바꾼 게 있으면 저장
            self.save()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.saved
