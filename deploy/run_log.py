"""실기 실행 기록 (2026-12-15). 정책·규칙 둘 다 같은 형식으로 남겨 sim 과 나란히 비교한다 (scripts/real2sim_probe.py --real 로 읽힘).

    from run_log import RunLog
    log = RunLog("logs_real/1215", tag="P4H_d2_S_tact0", trial=3, note="피펫, 받침 있음")
    while not r.done:
        tgt, ma = r.step(q, qd, cur_ma_20, tactile_hpa_18)
        log.add(q, qd, cur_ma_20, tactile_hpa_18, tgt, ma, runner=r)   # 규칙만 돌릴 때는 runner=None, tgt = 보낸 목표 (rad)
        send_all(r.rad_to_deg(tgt), ma)
    log.save(click=True, drop=False, memo="대기 중 2 mm 아래로, 누를 때 5° 기울어짐")

저장: <dir>/<tag>_<trial>.npz (q, qd, current, tactile, target, ma, obs, act, k, t) + 같은 이름 .json (결과 메모).
단위: q·qd·target = rad (runner 와 같은 관절 순서 HAND_DOFS), current = mA, tactile = hPa (실기 채널 순서 18), t = s.
npz 의 q·current·tactile 키는 real2sim_probe.py 의 실기 기록 형식과 같다.
"""
import json
import os
import time

import numpy as np


class RunLog:
    def __init__(self, out_dir: str, tag: str, trial: int, note: str = ""):
        self.out_dir, self.tag, self.trial, self.note = out_dir, tag, int(trial), note
        self.rows = {k: [] for k in ("q", "qd", "current", "tactile", "target", "ma", "obs", "act", "k", "t", "dt_ms")}
        self.t0 = time.time()
        self._last = None

    def add(self, q, qd, cur_ma, tactile_hpa, target, ma, runner=None):
        now = time.time()
        f = lambda x, n: np.asarray(x, dtype=np.float64).reshape(-1)[:n] if x is not None else np.full(n, np.nan)
        self.rows["q"].append(f(q, 20))
        self.rows["qd"].append(f(qd, 20))
        self.rows["current"].append(f(cur_ma, 20))
        self.rows["tactile"].append(f(tactile_hpa, 18))
        self.rows["target"].append(f(target, 20))
        self.rows["ma"].append(f(ma, 20))
        obs = getattr(runner, "last_obs", None) if runner is not None else None
        act = getattr(runner, "act_used", None) if runner is not None else None
        self.rows["obs"].append(np.asarray(obs, dtype=np.float64) if obs is not None else np.full(1, np.nan))
        self.rows["act"].append(f(act, 20))
        self.rows["k"].append(int(getattr(runner, "k", -1)) if runner is not None else len(self.rows["k"]))
        self.rows["t"].append(now - self.t0)
        self.rows["dt_ms"].append((now - self._last) * 1e3 if self._last else np.nan)   # 한 step 주기 (50 ms 넘으면 늦음)
        self._last = now

    def save(self, click=None, drop=None, memo=""):
        os.makedirs(self.out_dir, exist_ok=True)
        base = os.path.join(self.out_dir, f"{self.tag}_{self.trial:02d}")
        d = {}
        for k, v in self.rows.items():
            if k == "obs":
                n = max((len(x) for x in v), default=1)
                d[k] = np.stack([np.pad(x, (0, n - len(x)), constant_values=np.nan) for x in v]) if v else np.zeros((0, n))
            else:
                d[k] = np.asarray(v)
        np.savez(base + ".npz", **d)
        dt = d["dt_ms"][np.isfinite(d["dt_ms"])] if len(d["dt_ms"]) else np.zeros(0)
        meta = {"tag": self.tag, "trial": self.trial, "note": self.note, "steps": len(d["t"]),
                "click": click, "drop": drop, "memo": memo,
                "max_cur_ma": float(np.nanmax(d["current"])) if len(d["t"]) else None,
                "step_ms_max": float(dt.max()) if len(dt) else None, "step_ms_over50": int((dt > 50).sum()) if len(dt) else 0,
                "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(base + ".json", "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=1)
        print(f"[RunLog] 저장 {base}.npz ({meta['steps']} step, 최대 전류 {meta['max_cur_ma']} mA, 50 ms 넘은 step {meta['step_ms_over50']})")
        return base
