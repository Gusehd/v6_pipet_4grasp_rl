"""이 PC 의 실행 환경이 기준 (docs/ENVIRONMENT.md) 과 같은지 확인한다. Isaac Sim 을 띄우지 않는다 (수 초).

    source ~/env_isaaclab/bin/activate && python scripts/check_env.py
다르면 '다름' 으로 표시한다. 핵심 (Isaac Sim, Isaac Lab, torch, rsl-rl-lib, wandb) 이 다르면 종료 코드 1.
"""
import importlib.metadata as md
import os
import platform
import subprocess
import sys

# 기준: 2026-11-21, 두 PC (원래 5090 PC, ai5090) 에서 같은 값으로 맞춘 것
EXPECT = {                      # 패키지: (기준 버전, 핵심인가)
    "isaacsim": ("6.0.1.0", True),
    "isaaclab": ("6.1.16", True),
    "isaaclab-physx": ("1.1.3", True),
    "isaaclab-rl": ("0.5.7", True),
    "torch": ("2.10.0+cu128", True),
    "rsl-rl-lib": ("5.0.1", True),
    "wandb": ("0.27.2", True),      # 0.31 은 rsl_rl 5.0.1 과 안 맞는다 (Settings(start_method=...) 오류)
    "pipet-lab": ("0.1.0", True),
    "gymnasium": ("1.2.1", False),
    "numpy": ("2.5.5", False),
    "scipy": ("1.17.0", False),
    "warp-lang": ("1.13.0", False),
    "tensordict": ("0.15.6", False),
    "imageio": ("2.37.2", False),
    "imageio-ffmpeg": ("0.8.1", False),
}
LAB_COMMIT = "51b4fb54184f"      # Isaac Lab (v3.0.0-beta2.patch1 뒤 4 번째 커밋, 2026-07-14)
PY = "3.12"


def sh(cmd, cwd=None):
    try:
        return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def main():
    bad = False
    print("OS      :", sh("lsb_release -ds") or platform.platform(), "/ 커널", platform.release())
    print("GPU     :", sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader") or "nvidia-smi 없음")
    print("RAM     :", sh("free -g | awk 'NR==2{print $2\" GB\"}'"))
    ok = platform.python_version().startswith(PY)
    print("Python  : %s  %s" % (platform.python_version(), "" if ok else "<- 다름 (기준 %s)" % PY))
    bad |= not ok
    for name, (want, core) in EXPECT.items():
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = "없음"
        same = got == want
        print("%-16s: %-16s %s" % (name, got, "" if same else "<- 다름 (기준 %s)%s" % (want, " [핵심]" if core else "")))
        bad |= core and not same
    lab = os.environ.get("ISAACLAB") or next((d for d in (os.path.expanduser("~/IsaacLab_3.0.0"), os.path.expanduser("~/IsaacLab"))
                                              if os.path.isfile(os.path.join(d, "isaaclab.sh"))), "")
    commit = sh("git rev-parse HEAD", cwd=lab) if lab else ""
    same = commit.startswith(LAB_COMMIT)
    print("Isaac Lab 폴더  : %s  커밋 %s %s" % (lab or "못 찾음", commit[:12] or "?", "" if same else "<- 다름 (기준 %s)" % LAB_COMMIT))
    bad |= not same
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("이 레포         : %s @ %s" % (sh("git rev-parse --abbrev-ref HEAD", cwd=repo), sh("git rev-parse --short HEAD", cwd=repo)))
    for n in ("pipette_scan", "robot_v6fr"):
        p = os.path.join(repo, "assets", "usd", n)
        print("USD %-12s: %s" % (n, "있음" if os.path.isdir(p) and os.listdir(p) else "없음 -> scripts/convert_assets.py --only " + n))
    print("\n결과:", "핵심 버전이 기준과 다름" if bad else "기준과 같음")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
