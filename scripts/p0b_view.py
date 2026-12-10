"""저장한 rdy_push_tip 시작 상태 (p0b_stage_trace.py 의 A) 를 손 주위 네 방향에서 찍어 한 장으로 (2026-12-09, 걸이가 손가락에 걸렸나 보기).
    ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/p0b_view.py --headless --state logs/p4/p0b/trace_skip_a.pt --out logs/p4/p0b/view_skip_a.png
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--state", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--dist", type=float, default=0.22)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pipet_regrasp.sim import PipetSim  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    A = torch.load(args.state, weights_only=False)["A"]
    sc = PipetSim(num_envs=1, device=args.device, render=True)
    from pipet_regrasp.rec_cam import RecCam
    dev = sc.device
    q = A["joint_pos"].to(dev)
    sc.reset_state(q[sc.arm_idx].cpu().numpy(), q[sc.hand_idx].cpu().numpy())
    sc.set_arm_joint_target(q[sc.arm_idx])
    sc.set_hand_target(A["hand_goal"].to(dev), A["hand_goal_ma"].to(dev))
    pose = A["pip_root_pose"].to(dev)[None].clone()
    pose[:, :3] += sc.origins
    sc.pip.write_root_pose_to_sim_index(root_pose=pose)
    sc.pip.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
    sc.pip.write_joint_position_to_sim_index(position=A["pip_joint_pos"].to(dev)[None].contiguous())
    sc.scene.write_data_to_sim()
    for _ in range(int(0.3 / sc.dt)):
        sc.physics_step()
    c = (sc.body_pos(sc.palm_body)[0] + sc.origins[0]).cpu().numpy()
    W, H = 720, 540
    d = args.dist
    views = [("앞", (d, 0, 0.05)), ("뒤", (-d, 0, 0.05)), ("옆 +y", (0, d, 0.05)), ("옆 -y", (0, -d, 0.05)), ("위", (0.02, 0.0, d)), ("아래", (0.02, 0.0, -d))]
    cams = [RecCam("v%d" % i, tuple(c + np.array(o)), tuple(c), W, H, focal=18.0) for i, (_, o) in enumerate(views)]
    for _ in range(6):
        sc.step(1)
    im = Image.new("RGB", (3 * W, 2 * H), (20, 22, 26))
    font = ImageFont.truetype(FONT, 26)
    for i, (cam, (name, _)) in enumerate(zip(cams, views)):
        x, y = (i % 3) * W, (i // 3) * H
        im.paste(Image.fromarray(cam.rgb()), (x, y))
        ImageDraw.Draw(im).text((x + 12, y + 8), name, font=font, fill=(255, 230, 80))
    ff = np.round(sc.finger_force()[0].cpu().numpy(), 1)
    ImageDraw.Draw(im).text((12, 2 * H - 40), "손가락 힘 엄지~소지 %s N, 손바닥 %.1f N" % (ff, float(sc.sensor_force()[0, -3:].sum())), font=font, fill=(255, 255, 255))
    im.save(args.out)
    print("[view] 저장", args.out, ff, flush=True)


if __name__ == "__main__":
    main()
    app.close()
