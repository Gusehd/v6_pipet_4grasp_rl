"""L1 장면 확인: 로봇 (approach + ready) + 거치대 + 피펫 1 env.

1. 관절 26 개 (팔 6 + 손 20) 이름·한계, 힘 센서 link 13 개가 Lab articulation 에 있는지
2. j6_Link 자세가 numpy FK (kinematics.py) 와 같은지 -> 로봇 root yaw 180°, 쿼터니언 순서 확인
3. 피펫이 거치대에 서 있는지: N 초 동안 위치 이동 / 기울기
4. 손 자세 (ready, grasp0, grasp2, rdy_push_tip) 를 순간이동해 손가락 link 위치 (palm 기준) 를 URDF FK 와 비교
   -> USD 변환이 손 관절 축·부호를 바꾸지 않았는지. (upstream tools/inspect_hand.py 의 대조 대상)

실행: ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/check_scene.py            (헤드리스)
      ~/IsaacLab_3.0.0/isaaclab.sh -p scripts/check_scene.py --viz kit --hold 60   (화면으로 보기)
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="L1 장면 확인")
parser.add_argument("--settle", type=float, default=3.0, help="피펫 정착 확인 시간 [s]")
parser.add_argument("--hold", type=float, default=0.0, help="끝나고 화면을 유지할 시간 [s] (viewer 용)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from pipet_regrasp.demo import ARM_DOFS, HAND_DOFS, Demo  # noqa: E402
from pipet_regrasp.kinematics import fk_world, urdf_link_poses  # noqa: E402
from pipet_regrasp.scene_cfg import BUTTON_TARGETS, LAB, SIM, PipetSceneCfg, approach_state, filter_hand_self_pairs  # noqa: E402

SENSOR_LINKS = ["rh_Finger01_S01", "rh_Finger01_S02", "rh_Finger02_S03", "rh_Finger02_S04",
                "rh_Finger03_S05", "rh_Finger03_S06", "rh_Finger04_S07", "rh_Finger04_S08",
                "rh_Finger05_S09", "rh_Finger05_S10", "rh_Palm_01", "rh_Palm_02", "rh_Palm_03"]
HAND_POSES = ["ready", "grasp0", "grasp2", "rdy_push_tip"]


def np0(x):
    return x.torch[0].detach().cpu().numpy().astype(float)


def main():
    cfg = sim_utils.SimulationCfg(dt=1.0 / LAB["physics_hz"], device=args.device)
    cfg.physics_material.static_friction = cfg.physics_material.dynamic_friction = LAB["friction"]
    sim = sim_utils.SimulationContext(cfg)
    scene = InteractiveScene(PipetSceneCfg(num_envs=1, env_spacing=SIM["env_spacing_m"]))
    if LAB.get("self_collision"):
        print("손 자기 충돌 필터 쌍:", filter_hand_self_pairs())
    sim.reset()
    robot, pip = scene["robot"], scene["pipette"]
    origin = scene.env_origins[0].cpu().numpy()
    dt = sim.get_physics_dt()
    sim.set_camera_view(origin + np.array([1.3, -0.6, 0.6]), origin + np.array([0.6, 0.1, 0.2]))

    # sim.reset() 은 init_state 관절각을 쓰지 않는다 (0 에서 시작) -> 기본 상태를 직접 써넣는다
    for a in (robot, pip):
        pose = a.data.default_root_pose.torch.clone()
        pose[:, :3] += scene.env_origins
        a.write_root_pose_to_sim_index(root_pose=pose)
        a.write_root_velocity_to_sim_index(root_velocity=a.data.default_root_vel.torch.clone())
        a.write_joint_position_to_sim_index(position=a.data.default_joint_pos.torch.clone())
        a.write_joint_velocity_to_sim_index(velocity=a.data.default_joint_vel.torch.clone())
    scene.reset()

    # 버튼 예압 목표
    pj = [pip.joint_names.index(n) for n in BUTTON_TARGETS]
    pip.set_joint_position_target_index(target=torch.tensor([list(BUTTON_TARGETS.values())], device=sim.device),
                                        joint_ids=pj)
    robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch.clone())

    def step(n=1):
        for _ in range(n):
            scene.write_data_to_sim()
            sim.step(render=not args.headless)
            scene.update(dt)

    ok = {}
    # ---- 1. 관절·link
    names = robot.joint_names
    lim = np0(robot.data.joint_pos_limits)
    missing = [n for n in ARM_DOFS + HAND_DOFS if n not in names]
    print("\n[1] 로봇 관절 %d 개 (팔 6 + 손 20 기대), 없는 관절: %s" % (len(names), missing or "없음"))
    print("    피펫 관절 %s" % pip.joint_names)
    lost = [s for s in SENSOR_LINKS if s not in robot.body_names]
    print("    body %d 개, 힘 센서 link %d / 13%s" % (len(robot.body_names), 13 - len(lost), (" 없음: %s" % lost) if lost else ""))
    d = Demo()
    hand_lim_err = max(max(abs(lim[names.index(n), 0] - lo), abs(lim[names.index(n), 1] - hi))
                       for n, lo, hi in zip(HAND_DOFS, d.lower, d.upper))
    print("    손 관절 한계 vs configs/hand_v6_force.yaml 최대 차이 %.1e rad" % hand_lim_err)
    ok["관절·link"] = len(names) == 26 and not missing and not lost and hand_lim_err < 1e-3

    # ---- 2. 팔 FK
    step(1)
    q = approach_state()
    q_arm = np.array([q[n] for n in ARM_DOFS])
    bi = robot.body_names.index("j6_Link")
    p_sim = np0(robot.data.body_pos_w)[bi] - origin
    r_sim = R.from_quat(np0(robot.data.body_quat_w)[bi])
    p_fk, r_fk = fk_world(q_arm)
    p_dm, r_dm = d.flange_world_rot("approach")
    e_p, e_r = np.linalg.norm(p_sim - p_fk), (r_sim * r_fk.inv()).magnitude()
    print("\n[2] j6_Link sim vs FK: 위치 %.2f mm, 자세 %.2f deg   (demo approach 목표와 %.2f mm)"
          % (e_p * 1e3, math.degrees(e_r), np.linalg.norm(p_sim - p_dm) * 1e3))
    ok["팔 FK"] = e_p < 2e-3 and e_r < math.radians(1.0)

    # ---- 3. 피펫 정착
    p0 = np0(pip.data.root_pos_w) - origin
    step(int(args.settle / dt))
    p1 = np0(pip.data.root_pos_w) - origin
    up = R.from_quat(np0(pip.data.root_quat_w)).apply([0, 0, 1])
    tilt = math.degrees(math.acos(min(1.0, up[2])))
    hq = np0(robot.data.joint_pos)[[names.index(n) for n in HAND_DOFS]]
    print("\n[3] 피펫 %.1f s 뒤: 이동 %.1f mm (z %+.1f mm), 기울기 %.1f deg, 버튼 위치 %s mm"
          % (args.settle, np.linalg.norm(p1 - p0) * 1e3, (p1 - p0)[2] * 1e3, tilt,
             np.round(np0(pip.data.joint_pos) * 1e3, 2)))
    _e = np.degrees(np.abs(hq - d.hand_rad("ready"))); print("    손 ready 유지 오차 최대 %.1f deg (PD 강성 2.32, 중력) - 큰 관절 %s" % (_e.max(), [(HAND_DOFS[i], round(float(_e[i]), 1)) for i in np.argsort(-_e)[:4]]))
    ok["피펫 정착"] = np.linalg.norm(p1 - p0) < 5e-3 and tilt < 5.0

    # ---- 4. 손 자세 FK 대조 (피펫을 치우고 순간이동)
    far = pip.data.default_root_pose.torch.clone()
    far[:, :3] = scene.env_origins + torch.tensor([0.0, 0.8, 0.2], device=sim.device)
    pip.write_root_pose_to_sim_index(root_pose=far)
    hid = [names.index(n) for n in HAND_DOFS]
    palm = robot.body_names.index("rh_Palm")
    links = [n for n in robot.body_names if n.startswith("rh_Finger")]
    print("\n[4] 손 자세 순간이동 -> 손가락 link 위치 (palm 기준) sim vs URDF FK")
    worst = 0.0
    for name in HAND_POSES:
        qh = d.hand_rad(name)
        jp = robot.data.joint_pos.torch.clone()
        jp[0, hid] = torch.tensor(qh, dtype=jp.dtype, device=sim.device)
        robot.write_joint_position_to_sim_index(position=jp)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp))
        robot.set_joint_position_target_index(target=jp)
        step(1)
        bp, bq = np0(robot.data.body_pos_w), np0(robot.data.body_quat_w)
        r_palm = R.from_quat(bq[palm])
        qd = dict(zip(ARM_DOFS, np0(robot.data.joint_pos)[[names.index(n) for n in ARM_DOFS]]))
        qd.update(dict(zip(HAND_DOFS, np0(robot.data.joint_pos)[hid])))
        fk = urdf_link_poses(qd)
        fp_palm, fr_palm = fk["rh_Palm"]
        errs, tips = [], {}
        for n in links:
            loc_sim = r_palm.inv().apply(bp[robot.body_names.index(n)] - bp[palm])
            loc_fk = fr_palm.inv().apply(fk[n][0] - fp_palm)
            errs.append(np.linalg.norm(loc_sim - loc_fk))
            if n.endswith("_S01") or n.endswith(("_S04", "_S06", "_S08", "_S10")) or n.endswith("_S02"):
                tips[n] = loc_sim
        worst = max(worst, max(errs))
        print("  %-13s link %d 개 최대 차이 %.2f mm" % (name, len(links), max(errs) * 1e3))
        for n, v in tips.items():
            print("      %-17s palm %s mm" % (n, np.round(v * 1e3, 1)))
    ok["손 FK"] = worst < 2e-3

    print("\n요약:", {k: ("OK" if v else "확인 필요") for k, v in ok.items()})
    if args.hold > 0:
        step(int(args.hold / dt))


if __name__ == "__main__":
    main()
    app.close()
