"""장면: FR5 + V6_Force_R (yaw 180°), Novus 피펫, 거치대 (상자 3 개).

upstream envs/scene.py (Isaac Gym) 의 설정값을 Isaac Lab 설정으로 옮겼다. 값 출처는 upstream configs/sim.yaml,
pipette.yaml. 피펫·거치대 위치는 layout.py (demo_1 approach 자세 기준).
USD 는 scripts/convert_assets.py 가 만든다 (assets/usd/).
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from pipet_regrasp.demo import ARM_DOFS, HAND_DOFS, REPO, ROBOT_ROT_XYZW, Demo, load_yaml, robot_files
from pipet_regrasp.kinematics import ik_world
from pipet_regrasp.layout import holder_fixtures, pipette_start

USD_DIR = os.path.join(REPO, "assets", "usd")
ROBOT_USD = robot_files()[1]      # configs/sim_lab.yaml hand_model

SIM = load_yaml("configs", "sim.yaml")


def _lab_yaml():
    import yaml

    with open(os.path.join(REPO, "configs", "sim_lab.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


LAB = _lab_yaml()                 # 이 레포에서 upstream 과 다르게 쓰는 값 (configs/sim_lab.yaml)
# 피펫 USD: upstream 그대로 (패들 14 mm) 또는 이젝터 패들을 길게 만든 것 (sim_lab.yaml pipette_model, 2026-11-20)
from pipet_regrasp.pipette_variant import load as _pip_variant  # noqa: E402

_PIP_NAME = _pip_variant()["usd_name"]                                  # 변형: pipet_regrasp/pipette_variant.py
PIPETTE_USD = os.path.join(USD_DIR, _PIP_NAME, _PIP_NAME, _PIP_NAME + ".usda")
PIP = load_yaml("configs", "pipette.yaml")
HAND = SIM["hand"]
# 손 모터 값: upstream sim.yaml (강성 2.32, 감쇠 0.05) + sim_lab.yaml hand_armature 가 예전 값. sim_lab.yaml hand_actuator 가 있으면 그 값으로 덮는다 (main 7e5cc44 와 같은 구조).
HAND_ACT = dict(stiffness=float(HAND["stiffness"]), damping=float(HAND["damping"]), armature=float(LAB.get("hand_armature", 0.0)), velocity_limit=None,
                effort_limit=float(HAND["torque_limit_nm"]))
if os.environ.get("HAND_ACTUATOR", "") != "upstream":
    HAND_ACT.update({k: (None if v is None else float(v)) for k, v in (LAB.get("hand_actuator") or {}).items()})
# 실험용 덮어쓰기 (2026-11-30 A1: 우리 값 vs 동료 R15 값 비교). 예: HAND_ACT_SET="armature=0.00016,velocity_limit=2.5,effort_limit=0.23"
for _kv in filter(None, os.environ.get("HAND_ACT_SET", "").split(",")):
    _k, _v = _kv.split("=")
    HAND_ACT[_k.strip()] = None if _v.strip().lower() == "none" else float(_v)


def approach_state(hand_pose="ready"):
    """리셋 자세: 팔 = demo_1 approach (IK), 손 = demo_1 hand_pose. {관절 이름: rad}."""
    d = Demo()
    p, r = d.flange_world_rot("approach")
    q_arm, ep, er = ik_world(p, r, d.arm_joint_rad("home"))
    assert ep < 1e-4 and er < 1e-3, "approach IK 실패 (%.2e m, %.2e rad)" % (ep, er)
    q = dict(zip(ARM_DOFS, (float(x) for x in q_arm)))
    q.update(zip(HAND_DOFS, (float(x) for x in d.hand_rad(hand_pose))))
    return q


ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_USD,
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # upstream 은 로봇 자기 충돌 끔. 2026-11-18: 손가락끼리 뚫고 들어가 켬 (동료 V6 학습 설정, configs/sim_lab.yaml)
            enabled_self_collisions=bool(LAB.get("self_collision", False)),
            solver_position_iteration_count=SIM["position_iterations"],
            solver_velocity_iteration_count=SIM["velocity_iterations"],
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=SIM["contact_offset"], rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=ROBOT_ROT_XYZW, joint_pos=approach_state()),
    actuators={
        # 팔: 위치 제어 (upstream: stiffness 20000, damping 1000). 스크립트 경로를 따라간다.
        "arm": ImplicitActuatorCfg(joint_names_expr=["j[1-6]"], stiffness=SIM["arm"]["stiffness"],
                                   damping=SIM["arm"]["damping"]),
        # 손: implicit PD (PhysX 내부). 값은 upstream configs/sim.yaml.
        # explicit (IdealPDActuatorCfg) 는 손가락 link 관성이 작아 dt 1/240 에서 발산한다 (2026-11-17 확인:
        # 0.1 s 만에 관절 90° 튐). 팀원 Isaac Gym 도 implicit 구동 + 토크는 PD 식 계산이었다.
        # data.applied_torque = Lab 이 PD 식으로 추정해 effort_limit 로 자른 값 -> 토크·전류 지표로 쓴다 (L2 에서 확인).
        # 전류 상한 clamp (목표를 q ± goal_ma / kp 로 묶기) 는 env 의 _apply_action 에서 한다 (L2).
        # 강성 · 감쇠 · 회전자 관성 · 속도 한계 · 토크 한계는 HAND_ACT (sim_lab.yaml hand_actuator, 2026-11-27 은 강성 · 감쇠만. HAND_ACTUATOR=upstream 이면 예전 값)
        "hand": ImplicitActuatorCfg(joint_names_expr=["rh_F0[1-5]_J0[1-4]"], stiffness=HAND_ACT["stiffness"],
                                    damping=HAND_ACT["damping"], effort_limit_sim=HAND_ACT["effort_limit"],
                                    velocity_limit_sim=HAND_ACT["velocity_limit"],
                                    friction=HAND_ACT.get("friction", HAND["joint_friction_nm"]),   # 12-28: HAND_ACT_SET="friction=0.05" 로 덮을 수 있게 (기본값 그대로)
                                    armature=HAND_ACT["armature"]),
    },
    soft_joint_pos_limit_factor=1.0,
)


def _pipette_cfg():
    pos, rot = pipette_start()
    b = PIP["buttons"]
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Pipette",
        spawn=sim_utils.UsdFileCfg(
            usd_path=PIPETTE_USD,
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=SIM["position_iterations"],
                solver_velocity_iteration_count=SIM["velocity_iterations"],
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=SIM["contact_offset"], rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(x) for x in pos), rot=tuple(float(x) for x in rot),
            joint_pos={n: 0.0 for n in b},
        ),
        actuators={
            # 버튼 = 위치 구동 스프링, 목표 < 0 으로 예압 (assumed, upstream configs/pipette.yaml)
            n: ImplicitActuatorCfg(joint_names_expr=[n], stiffness=b[n]["stiffness"], damping=b[n]["damping"],
                                   effort_limit_sim=b[n]["effort_n"], armature=PIP["armature"])
            for n in b
        },
        soft_joint_pos_limit_factor=1.0,
    )


PIPETTE_CFG = _pipette_cfg()
BUTTON_TARGETS = {n: v["target_m"] for n, v in PIP["buttons"].items()}


def _holder_cfgs():
    out = {}
    for f in holder_fixtures():
        out[f["name"]] = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + f["name"].capitalize(),
            spawn=sim_utils.CuboidCfg(
                size=tuple(float(x) for x in f["size"]),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=SIM["contact_offset"], rest_offset=0.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=f["color"]),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(float(x) for x in f["pos"]),
                                                    rot=tuple(float(x) for x in f["rot"])),
        )
    return out


HOLDER_CFGS = _holder_cfgs()
_HOLDER_LIST = (list(HOLDER_CFGS.values()) + [None] * 12)[:12]
assert len(HOLDER_CFGS) <= 12


@configclass
class PipetSceneCfg(InteractiveSceneCfg):
    """1 env = 로봇 + 피펫 + 거치대. 책상 윗면 = 바닥 z 0 (upstream 과 같은 가정)."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    robot: ArticulationCfg = ROBOT_CFG
    pipette: ArticulationCfg = PIPETTE_CFG
    # 거치대 상자 (layout.holder_fixtures). 모양마다 개수가 달라 자리 12 개를 두고 남는 것은 None (장면이 건너뜀)
    holder_a: AssetBaseCfg | None = _HOLDER_LIST[0]
    holder_b: AssetBaseCfg | None = _HOLDER_LIST[1]
    holder_c: AssetBaseCfg | None = _HOLDER_LIST[2]
    holder_d: AssetBaseCfg | None = _HOLDER_LIST[3]
    holder_e: AssetBaseCfg | None = _HOLDER_LIST[4]
    holder_f: AssetBaseCfg | None = _HOLDER_LIST[5]
    holder_g: AssetBaseCfg | None = _HOLDER_LIST[6]
    holder_h: AssetBaseCfg | None = _HOLDER_LIST[7]
    holder_i: AssetBaseCfg | None = _HOLDER_LIST[8]
    holder_j: AssetBaseCfg | None = _HOLDER_LIST[9]
    holder_k: AssetBaseCfg | None = _HOLDER_LIST[10]
    holder_l: AssetBaseCfg | None = _HOLDER_LIST[11]


def enable_contact_reports(root="/World/envs"):
    """root 아래 모든 강체에 PhysxContactReportAPI 를 붙인다. InteractiveScene 생성 뒤, sim.reset() 전에 부른다.

    URDF importer 3.0 의 USD 는 link 가 중첩 (base_link/j1_Link/...) 이라 activate_contact_sensors=True 가
    맨 위 base_link 에만 붙고 멈춘다 (2026-11-17 확인) -> 손가락 접촉 센서가 body 를 못 찾는다.
    """
    import omni.usd
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)
            n += 1
    return n


def _hand_group(name):
    """손 body -> 묶음: ("palm", 0) / (손가락 1–5, 마디 1–5, 센서는 붙은 마디)."""
    if name == "rh_Palm" or name.startswith("rh_Palm_"):
        return ("palm", 0)
    if name.startswith("rh_Finger0"):
        f = int(name[10])
        if "_Link0" in name:
            return (f, int(name[-1]))
        s = int(name.split("_S")[1])                                     # 센서: 홀수 = 2 번째 마디 (엄지는 3), 짝수 = 그 다음
        return (f, 3 if f == 1 and s % 2 == 1 else (4 if f == 1 else (2 if s % 2 == 1 else 3)))
    return None


def filter_hand_self_pairs(root="/World/envs"):
    """자기 충돌을 켤 때 (configs/sim_lab.yaml self_collision) 실제로는 닿지 않는 쌍을 끈다.

    볼록 껍데기 충돌 형상은 관절 근처에서 이웃 link 와 겹친다. PhysX 는 부모-자식만 자동으로 거른다 ->
    (2026-11-18 check_scene) ready 자세에서 엄지 J2 가 52° 밀렸다. 끄는 쌍:
      - 같은 손가락 안의 모든 link·센서
      - 손바닥 (센서 포함) <-> 각 손가락 1·2 마디 (뿌리)
    남는 충돌: 손가락끼리, 손끝 (3 마디 이후) <-> 손바닥, 손 <-> 피펫·거치대.
    InteractiveScene 생성 뒤, sim.reset() 전에 부른다.
    """
    import omni.usd
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    envs = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            g = _hand_group(prim.GetName())
            if g is not None:
                env = str(prim.GetPath()).split("/Robot")[0]
                envs.setdefault(env, []).append((prim, g))
    n = 0
    for bodies in envs.values():
        for i, (pa, ga) in enumerate(bodies):
            rel = None
            for pb, gb in bodies[i + 1:]:
                same_finger = ga[0] == gb[0]
                palm_root = (ga[0] == "palm" and gb[0] != "palm" and gb[1] <= 2) or \
                            (gb[0] == "palm" and ga[0] != "palm" and ga[1] <= 2)
                # self_collision_pairs: "thumb" = 엄지 <-> 다른 손가락만 남김 (검지–소지끼리는 끔, 속도 2026-11-18)
                others = (LAB.get("self_collision_pairs", "all") == "thumb" and ga[0] != "palm" and gb[0] != "palm"
                          and ga[0] != gb[0] and 1 not in (ga[0], gb[0]))
                if same_finger or palm_root or others:
                    if rel is None:
                        rel = UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel()
                    rel.AddTarget(pb.GetPath())
                    n += 1
    return n


# 힘 센서 link (upstream envs/scene.py 와 같다): 손가락당 2 개 (엄지부터) + 손바닥 3 개
FINGER_SENSORS = ["rh_Finger01_S01", "rh_Finger01_S02", "rh_Finger02_S03", "rh_Finger02_S04",
                  "rh_Finger03_S05", "rh_Finger03_S06", "rh_Finger04_S07", "rh_Finger04_S08",
                  "rh_Finger05_S09", "rh_Finger05_S10"]
PALM_SENSORS = ["rh_Palm_01", "rh_Palm_02", "rh_Palm_03"]
# 촉각 18 개 = 실기 압력 채널 순서 (2026-11-24 사용자: 손가락마다 센서 3 개 - P1 손끝, P2·P3 마디, P3 이 가장 안쪽. 손바닥은 P1 이 손가락 쪽, P3 이 손목 쪽).
# 손 모델에서 손끝 패드 = Link05, 마디 패드 = S 짝수 (바깥 마디) · S 홀수 (안쪽 마디). 손바닥 01 -> 03 은 손가락 쪽 -> 손목 쪽 (palm 좌표 z 74, 53, 22 mm)
TACTILE18 = [n for f in range(1, 6) for n in ("rh_Finger%02d_Link05" % f, "rh_Finger%02d_S%02d" % (f, 2 * f), "rh_Finger%02d_S%02d" % (f, 2 * f - 1))] + PALM_SENSORS
# 피펫 접촉을 따로 재는 손 body: 손가락 link 1–5 + 센서 2 개씩, 손바닥 + 센서 3 개
PIP_CONTACT_BODIES = ([f"rh_Finger0{f}_Link0{k}" for f in range(1, 6) for k in range(1, 6)] + FINGER_SENSORS
                      + ["rh_Palm"] + PALM_SENSORS)
# 피펫 강체 3 개 (본체, 트리거 버튼, 이젝터). 필터 식 하나가 env 당 정확히 하나를 가리켜야 한다
PIP_FILTER = ["{ENV_REGEX_NS}/Pipette/Geometry/base_link", "{ENV_REGEX_NS}/Pipette/Geometry/base_link/button_link",
              "{ENV_REGEX_NS}/Pipette/Geometry/base_link/ejector_link"]


@configclass
class PipetSensorSceneCfg(PipetSceneCfg):
    """장면 + 손 접촉 센서 (손가락 link 전체 + 손바닥, net = 모든 상대와의 접촉 합). 경로 끝 이름만 정규식.

    피펫만 골라 보는 필터 (filter_prim_paths_expr) 는 쓰지 않는다: Lab 은 env 당 센서 body 가 하나일 때만 필터를 지원해
    (1 env 에서는 돌지만 여러 env 에서 실패, 2026-11-17 확인) link 39 개면 센서 39 개가 필요하다.
    (2026-11-17 판단은 '자기 충돌이 꺼져 있어 net = 피펫·거치대 접촉' 이었다. 2026-11-18 자기 충돌을 켜서 아래 pc_* 추가)
    """

    hand_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/rh_(Finger0[1-5]_.*|Palm.*)")

    # 손 <-> 피펫 접촉만 (2026-11-18): 자기 충돌을 켜면 net 힘에 손가락끼리 닿는 힘이 섞인다 (엄지-검지 9–20 N).
    # 필터는 센서 body 가 env 당 하나일 때만 되므로 손 link 마다 센서 하나 (pc_<link>). 상대 = 피펫 강체 3 개.
    locals().update({"pc_" + b: ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/" + b, filter_prim_paths_expr=PIP_FILTER)
                     for b in (PIP_CONTACT_BODIES if LAB.get("pip_contact", True) else [])})
