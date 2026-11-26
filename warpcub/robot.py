from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch

MODELS = Path(__file__).resolve().parent.parent / "models" / "iCub"
REFERENCE_POSE = "reference_pose"  # the reference pose's name in the XML
ROOT_LINK = "root_link"
POSTURE_LINK = "chest"  # height, uprightness, lean and falls are judged on this body
HEAD_LINK = "head"  # the upper-body offset penalty measures this body against the posture link
FOOT_LINKS = ["l_foot_front", "l_foot_rear", "r_foot_front", "r_foot_rear"]
HIP_LINKS = {"l": "l_hip_3", "r": "r_hip_3"}
# Each leg's joints from the pelvis down; resets set the last two (ankle pitch, roll) to put the sole flat
LEG_JOINTS = [
    ["l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_pitch", "l_ankle_roll"],
    ["r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee", "r_ankle_pitch", "r_ankle_roll"],
]
FORCE_TORQUE_SENSORS = [
    "l_leg_ft_sensor",
    "l_foot_front_ft_sensor",
    "l_foot_rear_ft_sensor",
    "r_leg_ft_sensor",
    "r_foot_front_ft_sensor",
    "r_foot_rear_ft_sensor",
]
TORQUE_GROUPS = {
    "l_hip_pitch": "hip", "r_hip_pitch": "hip", "l_hip_roll": "hip", "r_hip_roll": "hip",
    "l_hip_yaw": "hip_yaw", "r_hip_yaw": "hip_yaw",
    "l_knee": "knee_ankle", "r_knee": "knee_ankle", "l_ankle_pitch": "knee_ankle",
    "r_ankle_pitch": "knee_ankle", "l_ankle_roll": "knee_ankle", "r_ankle_roll": "knee_ankle",
    "torso_yaw": "torso", "torso_pitch": "torso", "torso_roll": "torso",
    "l_shoulder_pitch": "shoulder", "r_shoulder_pitch": "shoulder", "l_shoulder_roll": "shoulder",
    "r_shoulder_roll": "shoulder", "l_shoulder_yaw": "shoulder", "r_shoulder_yaw": "shoulder",
    "l_elbow": "elbow", "r_elbow": "elbow",
    "l_wrist_prosup": "wrist", "r_wrist_prosup": "wrist", "l_wrist_pitch": "wrist",
    "r_wrist_pitch": "wrist", "l_wrist_yaw": "wrist", "r_wrist_yaw": "wrist",
    "neck_pitch": "neck", "neck_roll": "neck", "neck_yaw": "neck",
}
ARM_GROUPS = {"shoulder", "elbow", "wrist"}


def compute_forward_kinematics(model, data, qpos):
    """Compute forward kinematics for a given pose."""
    data.qpos[:] = qpos
    # Set the root link upright and at the origin
    data.qpos[0:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(model, data)
    return data


def load_sensor_direction_from_xml(model, sensor_name):
    """Direction a force-torque sensor measures (parent_to_child or child_to_parent)."""
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, f"ft_{sensor_name}")
    start = model.text_adr[index]
    text = bytes(model.text_data[start:start + model.text_size[index]]).rstrip(b"\0").decode()
    return dict(item.split("=", 1) for item in text.split(";"))["direction"]


def get_robot_joint_names(model):
    return [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


@dataclass
class Robot:
    model: mujoco.MjModel
    joint_names: list
    # Where each joint's angle sits in qpos and its speed in qvel
    q_indices: torch.Tensor
    q_dot_indices: torch.Tensor
    joint_torque_limits: torch.Tensor
    joint_ranges: torch.Tensor
    joint_speed_limits: torch.Tensor
    is_arm_joint: torch.Tensor
    reference_positions: torch.Tensor
    reference_pose_root_height: float
    gravity: float
    body_weight: float
    foot_pad_half_length: float
    hip_to_foot_pad_distance: float
    # MuJoCo's id
    root_body_id: int
    posture_body_id: int
    head_body_id: int
    foot_pad_body_ids: torch.Tensor
    foot_pad_names: list
    # Where each force-torque sensor's 3 force numbers and 3 torque numbers sit in MuJoCo's sensordata array
    force_sensor_indices: torch.Tensor
    torque_sensor_indices: torch.Tensor
    force_torque_sensor_signs: torch.Tensor
    leg_joint_chains: list
    mirror_symmetry: dict = field(default_factory=dict)


def get_joint_inertias(model, data, joint_ids):
    mujoco.mj_forward(model, data)
    mass_matrix = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass_matrix)
    dofs = model.jnt_dofadr[joint_ids]
    return mass_matrix.diagonal()[dofs] - model.dof_armature[dofs]


def calculate_symmetrical_data(model, data, joint_names, sensors):
    def partner(name):
        swapped = {"l_": "r_", "r_": "l_"}.get(name[:2])
        return swapped + name[2:] if swapped else name

    partners, signs = [], []
    for name in joint_names:
        x, y, z = data.xaxis[model.joint(name).id]
        alignment = np.array([-x, y, -z]) @ data.xaxis[model.joint(partner(name)).id]
        partners.append(joint_names.index(partner(name)))
        signs.append(float(np.sign(alignment)))
    reflect = np.diag([1.0, -1.0, 1.0])
    matrices = {}
    for name in sensors:
        here = data.site_xmat[model.site(name).id].reshape(3, 3)
        there = data.site_xmat[model.site(partner(name)).id].reshape(3, 3)
        matrices[name] = here.T @ reflect @ there
    return {"partners": partners, "signs": signs, "force_matrices": matrices}


def initialize(config):
    model = mujoco.MjModel.from_xml_path(str(MODELS / "icub_training.xml"))
    model.opt.timestep = float(config.physics_timestep)
    names = get_robot_joint_names(model)
    joint_ids = [model.joint(n).id for n in names]
    feet = [model.body(n).id for n in FOOT_LINKS]
    torque_limits = np.array([getattr(config, f"torque_limit_{TORQUE_GROUPS[n]}") for n in names])
    lower, upper = model.jnt_range[joint_ids].T
    joint_ranges = upper - lower
    reference_pose = model.key(REFERENCE_POSE).qpos
    data = mujoco.MjData(model)
    compute_forward_kinematics(model, data, reference_pose)
    reference_pose_root_height = float(-data.xpos[feet, 2].min())
    compute_forward_kinematics(model, data, model.qpos0)
    estimated_speed_limits = np.sqrt(torque_limits / get_joint_inertias(model, data, joint_ids) * joint_ranges)
    pads = np.isin(model.geom_bodyid, feet) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (model.geom_contype > 0)
    foot_pad_half_length = float(model.geom_size[pads, :2].max())
    hips = [model.body(HIP_LINKS[name[0]]).id for name in FOOT_LINKS]
    hip_to_foot_pad_distance = float(np.linalg.norm(data.xpos[feet] - data.xpos[hips], axis=1).max())
    leg_joint_chains = []  # per leg: (name, rotation axis at the zero pose, lower limit, upper limit) for each joint
    for leg in LEG_JOINTS:
        joints = []
        for name in leg:
            j = model.joint(name).id
            joint_lower, joint_upper = model.jnt_range[j]
            joints.append((name, data.xaxis[j].copy(), float(joint_lower), float(joint_upper)))
        leg_joint_chains.append(joints)
    force_sensor_adr = model.sensor_adr[[model.sensor(f"{name}_force").id for name in FORCE_TORQUE_SENSORS]]
    torque_sensor_adr = model.sensor_adr[[model.sensor(f"{name}_torque").id for name in FORCE_TORQUE_SENSORS]]
    # Sensors that measure the child-to-parent force; their readings are sign-flipped
    force_torque_sensor_signs = [
        -1.0 if load_sensor_direction_from_xml(model, name) == "child_to_parent" else 1.0 for name in FORCE_TORQUE_SENSORS]
    gravity = float(np.linalg.norm(model.opt.gravity))
    device = config.device
    f32 = dict(device=device, dtype=torch.float32)
    index = dict(device=device, dtype=torch.long)
    robot = Robot(
        model=model, joint_names=names,
        q_indices=torch.tensor(model.jnt_qposadr[joint_ids], **index),
        q_dot_indices=torch.tensor(model.jnt_dofadr[joint_ids], **index),
        joint_torque_limits=torch.tensor(torque_limits, **f32),
        joint_ranges=torch.tensor(joint_ranges, **f32),
        joint_speed_limits=torch.tensor(estimated_speed_limits, **f32),
        is_arm_joint=torch.tensor([TORQUE_GROUPS[n] in ARM_GROUPS for n in names], device=device),
        reference_positions=torch.tensor(reference_pose[model.jnt_qposadr[joint_ids]], **f32),
        reference_pose_root_height=reference_pose_root_height,
        gravity=gravity, body_weight=mujoco.mj_getTotalmass(model) * gravity,
        foot_pad_half_length=foot_pad_half_length, hip_to_foot_pad_distance=hip_to_foot_pad_distance,
        root_body_id=model.body(ROOT_LINK).id,
        posture_body_id=model.body(POSTURE_LINK).id,
        head_body_id=model.body(HEAD_LINK).id,
        foot_pad_body_ids=torch.tensor(feet, **index),
        foot_pad_names=FOOT_LINKS,
        force_sensor_indices=torch.tensor(force_sensor_adr[:, None] + np.arange(3), **index),
        torque_sensor_indices=torch.tensor(torque_sensor_adr[:, None] + np.arange(3), **index),
        force_torque_sensor_signs=torch.tensor(force_torque_sensor_signs, **f32),
        leg_joint_chains=leg_joint_chains)
    if config.mirror_symmetry:
        robot.mirror_symmetry = calculate_symmetrical_data(model, data, names, FORCE_TORQUE_SENSORS)
    return robot
