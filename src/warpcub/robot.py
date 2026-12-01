"""The iCub model and the constants training needs from it.

Loads the MJCF model, adds MuJoCo velocity sensors, and collects joint, body and sensor indices, limits and the
reference pose into a Robot.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt
import torch

from warpcub.config import Config

MODELS = Path(__file__).resolve().parent / "models" / "iCub"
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


def compute_forward_kinematics(model: mujoco.MjModel, data: mujoco.MjData, qpos: npt.ArrayLike) -> mujoco.MjData:
    """Compute forward kinematics for a given pose.

    Args:
        model: The MuJoCo model.
        data: MuJoCo data to write the pose into; afterwards it holds body positions (xpos), joint axes (xaxis), etc.
        qpos: The pose in MuJoCo's qpos layout; its root pose is replaced by the upright pose at the origin.

    Returns:
        The same data.
    """
    data.qpos[:] = qpos
    # Set the root link upright and at the origin
    data.qpos[0:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(model, data)
    return data


def load_sensor_direction_from_xml(model: mujoco.MjModel, sensor_name: str) -> str:
    """Direction a force-torque sensor measures (parent_to_child or child_to_parent).

    Read from the custom text ft_<sensor_name> that the converter writes into the XML.

    Args:
        model: The MuJoCo model.
        sensor_name: The sensor's site name, e.g. "l_leg_ft_sensor".

    Returns:
        "parent_to_child" or "child_to_parent".
    """
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, f"ft_{sensor_name}")
    start = model.text_adr[index]
    text = bytes(model.text_data[start:start + model.text_size[index]]).rstrip(b"\0").decode()
    return dict(item.split("=", 1) for item in text.split(";"))["direction"]


def add_velocity_sensors(spec: mujoco.MjSpec) -> None:
    """Add the velocity sensors whose readings training uses; the XML file is not changed.

    Linear velocity for the root, posture and foot pad bodies, angular velocity for the root and posture bodies, and
    the centre-of-mass velocity of the whole robot.

    Args:
        spec: The model specification, before it is compiled.
    """
    for body in (ROOT_LINK, POSTURE_LINK, *FOOT_LINKS):
        spec.add_sensor(name=f"{body}_linear_velocity", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
                        objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=body)
    for body in (ROOT_LINK, POSTURE_LINK):
        spec.add_sensor(name=f"{body}_angular_velocity", type=mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
                        objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=body)
    spec.add_sensor(name="com_velocity", type=mujoco.mjtSensor.mjSENS_SUBTREELINVEL,
                    objtype=mujoco.mjtObj.mjOBJ_BODY, objname=ROOT_LINK)


def get_sensor_indices(model: mujoco.MjModel, sensor_name: str) -> npt.NDArray[np.int64]:
    """Positions of a sensor's readings in MuJoCo's sensordata array.

    Args:
        model: The compiled MuJoCo model.
        sensor_name: The sensor's name.

    Returns:
        One position per number the sensor outputs.
    """
    sensor = model.sensor(sensor_name)
    return np.asarray(model.sensor_adr[sensor.id] + np.arange(model.sensor_dim[sensor.id]))


def get_robot_joint_names(model: mujoco.MjModel) -> list[str]:
    """Names of the robot's joints: every hinge joint, i.e. all but the root's free joint.

    Args:
        model: The MuJoCo model.

    Returns:
        The joint names in model order.
    """
    return [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


@dataclass
class LegJoint:
    """One joint of a leg chain, used to flatten the feet at reset.

    Attributes:
        name: The joint's name.
        axis: Its rotation axis in world coordinates at the zero pose (unit length).
        lower: Its lower limit (rad).
        upper: Its upper limit (rad).
    """
    name: str
    axis: npt.NDArray[np.float64]
    lower: float
    upper: float


@dataclass
class MirrorSymmetry:
    """How joints and force-torque sensors map onto the robot's left-right mirror image.

    Attributes:
        partners: For each joint, the index of its mirror partner (itself for joints on the middle line).
        signs: For each joint, +1 if its partner turns the same way in the mirror image, -1 if the opposite way.
        force_matrices: For each force-torque sensor, the 3x3 matrix that turns its partner's reading, mirrored, into
            its own frame.
    """
    partners: list[int]
    signs: list[float]
    force_matrices: dict[str, npt.NDArray[np.float64]]


@dataclass
class Robot:
    """The iCub model and the constants training needs from it; the arrays are torch tensors on the device.

    Attributes:
        model: The compiled MuJoCo model, with the added velocity sensors.
        joint_names: The joints, in model order.
        q_indices: Position of each joint's angle in qpos.
        q_dot_indices: Position of each joint's speed in qvel.
        joint_torque_limits: Largest torque per joint (Nm), from the config's torque groups.
        joint_ranges: Upper minus lower limit per joint (rad).
        joint_speed_limits: Estimated top speed per joint (rad/s), from its torque limit, range and zero-pose inertia;
            scales the observed joint speeds.
        reference_positions: Joint angles of the reference pose (rad).
        reference_pose_root_height: Root height at which the soles touch the floor in the reference pose (m).
        gravity: Size of gravity (m/s^2).
        body_weight: The robot's weight (N).
        foot_pad_half_length: Half the longer side of a foot pad (m); scales the foot sensors' torque range.
        hip_to_foot_pad_distance: Largest hip-to-foot-pad distance at the zero pose (m); scales the leg sensors'
            torque range.
        root_body_id: MuJoCo id of the root link.
        posture_body_id: MuJoCo id of the posture body, the chest.
        head_body_id: MuJoCo id of the head.
        foot_pad_body_ids: MuJoCo ids of the four foot pads.
        foot_pad_names: Names of the four foot pads, in FOOT_LINKS order.
        foot_pad_sensor_site_ids: MuJoCo site ids of the foot pads' force-torque sensors.
        force_sensor_indices: Positions of each force-torque sensor's force in sensordata, [sensors, 3].
        torque_sensor_indices: Positions of each force-torque sensor's torque in sensordata, [sensors, 3].
        force_torque_sensor_signs: +1 or -1 per force-torque sensor; -1 flips those that measure child-to-parent.
        root_linear_velocity_indices: Positions of the root's linear velocity in sensordata.
        root_angular_velocity_indices: Positions of the root's angular velocity in sensordata.
        posture_linear_velocity_indices: Positions of the posture body's linear velocity in sensordata.
        posture_angular_velocity_indices: Positions of the posture body's angular velocity in sensordata.
        foot_pad_linear_velocity_indices: Positions of each foot pad's linear velocity in sensordata, [foot pads, 3].
        com_velocity_indices: Positions of the centre-of-mass velocity in sensordata.
        leg_joint_chains: Each leg's joints from the pelvis down.
        mirror_symmetry: The left-right mirror maps, or None when config.mirror_symmetry is off.
    """
    model: mujoco.MjModel
    joint_names: list[str]
    # Where each joint's angle sits in qpos and its speed in qvel
    q_indices: torch.Tensor
    q_dot_indices: torch.Tensor
    joint_torque_limits: torch.Tensor
    joint_ranges: torch.Tensor
    joint_speed_limits: torch.Tensor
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
    foot_pad_names: list[str]
    foot_pad_sensor_site_ids: torch.Tensor
    # Where each force-torque sensor's 3 force numbers and 3 torque numbers sit in MuJoCo's sensordata array
    force_sensor_indices: torch.Tensor
    torque_sensor_indices: torch.Tensor
    force_torque_sensor_signs: torch.Tensor
    root_linear_velocity_indices: torch.Tensor
    root_angular_velocity_indices: torch.Tensor
    posture_linear_velocity_indices: torch.Tensor
    posture_angular_velocity_indices: torch.Tensor
    foot_pad_linear_velocity_indices: torch.Tensor
    com_velocity_indices: torch.Tensor
    leg_joint_chains: list[list[LegJoint]]
    mirror_symmetry: MirrorSymmetry | None = None


def get_joint_inertias(model: mujoco.MjModel, data: mujoco.MjData, joint_ids: list[int]) -> npt.NDArray[np.float64]:
    """Inertia each joint moves: the diagonal of MuJoCo's mass matrix, without the armature.

    Args:
        model: The MuJoCo model.
        data: MuJoCo data holding the pose to evaluate.
        joint_ids: MuJoCo ids of the joints.

    Returns:
        One inertia per joint (kg m^2).
    """
    mujoco.mj_forward(model, data)
    mass_matrix = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass_matrix)
    dofs = model.jnt_dofadr[joint_ids]
    inertias: npt.NDArray[np.float64] = mass_matrix.diagonal()[dofs] - model.dof_armature[dofs]
    return inertias


def calculate_symmetrical_data(model: mujoco.MjModel, data: mujoco.MjData, joint_names: list[str],
                               sensors: list[str]) -> MirrorSymmetry:
    """Work out how joints and force-torque sensors map onto the left-right mirror image.

    Partners are found by swapping the "l_"/"r_" prefix; each sign compares a joint's mirrored axis with its partner's
    axis at the pose held in data.

    Args:
        model: The MuJoCo model.
        data: MuJoCo data holding the zero pose.
        joint_names: The robot's joint names.
        sensors: The force-torque sensors' site names.

    Returns:
        The mirror maps.
    """
    def partner(name: str) -> str:
        swapped = {"l_": "r_", "r_": "l_"}.get(name[:2])
        return swapped + name[2:] if swapped else name

    def joint_axis(name: str) -> npt.NDArray[np.float64]:
        return np.asarray(data.xaxis[model.joint(name).id], dtype=np.float64)

    def site_rotation(name: str) -> npt.NDArray[np.float64]:
        return np.asarray(data.site_xmat[model.site(name).id].reshape(3, 3), dtype=np.float64)

    mirror_axis_signs = np.array([-1.0, 1.0, -1.0])
    partners = [joint_names.index(partner(name)) for name in joint_names]
    signs = [float(np.sign(mirror_axis_signs * joint_axis(name) @ joint_axis(partner(name)))) for name in joint_names]
    reflect = np.diag([1.0, -1.0, 1.0])
    matrices = {name: site_rotation(name).T @ reflect @ site_rotation(partner(name)) for name in sensors}
    return MirrorSymmetry(partners, signs, matrices)


def initialize(config: Config) -> Robot:
    """Load the iCub model and collect everything training needs from it.

    Args:
        config: The settings; uses physics_timestep, the torque limits, device and mirror_symmetry.

    Returns:
        The robot, with its arrays on config.device.
    """
    spec = mujoco.MjSpec.from_file(str(MODELS / "icub_training.xml"))
    add_velocity_sensors(spec)
    model = spec.compile()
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
    # Top speed of each joint: the speed its torque limit reaches when it accelerates the joint's zero-pose inertia
    # through half the joint's range, sqrt(torque * range / inertia).
    estimated_speed_limits = np.sqrt(torque_limits / get_joint_inertias(model, data, joint_ids) * joint_ranges)
    pads = np.isin(model.geom_bodyid, feet) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (model.geom_contype > 0)
    foot_pad_half_length = float(model.geom_size[pads, :2].max())
    hips = [model.body(HIP_LINKS[name[0]]).id for name in FOOT_LINKS]
    hip_to_foot_pad_distance = float(np.linalg.norm(data.xpos[feet] - data.xpos[hips], axis=1).max())

    def leg_joint(name: str) -> LegJoint:
        j = model.joint(name).id
        joint_lower, joint_upper = model.jnt_range[j]
        return LegJoint(name, data.xaxis[j].copy(), float(joint_lower), float(joint_upper))

    # per leg: (name, rotation axis at the zero pose, lower limit, upper limit) for each joint
    leg_joint_chains = [[leg_joint(name) for name in leg] for leg in LEG_JOINTS]
    # Sensors that measure the child-to-parent force; their readings are sign-flipped
    force_torque_sensor_signs = [-1.0 if load_sensor_direction_from_xml(model, name) == "child_to_parent" else 1.0
                                 for name in FORCE_TORQUE_SENSORS]
    gravity = float(np.linalg.norm(model.opt.gravity))

    def as_float32(values: Any) -> torch.Tensor:
        return torch.tensor(values, device=config.device, dtype=torch.float32)

    def as_index(values: Any) -> torch.Tensor:
        return torch.tensor(values, device=config.device, dtype=torch.long)

    robot = Robot(
        model=model, joint_names=names,
        q_indices=as_index(model.jnt_qposadr[joint_ids]),
        q_dot_indices=as_index(model.jnt_dofadr[joint_ids]),
        joint_torque_limits=as_float32(torque_limits),
        joint_ranges=as_float32(joint_ranges),
        joint_speed_limits=as_float32(estimated_speed_limits),
        reference_positions=as_float32(reference_pose[model.jnt_qposadr[joint_ids]]),
        reference_pose_root_height=reference_pose_root_height,
        gravity=gravity, body_weight=mujoco.mj_getTotalmass(model) * gravity,
        foot_pad_half_length=foot_pad_half_length, hip_to_foot_pad_distance=hip_to_foot_pad_distance,
        root_body_id=model.body(ROOT_LINK).id,
        posture_body_id=model.body(POSTURE_LINK).id,
        head_body_id=model.body(HEAD_LINK).id,
        foot_pad_body_ids=as_index(feet),
        foot_pad_names=FOOT_LINKS,
        foot_pad_sensor_site_ids=as_index([model.site(f"{name}_ft_sensor").id for name in FOOT_LINKS]),
        force_sensor_indices=as_index(
            np.array([get_sensor_indices(model, f"{name}_force") for name in FORCE_TORQUE_SENSORS])),
        torque_sensor_indices=as_index(
            np.array([get_sensor_indices(model, f"{name}_torque") for name in FORCE_TORQUE_SENSORS])),
        force_torque_sensor_signs=as_float32(force_torque_sensor_signs),
        root_linear_velocity_indices=as_index(get_sensor_indices(model, f"{ROOT_LINK}_linear_velocity")),
        root_angular_velocity_indices=as_index(get_sensor_indices(model, f"{ROOT_LINK}_angular_velocity")),
        posture_linear_velocity_indices=as_index(get_sensor_indices(model, f"{POSTURE_LINK}_linear_velocity")),
        posture_angular_velocity_indices=as_index(get_sensor_indices(model, f"{POSTURE_LINK}_angular_velocity")),
        foot_pad_linear_velocity_indices=as_index(
            np.array([get_sensor_indices(model, f"{name}_linear_velocity") for name in FOOT_LINKS])),
        com_velocity_indices=as_index(get_sensor_indices(model, "com_velocity")),
        leg_joint_chains=leg_joint_chains)
    if config.mirror_symmetry:
        robot.mirror_symmetry = calculate_symmetrical_data(model, data, names, FORCE_TORQUE_SENSORS)
    return robot
