"""Config files for Robot and Training/Testing."""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    """Every setting of a run, with its default.

    The defaults are the settings of the overnight run in the report. A settings file (JSON) only needs the settings
    that differ; load_config fills in the rest.
    """
    num_envs: int = 4096
    seed: int = 1
    device: str = "cuda"
    physics_timestep: float = 0.005
    max_episode_seconds: float = 10.0
    torque_limit_knee_ankle: float = 100.0
    torque_limit_hip: float = 70.0
    torque_limit_hip_yaw: float = 40.0
    torque_limit_torso: float = 70.0
    torque_limit_shoulder: float = 20.0
    torque_limit_elbow: float = 8.0
    torque_limit_wrist: float = 1.745
    torque_limit_neck: float = 1.745
    playback_real_time_factor: float = 1.0
    activation: str = "silu"
    gamma: float = 0.9975
    rollout_steps: int = 65536
    max_updates: int = 0
    max_training_minutes: float = 600.0
    noise_color: float = 1.0
    noise_sequence_length: int = 1024
    sac_gradient_steps: int = 128
    sac_batch_size: int = 8192
    sac_buffer_size: int = 2000000
    sac_learning_rate: float = 0.0003
    sac_weight_decay: float = 0.001
    sac_tau: float = 0.1
    sac_target_entropy: float = 0.0
    sac_initial_temperature: float = 0.001
    sac_max_std: float = 1.0
    sac_atoms: int = 101
    sac_value_min: float = -100.0
    sac_value_max: float = 800.0
    sac_actor_hidden: str = "512,256,128"
    sac_critic_hidden: str = "1024,512,256"
    sac_compile: bool = True
    sac_amp: bool = True
    sac_policy_frequency: int = 4
    mirror_symmetry: bool = True
    checkpoint_snapshot_interval: int = 300
    checkpoint_save_seconds: float = 60.0
    evaluation_robots: int = 32
    target_height: float = 0.817461
    fall_height_threshold: float = 0.6
    fall_tilt_threshold_rad: float = 0.6
    reset_joint_position_noise: float = 0.05
    reset_joint_velocity_noise: float = 0.1
    reset_base_rotation_noise: float = 0.03
    push_interval_seconds: float = 1.0
    push_velocity: float = 0.3
    push_curriculum_start_survival: float = 0.1
    push_curriculum_full_survival: float = 0.5
    push_curriculum_window: int = 200
    height_weight: float = 200.0
    upright_weight: float = 50.0
    chest_lean_target: float = 0.14
    hip_yaw_weight: float = 100.0
    waist_deviation_weight: float = 100.0
    torque_weight: float = 2e-05
    stand_still_weight: float = 22.0
    arm_stand_still_weight: float = 0.2
    velocity_rate_weight: float = 0.0
    joint_velocity_weight: float = 0.0001
    joint_acceleration_weight: float = 5e-06
    joint_jerk_weight: float = 9e-11
    feet_air_time_weight: float = 6000.0
    feet_air_time_threshold: float = 0.3
    swing_height_weight: float = 30.0
    swing_height_target: float = 0.06
    swing_height_max_tilt: float = 0.17
    swing_height_penalty_weight: float = 2000.0
    feet_contact_number_weight: float = 60.0
    feet_contact_number_mismatch: float = -3.0
    capture_point_weight: float = 1.0
    capture_point_sigma: float = 0.6
    reward_scale_by_timestep: bool = True
    physics_contact_threshold: float = 1.0
    swing_min_air_time: float = 0.05
    height_observation_span: float = 0.3
    base_linear_velocity_scale: float = 2.0
    base_angular_velocity_scale: float = 4.0
    force_sensor_range_weights: float = 4.9
    contact_force_threshold: float = 5.0
    pose_weight: float = 15.0
    arm_pose_weight: float = 2.5
    vertical_velocity_weight: float = 2.0
    tilt_rate_weight: float = 10.0
    action_rate_weight: float = 0.0
    upper_body_offset_weight: float = 2000.0
    contact_force_weight: float = 0.0
    contact_force_limit: float = 1500.0
    command_forward_range: float = 0.3
    command_yaw_range: float = 0.3
    heading_command: bool = True
    heading_command_gain: float = 0.5
    heading_command_range: float = 1.0
    standing_forward_threshold: float = 0.05
    standing_yaw_threshold: float = 0.05
    standing_fraction: float = 0.2
    gait_cycle_seconds: float = 1.8
    gait_random_phase: bool = True
    gait_double_support_fraction: float = 0.32
    linear_velocity_weight: float = 200.0
    angular_velocity_weight: float = 60.0
    tracking_sigma: float = 0.05
    angular_tracking_sigma: float = 0.25
    stance_weight: float = 0.05
    flight_weight: float = 5.0
    phase_change_weight: float = 15.0
    alive_bonus: float = 0.0
    fall_penalty: float = 1.0
    force_torque_update_rate: float = 100.0
    nconmax_per_env: int = 48
    njmax_per_env: int = 256

    def __post_init__(self) -> None:
        """Check that values have the correct type.

        Integers given for float settings are converted to float.

        Raises:
            TypeError: If a setting has another type than its declaration.
        """
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is float and type(value) is int:
                setattr(self, field.name, float(value))
            elif type(value) is not field.type:
                expected = field.type.__name__ if isinstance(field.type, type) else field.type
                raise TypeError(f"{field.name} must be {expected}, not {value!r}")


def load_config(path: str | Path | None = None) -> Config:
    """Load config from file.

    Args:
        path: A JSON settings file, or None for the defaults. Settings it leaves out keep their default; the retired
            spawn_height of older files is ignored.

    Returns:
        The settings.
    """
    if path is None:
        return Config()
    stored = json.loads(Path(path).read_text())
    stored.pop("spawn_height", None)
    return Config(**stored)


def save_config(config: Config, path: str | Path) -> None:
    """Save the config to json file.

    Args:
        config: The settings to save.
        path: Where to write them.
    """
    Path(path).write_text(json.dumps(asdict(config), indent=2) + "\n")
