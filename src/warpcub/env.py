"""The batched walking task: commands, observations, rewards, resets, pushes and training metrics for many iCubs."""
import math
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Any, cast

import torch

from warpcub import physics as ph
from warpcub import robot as robot_module
from warpcub import rotations as rot
from warpcub.config import Config

LEFT, RIGHT = 1, 2
TERMS = [
    "alive", "linear_velocity", "angular_velocity", "stance", "flight", "phase_change",
    "vertical_velocity", "tilt_rate", "upright", "torque", "action_rate", "stand_still", "contact",
    "velocity_rate", "joint_velocity", "joint_acceleration", "pose", "upper_body_offset", "height",
    "arm_pose", "arm_stand_still", "joint_jerk", "feet_air_time", "swing_height", "feet_contact_number",
    "capture_point", "hip_yaw", "waist", "swing_height_penalty",
]
POSITIVE_TERMS = {
    "alive", "linear_velocity", "angular_velocity", "stance", "flight", "phase_change", "feet_air_time",
    "swing_height", "feet_contact_number", "capture_point",
}
GAIT_FIELDS = [
    "walking_steps", "single_support_steps", "swing_clearance", "touchdowns", "touchdown_air_time",
    "forward_speed", "forward_command", "linear_error", "yaw_error", "linear_score", "turn_command",
    "turn_response", "expected_turn_squares", "heading_steps", "heading_error", "standing_steps",
    "standing_double_support_steps", "standing_touchdowns", "standing_leg_joint_speed",
]


@dataclass
class RobotState:
    """The state of every robot after a physics step, as training reads it.

    Velocities are in world coordinates; shapes start with the number of robots.

    Attributes:
        posture_pos: Position of the posture body (the chest), [robots, 3].
        posture_quat: Its orientation (w, x, y, z), [robots, 4].
        posture_lin: Its linear velocity, [robots, 3].
        posture_ang: Its angular velocity, [robots, 3].
        root_pos: Position of the root link (the pelvis), [robots, 3].
        root_quat: Its orientation (w, x, y, z), [robots, 4].
        root_lin: Its linear velocity, [robots, 3].
        root_ang: Its angular velocity, [robots, 3].
        head: Position of the head, [robots, 3].
        com: Centre of mass, [robots, 3].
        com_vel: Centre-of-mass velocity, [robots, 3].
        foot_pos: Foot pad positions (their soles), [robots, 4, 3].
        foot_vel: Foot pad linear velocities, [robots, 4, 3].
        foot_sensor_pos: Positions of the foot pads' force-torque sensors, [robots, 4, 3].
        foot_sensor_rot: Their orientations as rotation matrices, [robots, 4, 3, 3].
        q: Joint angles, [robots, joints].
        qd: Joint speeds, [robots, joints].
        wrench: Latched force-torque readings, [robots, sensors, 6].
        contact_force: Latched vertical contact force per foot pad, [robots, 4].
        has_support: Whether any foot pad is loaded, [robots].
        support_centroid: Load-weighted centre of the loaded foot pads, [robots, 3].
        support_extent: Horizontal distance from that centre to the farthest loaded pad, [robots].
    """
    posture_pos: torch.Tensor
    posture_quat: torch.Tensor
    posture_lin: torch.Tensor
    posture_ang: torch.Tensor
    root_pos: torch.Tensor
    root_quat: torch.Tensor
    root_lin: torch.Tensor
    root_ang: torch.Tensor
    head: torch.Tensor
    com: torch.Tensor
    com_vel: torch.Tensor
    foot_pos: torch.Tensor
    foot_vel: torch.Tensor
    foot_sensor_pos: torch.Tensor
    foot_sensor_rot: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    wrench: torch.Tensor
    contact_force: torch.Tensor
    has_support: torch.Tensor
    support_centroid: torch.Tensor
    support_extent: torch.Tensor

    def clone(self) -> "RobotState":
        """A copy that shares no memory with the simulation or the latched sensors.

        Returns:
            The copy.
        """
        return RobotState(**{f.name: getattr(self, f.name).clone() for f in fields(self)})


@dataclass
class StepResult:
    """What Env.step returns.

    Attributes:
        obs: Observations to act on next, after any resets, [robots, obs_size].
        next_obs: Observations of the state this step reached, before resets (for learning), [robots, obs_size].
        stepped: The state this step reached, before resets.
        reward: This step's rewards, fall penalty included, [robots].
        fallen: Robots that fell this step, [robots].
        done: Robots whose episode ended (fell or ran out of time), [robots].
    """
    obs: torch.Tensor
    next_obs: torch.Tensor
    stepped: RobotState
    reward: torch.Tensor
    fallen: torch.Tensor
    done: torch.Tensor


@dataclass
class GaitContacts:
    """Planned and actual foot contacts of one step, shared by the gait and swing reward terms.

    Attributes:
        desired: Feet the gait timetable wants on the ground (LEFT, RIGHT or both), [robots].
        segment: Running number of the current timetable phase, -1 while standing, [robots].
        walking: Robots walking with a running gait clock, [robots].
        left_contact: Whether the left foot touches the ground, [robots].
        right_contact: Whether the right foot touches the ground, [robots].
        actual: Feet actually on the ground (LEFT, RIGHT, both or 0), [robots].
    """
    desired: torch.Tensor
    segment: torch.Tensor
    walking: torch.Tensor
    left_contact: torch.Tensor
    right_contact: torch.Tensor
    actual: torch.Tensor


@dataclass
class RewardDiagnostics:
    """Per-robot quantities of one step that the metrics record besides the reward terms.

    Attributes:
        walking: Robots with a walking command.
        leg_joint_speed: Mean absolute leg joint speed (rad/s).
        forward_speed: Measured forward speed in the heading frame (m/s).
        forward_command: Commanded forward speed (m/s).
        linear_error: Size of the velocity tracking error (m/s).
        yaw_error: Absolute turn-rate error (rad/s).
        linear_score: Velocity tracking score, exp(-error^2 / tracking_sigma).
        yaw_rate: Measured turn rate (rad/s).
        yaw_command: Commanded turn rate (rad/s).
        touchdowns: Feet that landed this step.
        touchdown_air_time: Air time of the feet that landed (s).
        double_support: Both feet on the ground.
        single_support: Exactly one foot on the ground.
        swing_clearance: Height of the lifted foot above the standing foot in single support, else 0 (m).
    """
    walking: torch.Tensor
    leg_joint_speed: torch.Tensor
    forward_speed: torch.Tensor
    forward_command: torch.Tensor
    linear_error: torch.Tensor
    yaw_error: torch.Tensor
    linear_score: torch.Tensor
    yaw_rate: torch.Tensor
    yaw_command: torch.Tensor
    touchdowns: torch.Tensor
    touchdown_air_time: torch.Tensor
    double_support: torch.Tensor
    single_support: torch.Tensor
    swing_clearance: torch.Tensor


@dataclass
class GroupMetrics:
    """Metric sums since the last reset_metrics, for the training or the evaluation robots.

    Attributes:
        terms: Each reward term, summed over robot-steps.
        gait: The gait statistics of GAIT_FIELDS, summed over robot-steps.
        steps: Robot-steps counted.
        reward: Total reward, summed over robot-steps.
        finished_steps: Lengths of the episodes that ended, one tensor per step with endings.
        finished_returns: Their returns.
    """
    terms: dict[str, torch.Tensor]
    gait: dict[str, torch.Tensor]
    steps: torch.Tensor
    reward: torch.Tensor
    finished_steps: list[torch.Tensor] = field(default_factory=list)
    finished_returns: list[torch.Tensor] = field(default_factory=list)


MIRROR_SIGNS_BEFORE_SENSORS = {
    "height": [1.0],
    "gravity": [1.0, -1.0, 1.0],
    "linear_velocity": [1.0, -1.0, 1.0],
    "angular_velocity": [-1.0, 1.0, -1.0],
}
MIRROR_SIGNS_AFTER_SENSORS = {
    "support": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
    "commands": [1.0, -1.0],
    "gait_clock": [-1.0, -1.0],
    "state_phase": [1.0, 1.0],
    "zmp": [1.0, -1.0, 1.0],
}
RATE_MODE_MAX_LAG = math.radians(170)  # largest heading error allowed in play's turn-rate mode


def ideal_heading_change(error: torch.Tensor, gain: float, limit: torch.Tensor, duration: torch.Tensor) -> torch.Tensor:
    """How far an ideal robot would have turned after duration, following the heading controller.

    The controller turns at gain times the remaining error, capped at limit.

    Args:
        error: Heading change to make (rad).
        gain: Controller gain (1/s).
        limit: Largest turn rate (rad/s).
        duration: Time since the command started (s).

    Returns:
        The heading change made so far (rad), with the sign of error; 0 where gain, limit or duration is not positive.
    """
    size = error.abs()
    gain_t = torch.as_tensor(gain, device=error.device, dtype=error.dtype)
    safe_gain = torch.clamp(gain_t, min=1e-12)
    safe_limit = torch.clamp(limit, min=1e-12)
    saturated_above = safe_limit / safe_gain
    remaining = size * torch.exp(-gain_t * duration)
    saturated_time = (size - saturated_above) / safe_limit
    saturated_remaining = torch.where(
        duration <= saturated_time, size - safe_limit * duration,
        saturated_above * torch.exp(-gain_t * (duration - saturated_time)))
    remaining = torch.where(size > saturated_above, saturated_remaining, remaining)
    valid = (gain_t > 0) & (limit > 0) & (duration > 0)
    return torch.where(valid, torch.copysign(size - remaining, error), torch.zeros_like(error))


def rotate_to_heading(x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate horizontal vectors into the heading frame.

    Args:
        x: World x components.
        y: World y components.
        yaw: Headings (rad).

    Returns:
        The forward and the sideways (left) components.
    """
    c, s = torch.cos(yaw), torch.sin(yaw)
    return c * x + s * y, -s * x + c * y


def pendulum_time_constant(height: torch.Tensor, gravity: float) -> torch.Tensor:
    """Time constant sqrt(height / g) of an inverted pendulum, 0 for heights up to 1 mm.

    Args:
        height: Pendulum heights (m).
        gravity: Size of gravity (m/s^2).

    Returns:
        The time constants (s).
    """
    return torch.where(height > 1e-3, torch.sqrt(torch.clamp(height, min=1e-9) / gravity), torch.zeros_like(height))


class Env:
    """The walking task for many iCubs simulated in parallel on one GPU."""
    def __init__(self, config: Config, num_envs: int | None = None, training: bool = False) -> None:
        """Load the robot, start the simulation and allocate the per-robot state.

        Args:
            config: The settings.
            num_envs: Number of robots, or None for config.num_envs.
            training: Training mode: some robots become evaluators that act without exploration noise.
        """
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_envs = int(num_envs or config.num_envs)
        self.training = training
        self.robot = robot_module.initialize(config)
        self.physics = ph.Physics(self.robot, config, self.num_envs, self.device)
        self.dt = self.physics.dt
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(config.seed))
        self.setup_constants()
        self.setup_state()
        self.manual_command: tuple[float, float, bool] | None = None
        # play sets this: skip the reward and training statistics, which play never reads and which take most of a
        # single robot's step time (the observation does not depend on them).
        self.playback_only = False
        self.fixed: dict[str, torch.Tensor] | None = None
        self.push_scale = 0.0 if self.push_curriculum_active() else 1.0
        self.survival_window: deque[bool] = deque()
        self.survived_in_window = 0
        self.global_step = 0
        self.reset_metrics()

    def setup_constants(self) -> None:
        """Build the masks, scales and sizes that stay fixed during a run."""
        c = self.config
        r = self.robot
        d = self.device
        self.joint_count = len(r.joint_names)
        groups = [robot_module.TORQUE_GROUPS[n] for n in r.joint_names]
        self.leg_mask = torch.tensor([g in ("hip", "hip_yaw", "knee_ankle") for g in groups], device=d)
        self.hip_yaw_mask = torch.tensor([g == "hip_yaw" for g in groups], device=d)
        self.torso_mask = torch.tensor([g == "torso" for g in groups], device=d)
        self.arm_mask = torch.tensor([g in ("shoulder", "elbow", "wrist") for g in groups], device=d)
        self.leg_joint_count = int(self.leg_mask.sum())
        self.contact_pattern = torch.tensor([LEFT | RIGHT, RIGHT, LEFT | RIGHT, LEFT], device=d)
        self.foot_left = torch.tensor([n.startswith("l_") for n in r.foot_pad_names], device=d)
        self.pads_per_foot = int(self.foot_left.sum())
        sensors = robot_module.FORCE_TORQUE_SENSORS
        self.pad_sensor = torch.tensor([sensors.index(f"{n}_ft_sensor") for n in r.foot_pad_names], device=d)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=d, dtype=torch.float32)
        self.force_range = r.body_weight * float(c.force_sensor_range_weights)
        # Torque range: the force range times the longest lever a ground force can have about the sensor, which is half
        # the foot-pad length for the foot sensors and the hip-to-foot-pad distance for the leg sensors.
        levers = [r.foot_pad_half_length if "foot" in s else r.hip_to_foot_pad_distance for s in sensors]
        self.torque_range = torch.tensor([self.force_range * lever for lever in levers], device=d,
                                         dtype=torch.float32).view(1, -1, 1)
        self.target_height = float(c.target_height)
        self.reward_scale = self.dt if c.reward_scale_by_timestep else 1.0
        fixed_entries = sum(len(signs) for group in (MIRROR_SIGNS_BEFORE_SENSORS, MIRROR_SIGNS_AFTER_SENSORS)
                            for signs in group.values())
        self.obs_size = fixed_entries + len(sensors) * 6 + 2 * self.joint_count
        self.action_size = self.joint_count
        evaluators = max(min(int(c.evaluation_robots), self.num_envs - 1), 0) if self.training else 0
        self.evaluator = torch.zeros(self.num_envs, dtype=torch.bool, device=d)
        self.evaluator[torch.arange(evaluators, device=d) * self.num_envs // evaluators] = True
        rate = float(c.force_torque_update_rate)
        self.sensor_period_steps = max(1, round(1.0 / (rate * self.dt))) if rate > 0 else 1

    def setup_state(self) -> None:
        """Allocate the per-robot state: commands, heading control, gait timers, previous actions and sensors."""
        n, j, d = self.num_envs, self.joint_count, self.device
        self.steps = torch.zeros(n, dtype=torch.long, device=d)
        self.episode_return = torch.zeros(n, device=d, dtype=torch.float32)
        self.forward = torch.zeros(n, device=d, dtype=torch.float32)
        self.yaw_rate = torch.zeros(n, device=d, dtype=torch.float32)
        self.standing = torch.ones(n, dtype=torch.bool, device=d)
        self.heading_active = torch.zeros(n, dtype=torch.bool, device=d)
        self.heading_set = torch.zeros(n, dtype=torch.bool, device=d)
        self.heading_offset = torch.zeros(n, device=d, dtype=torch.float32)
        self.heading_target = torch.zeros(n, device=d, dtype=torch.float32)
        self.heading_limit = torch.zeros(n, device=d, dtype=torch.float32)
        self.heading_start = torch.zeros(n, device=d, dtype=torch.float32)
        self.heading_rate = torch.zeros(n, device=d, dtype=torch.float32)
        self.heading_reference = torch.zeros(n, device=d, dtype=torch.float32)
        self.gait_period = torch.zeros(n, device=d, dtype=torch.float32)
        self.phase_offset = torch.zeros(n, device=d, dtype=torch.float32)
        self.turns = torch.zeros(n, 2, device=d, dtype=torch.float32)
        self.gait_contacts = torch.full((n,), -1, dtype=torch.long, device=d)
        self.rewarded_segment = torch.full((n,), -1, dtype=torch.long, device=d)
        self.air_time = torch.zeros(n, 2, device=d, dtype=torch.float32)
        self.airborne = torch.zeros(n, 2, dtype=torch.bool, device=d)
        self.swing_segment = torch.full((n,), -1, dtype=torch.long, device=d)
        self.swing_lifted = torch.zeros(n, dtype=torch.bool, device=d)
        self.swing_spoiled = torch.zeros(n, dtype=torch.bool, device=d)
        self.previous_joint_velocities = torch.zeros(n, j, device=d, dtype=torch.float32)
        self.earlier_joint_velocities = torch.zeros(n, j, device=d, dtype=torch.float32)
        self.action = torch.zeros(n, j, device=d, dtype=torch.float32)
        self.previous_action = torch.zeros(n, j, device=d, dtype=torch.float32)
        self.torques = torch.zeros(n, j, device=d, dtype=torch.float32)
        self.next_push = torch.full((n,), math.inf, device=d, dtype=torch.float32)
        self.wrench = torch.zeros(n, len(robot_module.FORCE_TORQUE_SENSORS), 6, device=d, dtype=torch.float32)
        self.contact_force = torch.zeros(n, len(self.robot.foot_pad_body_ids), device=d, dtype=torch.float32)

    def uniform(self, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
        """Uniform random numbers in [low, high) from the environment's generator.

        Args:
            shape: Shape of the result.
            low: Lower bound.
            high: Upper bound.

        Returns:
            The random numbers.
        """
        return low + (high - low) * torch.rand(shape, generator=self.generator, device=self.device)

    def push_curriculum_active(self) -> bool:
        """Whether the push strength ramps up with survival.

        Returns:
            True when the settings define a survival range for the push curriculum.
        """
        c = self.config
        return c.max_episode_seconds > 0 and c.push_curriculum_full_survival > c.push_curriculum_start_survival

    def counts_as_standing(self, forward: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Which commands are small enough to count as standing still.

        Args:
            forward: Forward speed commands (m/s).
            yaw: Turn rate commands (rad/s).

        Returns:
            True where both are below their standing thresholds.
        """
        c = self.config
        still_f = (forward == 0) | (forward.abs() < c.standing_forward_threshold)
        still_y = (yaw == 0) | (yaw.abs() < c.standing_yaw_threshold)
        return still_f & still_y

    def gait_cycle(self, standing: torch.Tensor) -> torch.Tensor:
        """Length of one gait cycle (two steps) in seconds.

        gait_cycle_seconds while walking, 0 while standing, which stops the clock (its sin/cos inputs are zeroed in
        get_robot_observation()).

        Args:
            standing: Robots with a standing command.

        Returns:
            The cycle lengths (s).
        """
        seconds = max(float(self.config.gait_cycle_seconds), 0.0)
        return torch.where(standing, 0.0, seconds)

    def assign_commands(self, ids: torch.Tensor) -> None:
        """Give robots new commands (fixed, manual or random) and reset their heading control and gait period.

        Args:
            ids: Robot indices.
        """
        if ids.numel() == 0:
            return
        self.heading_active[ids] = False
        self.heading_set[ids] = False
        self.heading_offset[ids] = 0.0
        self.heading_target[ids] = 0.0
        self.heading_limit[ids] = 0.0
        self.heading_start[ids] = 0.0
        self.heading_rate[ids] = 0.0
        self.heading_reference[ids] = 0.0
        if self.fixed is not None:
            self.assign_fixed_commands(ids)
        elif self.manual_command is not None:
            self.assign_manual_command(ids)
        else:
            self.assign_random_commands(ids)
        self.gait_period[ids] = self.gait_cycle(self.standing[ids])

    def assign_fixed_commands(self, ids: torch.Tensor) -> None:
        """Commands set with set_fixed_commands, as the test scripts use.

        Args:
            ids: Robot indices.
        """
        c = self.config
        assert self.fixed is not None
        forward = self.fixed["forward"][ids]
        turn = self.fixed["turn"][ids]
        if c.heading_command:
            yaw = torch.clamp(c.heading_command_gain * turn, -c.command_yaw_range, c.command_yaw_range)
        else:
            yaw = turn
        standing = self.counts_as_standing(forward, yaw)
        forward = torch.where(standing, torch.zeros_like(forward), forward)
        yaw = torch.where(standing, torch.zeros_like(yaw), yaw)
        self.forward[ids] = forward
        self.yaw_rate[ids] = yaw
        self.standing[ids] = standing
        if c.heading_command:
            self.heading_active[ids] = ~standing
            self.heading_offset[ids] = torch.where(standing, torch.zeros_like(turn), turn)
            self.heading_limit[ids] = torch.where(standing, torch.zeros_like(turn),
                                                  torch.full_like(turn, c.command_yaw_range))

    def assign_manual_command(self, ids: torch.Tensor) -> None:
        """The command set with set_manual_command, as play's keys use.

        Args:
            ids: Robot indices.
        """
        c = self.config
        assert self.manual_command is not None
        forward, yaw, standing = self.manual_command
        self.forward[ids] = forward
        self.yaw_rate[ids] = yaw
        self.standing[ids] = standing
        if c.heading_command and not standing:
            # Turn rate (play's arrow keys), not limited, so rates beyond the trained
            # command_yaw_range can be tested. The reference heading advances by rate * dt every
            # physics step (update_heading) and the command is rate + gain * heading error, not
            # clamped, so the feedback always has room to correct.
            self.heading_active[ids] = True
            self.heading_rate[ids] = yaw
            self.heading_limit[ids] = math.inf

    def assign_random_commands(self, ids: torch.Tensor) -> None:
        """Random training commands.

        A robot stands with probability standing_fraction; otherwise it gets a forward speed and a turn: a heading
        change with heading_command, else a turn rate. Commands too small to walk count as standing.

        Args:
            ids: Robot indices.
        """
        c = self.config
        k = ids.numel()
        forward = torch.zeros(k, device=self.device)
        yaw = torch.zeros(k, device=self.device)
        standing = torch.ones(k, dtype=torch.bool, device=self.device)
        active = torch.zeros(k, dtype=torch.bool, device=self.device)
        offset = torch.zeros(k, device=self.device)
        limit = torch.zeros(k, device=self.device)
        forward_range = c.command_forward_range
        yaw_range = c.command_yaw_range
        if forward_range > 0 or yaw_range > 0:
            walking = torch.ones(k, dtype=torch.bool, device=self.device)
            if c.standing_fraction > 0:
                walking = self.uniform((k,), 0.0, 1.0) >= c.standing_fraction
            standing = ~walking
            if forward_range > 0:
                forward = torch.where(walking, self.uniform((k,), 0.0, forward_range), forward)
            if yaw_range > 0:
                if c.heading_command:
                    drawn = self.uniform((k,), -c.heading_command_range, c.heading_command_range)
                    active = walking
                    offset = torch.where(walking, drawn, offset)
                    limit = torch.where(walking, torch.full_like(limit, yaw_range), limit)
                    yaw = torch.where(walking, torch.clamp(c.heading_command_gain * drawn, -yaw_range, yaw_range), yaw)
                else:
                    yaw = torch.where(walking, self.uniform((k,), -yaw_range, yaw_range), yaw)
            still = walking & self.counts_as_standing(forward, yaw)
            forward = torch.where(still, torch.zeros_like(forward), forward)
            yaw = torch.where(still, torch.zeros_like(yaw), yaw)
            standing = standing | still
            active = active & ~still
            offset = torch.where(still, torch.zeros_like(offset), offset)
            limit = torch.where(still, torch.zeros_like(limit), limit)
        self.forward[ids] = forward
        self.yaw_rate[ids] = yaw
        self.standing[ids] = standing
        self.heading_active[ids] = active
        self.heading_offset[ids] = offset
        self.heading_limit[ids] = limit

    def start_gait_clock(self, ids: torch.Tensor) -> None:
        """Start the robots' gait clocks, at a random phase when gait_random_phase is set.

        Args:
            ids: Robot indices.
        """
        if self.config.gait_random_phase:
            self.phase_offset[ids] = self.uniform((ids.numel(),), 0.0, 1.0)
        else:
            self.phase_offset[ids] = 0.0

    def clock_time(self, time: torch.Tensor) -> torch.Tensor:
        """Gait clock time: the episode time shifted by each robot's phase offset.

        Args:
            time: Episode times (s).

        Returns:
            The clock times (s).
        """
        return time + self.phase_offset * self.gait_period

    def gait_phase(self, time: torch.Tensor) -> torch.Tensor:
        """Position in the gait cycle, from 0 to 1; 0 while standing.

        Args:
            time: Episode times (s).

        Returns:
            The phases.
        """
        period = self.gait_period
        cycles = self.clock_time(time) / torch.clamp(period, min=1e-9)
        return torch.where(period > 0, cycles - torch.floor(cycles), torch.zeros_like(cycles))

    def sim_time(self) -> torch.Tensor:
        """Time since each robot's episode started.

        Returns:
            The times (s).
        """
        return self.steps.float() * self.dt

    def update_heading(self, state: RobotState, ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the heading controller and set the turn-rate commands from it.

        A new heading command starts from the current heading; play's turn-rate mode moves the reference heading at the
        commanded rate.

        Args:
            state: The robots' state.
            ids: Only these robots (just reset), or None for all; None also advances the turn-rate reference (once
                per step).

        Returns:
            The robots under heading control, and their absolute heading error (rad).
        """
        active = self.heading_active
        if ids is not None:
            only_ids = torch.zeros_like(active)
            only_ids[ids] = True
            active = active & only_ids
        yaw = rot.yaw_of(state.root_quat)
        time = self.sim_time()
        fresh = active & ~self.heading_set
        self.heading_target = torch.where(fresh, rot.wrap_angle(yaw + self.heading_offset), self.heading_target)
        self.heading_start = torch.where(fresh, time, self.heading_start)
        if ids is None:
            # Once per physics step: theta_ref <- theta_ref + rate * dt (rate is 0 for heading changes).
            self.heading_reference = rot.wrap_angle(self.heading_reference + self.heading_rate * self.dt)
        # A new command starts its reference at theta_0 = current yaw + requested heading change.
        self.heading_reference = torch.where(fresh, self.heading_target, self.heading_reference)
        self.heading_set = self.heading_set | fresh
        error = rot.wrap_angle(self.heading_reference - yaw)
        # Anti-windup for a turn rate the robot cannot follow: if it falls more than
        # RATE_MODE_MAX_LAG behind, the reference waits for it, so the error never reaches 180 degrees,
        # where wrapping would reverse the command. Heading changes (rate 0) are not affected.
        lagging = (self.heading_rate != 0) & (error.abs() > RATE_MODE_MAX_LAG)
        bounded = torch.clamp(error, -RATE_MODE_MAX_LAG, RATE_MODE_MAX_LAG)
        self.heading_reference = torch.where(lagging, rot.wrap_angle(yaw + bounded), self.heading_reference)
        error = torch.where(lagging, bounded, error)
        command = torch.clamp(self.heading_rate + self.config.heading_command_gain * error,
                              -self.heading_limit, self.heading_limit)
        self.yaw_rate = torch.where(active, command, self.yaw_rate)
        return active, error.abs()

    def expected_turn(self) -> torch.Tensor:
        """How far each robot should have turned so far if it followed its turn command perfectly.

        Used only for the turn-response metric.

        Returns:
            The expected turns (rad).
        """
        time = self.sim_time()
        seconds = time - self.heading_start
        ideal = self.heading_rate * seconds + ideal_heading_change(
            self.heading_offset, self.config.heading_command_gain, self.heading_limit, seconds)
        return torch.where(self.heading_active & self.heading_set, ideal, self.turns[:, 0])

    def observe_robot_state(self) -> RobotState:
        """Read the current state of every robot from the simulation.

        Returns:
            The state.
        """
        p = self.physics
        r = self.robot
        foot_pos = p.xpos[:, r.foot_pad_body_ids]
        has_support, support_centroid, support_extent = self.support(
            self.wrench, foot_pos, self.config.contact_force_threshold)
        return RobotState(
            posture_pos=p.xpos[:, r.posture_body_id],
            posture_quat=p.xquat[:, r.posture_body_id],
            posture_lin=p.sensordata[:, r.posture_linear_velocity_indices],
            posture_ang=p.sensordata[:, r.posture_angular_velocity_indices],
            root_pos=p.xpos[:, r.root_body_id],
            root_quat=p.xquat[:, r.root_body_id],
            root_lin=p.sensordata[:, r.root_linear_velocity_indices],
            root_ang=p.sensordata[:, r.root_angular_velocity_indices],
            head=p.xpos[:, r.head_body_id],
            com=p.subtree_com[:, r.root_body_id],
            com_vel=p.sensordata[:, r.com_velocity_indices],
            foot_pos=foot_pos,
            foot_vel=p.sensordata[:, r.foot_pad_linear_velocity_indices],
            foot_sensor_pos=p.site_xpos[:, r.foot_pad_sensor_site_ids],
            foot_sensor_rot=p.site_xmat[:, r.foot_pad_sensor_site_ids],
            q=p.get_joint_positions(),
            qd=p.get_joint_velocities(),
            wrench=self.wrench,
            contact_force=self.contact_force,
            has_support=has_support,
            support_centroid=support_centroid,
            support_extent=support_extent)

    def fallen(self, state: RobotState) -> torch.Tensor:
        """Which robots fell: posture body too low or tilted too far.

        Args:
            state: The robots' state.

        Returns:
            True for fallen robots.
        """
        c = self.config
        too_low = state.posture_pos[:, 2] < c.fall_height_threshold
        return too_low | (rot.tilt_of(state.posture_quat) > c.fall_tilt_threshold_rad)

    def support(self, wrench: torch.Tensor, foot_pos: torch.Tensor,
                threshold: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What the robot stands on, from the foot-pad force sensors.

        Whether any pad is loaded, the load-weighted centre of the loaded pads, and the distance to the farthest one.

        Args:
            wrench: Force-torque readings, [robots, sensors, 6].
            foot_pos: Foot pad positions, [robots, 4, 3].
            threshold: Vertical force (N) above which a pad counts as loaded.

        Returns:
            Whether any pad is loaded, the centre [robots, 3], and the horizontal distance to the farthest loaded
            pad (m).
        """
        loads = wrench[:, self.pad_sensor, 2].abs()
        loaded = loads > threshold
        weights = torch.where(loaded, loads, torch.zeros_like(loads))
        total = weights.sum(1)
        has = total > 0
        centroid = (weights.unsqueeze(-1) * foot_pos).sum(1) / torch.clamp(total, min=1e-9).unsqueeze(-1)
        distance = torch.linalg.norm(foot_pos[..., :2] - centroid.unsqueeze(1)[..., :2], dim=-1)
        extent = torch.where(loaded, distance, torch.zeros_like(distance)).max(1).values
        return has, centroid, extent

    def zmp(self, state: RobotState, threshold: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-moment point of the ground reaction, from the foot-pad force-torque sensors.

        Args:
            state: The robots' state.
            threshold: Vertical force (N) above which a pad counts.

        Returns:
            Whether the total vertical force is above threshold, and the point's world x and y (m).
        """
        sensor = state.foot_sensor_rot
        wrench = state.wrench[:, self.pad_sensor]
        force = -(sensor @ wrench[..., :3].unsqueeze(-1)).squeeze(-1)
        torque = -(sensor @ wrench[..., 3:].unsqueeze(-1)).squeeze(-1)
        position = state.foot_sensor_pos
        use = force[..., 2] > threshold
        numerator_x = position[..., 0] * force[..., 2] - position[..., 2] * force[..., 0] - torque[..., 1]
        numerator_y = position[..., 1] * force[..., 2] - position[..., 2] * force[..., 1] + torque[..., 0]
        zero = torch.zeros_like(numerator_x)
        total = torch.where(use, force[..., 2], zero).sum(1)
        zx = torch.where(use, numerator_x, zero).sum(1) / torch.clamp(total, min=1e-9)
        zy = torch.where(use, numerator_y, zero).sum(1) / torch.clamp(total, min=1e-9)
        return total > threshold, zx, zy

    # Observation layout, 125 numbers per robot; forward and sideways are relative to where the robot faces
    #   height                 1   pelvis height compared with the reference-pose height
    #   gravity                3   which way is down as seen from the pelvis (its tilt)
    #   linear velocity        3   pelvis forward, sideways and vertical speed
    #   angular velocity       3   pelvis roll, pitch and yaw rates
    #   force-torque sensors  36   6 sensors x (3 force + 3 torque), clipped to +-1
    #   support                6   centre of mass vs the loaded feet: offset, speed and capture point
    #                              (forward, sideways each); 0 if no foot is loaded
    #   commands               2   requested forward speed and turn rate
    #   gait clock             2   sin, cos of the timetable phase; 0 while standing
    #   state phase            2   sin, cos of where the body actually is in its step
    #   ZMP                    3   zero-moment point vs the feet (forward, sideways) and a valid flag of 1;
    #                              0 if not valid
    #   joints                64   32 joint angles / half their range and 32 joint speeds / speed limit, interleaved
    def get_robot_observation(self, state: RobotState) -> torch.Tensor:
        """The numbers the policy sees for each robot, each scaled to (-1, 1).

        Args:
            state: The robots' state.

        Returns:
            The observations in the layout above, [robots, obs_size].
        """
        c = self.config
        pos, quat, lin, ang = state.root_pos, state.root_quat, state.root_lin, state.root_ang
        yaw = rot.yaw_of(quat)
        lin_scale = c.base_linear_velocity_scale
        ang_scale = c.base_angular_velocity_scale
        forward, lateral = rotate_to_heading(lin[:, 0], lin[:, 1], yaw)
        roll_rate, pitch_rate = rotate_to_heading(ang[:, 0], ang[:, 1], yaw)
        parts = [
            ((pos[:, 2] - self.robot.reference_pose_root_height) / c.height_observation_span).unsqueeze(1),
            rot.quat_rotate_inverse(quat, self.down.expand(self.num_envs, 3)),
            torch.stack((forward / lin_scale, lateral / lin_scale, lin[:, 2] / lin_scale), 1),
            torch.stack((roll_rate / ang_scale, pitch_rate / ang_scale, ang[:, 2] / ang_scale), 1),
        ]
        force = torch.clamp(state.wrench[..., :3] / self.force_range, -1.0, 1.0)
        torque = torch.clamp(state.wrench[..., 3:] / self.torque_range, -1.0, 1.0)
        parts.append(torch.cat((force, torque), -1).reshape(self.num_envs, -1))
        threshold = c.contact_force_threshold
        has, centroid, extent = state.has_support, state.support_centroid, state.support_extent
        offset_x = state.com[:, 0] - centroid[:, 0]
        offset_y = state.com[:, 1] - centroid[:, 1]
        height = state.com[:, 2] - centroid[:, 2]
        tc = pendulum_time_constant(height, self.robot.gravity)
        span = torch.where(extent > 1e-3, extent, torch.ones_like(extent))
        cf, cl = rotate_to_heading(offset_x, offset_y, yaw)
        vf, vl = rotate_to_heading(state.com_vel[:, 0], state.com_vel[:, 1], yaw)
        pf, pl = rotate_to_heading(offset_x + state.com_vel[:, 0] * tc, offset_y + state.com_vel[:, 1] * tc, yaw)
        support = torch.stack((cf / span, cl / span, vf / lin_scale, vl / lin_scale, pf / span, pl / span), 1)
        parts.append(torch.where(has.unsqueeze(1), support, torch.zeros_like(support)))
        forward_scale = c.command_forward_range
        yaw_scale = c.command_yaw_range
        commands = torch.stack((
            self.forward / forward_scale if forward_scale > 0 else torch.zeros_like(self.forward),
            self.yaw_rate / yaw_scale if yaw_scale > 0 else torch.zeros_like(self.yaw_rate)), 1)
        parts.append(commands)
        phase = self.gait_phase(self.sim_time())
        clock = torch.stack((torch.sin(2 * math.pi * phase), torch.cos(2 * math.pi * phase)), 1)
        parts.append(torch.where(self.standing.unsqueeze(1), torch.zeros_like(clock), clock))
        parts.append(self.state_phase(state, yaw))
        valid, zx, zy = self.zmp(state, threshold)
        zf, zl = rotate_to_heading(zx - centroid[:, 0], zy - centroid[:, 1], yaw)
        zmp = torch.stack((zf / span, zl / span, torch.ones_like(zf)), 1)
        parts.append(torch.where((valid & has).unsqueeze(1), zmp, torch.zeros_like(zmp)))
        joints = torch.stack((
            state.q / (0.5 * self.robot.joint_ranges),
            state.qd / self.robot.joint_speed_limits), -1)
        parts.append(joints.reshape(self.num_envs, -1))
        return torch.cat(parts, 1)

    def state_phase(self, state: RobotState, yaw: torch.Tensor) -> torch.Tensor:
        """Real state phase of the robot.

        The inverted-pendulum phase of the centre of mass over the stance foot, from the body's motion rather than the
        gait clock.

        Args:
            state: The robots' state.
            yaw: Their headings (rad).

        Returns:
            The phase as (sin, cos), [robots, 2]; 0 when no foot is loaded.
        """
        loads = state.wrench[:, self.pad_sensor, 2].abs()
        left_load = (loads * self.foot_left).sum(1)
        right_load = loads.sum(1) - left_load
        total = left_load + right_load
        stance_left = left_load >= right_load
        side = torch.where(stance_left.unsqueeze(1), self.foot_left.unsqueeze(0), ~self.foot_left.unsqueeze(0))
        stance = (state.foot_pos * side.unsqueeze(-1)).sum(1) / side.sum(1, keepdim=True).clamp(min=1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        offset = state.com - stance
        forward_offset = c * offset[:, 0] + s * offset[:, 1]
        forward_velocity = c * state.com_vel[:, 0] + s * state.com_vel[:, 1]
        # Pendulum time constant sqrt(height / g) weighs velocity against offset
        height = state.com[:, 2] - stance[:, 2]
        gamma = pendulum_time_constant(height, self.robot.gravity)
        phase = torch.atan2(gamma * forward_velocity, forward_offset)
        values = torch.stack((torch.sin(phase), torch.cos(phase)), 1)
        return torch.where((total > 0).unsqueeze(1), values, torch.zeros_like(values))

    def desired_contacts(self, time: torch.Tensor, period: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """According to the gait, which feet should be on the ground right now.

        Args:
            time: Gait clock times (s).
            period: Gait cycle lengths (s), 0 while standing.

        Returns:
            The desired contacts (LEFT, RIGHT or both) and the running number of the timetable phase (-1 while
            standing).
        """
        c = self.config
        valid = period > 0
        safe = torch.clamp(period, min=1e-9)
        cycle = torch.floor(time / safe)
        t = time - cycle * safe
        step = 0.5 * safe
        ds = min(max(c.gait_double_support_fraction, 0.0), 1.0) * step
        ss = step - ds
        index = (t >= ds).long() + (t >= ds + ss).long() + (t >= 2 * ds + ss).long()
        contacts = self.contact_pattern[index]
        segment = cycle.long() * 4 + index
        segment = torch.where(valid, segment, -1)
        contacts = torch.where(valid, contacts, LEFT | RIGHT)
        return contacts, segment

    def compute_reward(self, state: RobotState) -> tuple[torch.Tensor, dict[str, torch.Tensor], RewardDiagnostics]:
        """Compute every reward term, the total reward and the diagnostics for the metrics.

        Also advances the gait timers (air time, contacts, swing state), so it must run exactly once per step.

        Args:
            state: The robots' state after the step.

        Returns:
            The total (rewards minus penalties), the scaled terms by name in TERMS order, and the diagnostics.
        """
        c = self.config
        roll, pitch = rot.roll_pitch_of(state.posture_quat)
        joint_terms, leg_speed = self.compute_joint_terms(state)
        tracking_terms, tracking_diagnostics = self.compute_tracking_terms(state)
        gait_terms, gait, gait_diagnostics = self.compute_gait_terms(state)
        swing_terms, swing_diagnostics = self.compute_swing_terms(state, gait, roll, pitch)
        terms = {"alive": torch.full((self.num_envs,), c.alive_bonus, device=self.device),
                 **self.compute_posture_terms(state, roll, pitch), **joint_terms, **tracking_terms, **gait_terms,
                 **swing_terms, **self.compute_capture_point_terms(state)}
        t = {key: terms[key] * self.reward_scale for key in TERMS}
        total = cast(torch.Tensor, sum(t[key] if key in POSITIVE_TERMS else -t[key] for key in TERMS))
        diagnostics = RewardDiagnostics(walking=~self.standing, leg_joint_speed=leg_speed,
                                      **tracking_diagnostics, **gait_diagnostics, **swing_diagnostics)
        return total, t, diagnostics

    def compute_posture_terms(self, state: RobotState, roll: torch.Tensor,
                              pitch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Posture penalties: vertical speed, tilt rate, uprightness, head offset and chest height.

        Args:
            state: The robots' state.
            roll: Roll of the posture body (rad).
            pitch: Pitch of the posture body (rad).

        Returns:
            The unscaled terms by name.
        """
        c = self.config
        rate = state.posture_ang
        head = rot.quat_rotate_inverse(state.posture_quat, state.head - state.posture_pos)
        return {
            "vertical_velocity": c.vertical_velocity_weight * state.posture_lin[:, 2] ** 2,
            "tilt_rate": c.tilt_rate_weight * (rate[:, 0] ** 2 + rate[:, 1] ** 2),
            "upright": c.upright_weight * (roll ** 2 + (pitch - c.chest_lean_target) ** 2),
            "upper_body_offset": c.upper_body_offset_weight * (head[:, 0] ** 2 + head[:, 1] ** 2),
            "height": c.height_weight * (self.target_height - state.posture_pos[:, 2]) ** 2,
        }

    def compute_joint_terms(self, state: RobotState) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Joint penalties: torque, action rate, speed, acceleration, jerk and deviation from the reference pose.

        Args:
            state: The robots' state.

        Returns:
            The unscaled terms by name, and the mean absolute leg joint speed (rad/s).
        """
        c = self.config
        dt = self.dt
        velocity = state.qd
        first = velocity - self.previous_joint_velocities
        second = velocity - 2 * self.previous_joint_velocities + self.earlier_joint_velocities
        deviation = state.q - self.robot.reference_positions
        arm = self.arm_mask
        body = ~self.arm_mask
        stand_still_error = (deviation.abs() * body).sum(1)
        terms = {
            "torque": c.torque_weight * (torch.sqrt((self.torques ** 2).sum(1)) + self.torques.abs().sum(1)),
            "action_rate": c.action_rate_weight * ((self.action - self.previous_action) ** 2).sum(1),
            "velocity_rate": c.velocity_rate_weight * (first ** 2 + second ** 2).sum(1),
            "joint_velocity": c.joint_velocity_weight * (velocity ** 2).sum(1),
            "joint_acceleration": c.joint_acceleration_weight * ((first / dt) ** 2).sum(1),
            "joint_jerk": c.joint_jerk_weight * ((second / dt ** 2) ** 2).sum(1),
            "pose": c.pose_weight * ((deviation ** 2) * body).sum(1),
            "arm_pose": c.arm_pose_weight * ((deviation ** 2) * arm).sum(1),
            "stand_still": torch.where(self.standing, c.stand_still_weight * stand_still_error, 0.0),
            "arm_stand_still": c.arm_stand_still_weight * (deviation.abs() * arm).sum(1),
            "hip_yaw": c.hip_yaw_weight * ((deviation ** 2) * (body & self.hip_yaw_mask)).sum(1),
            "waist": c.waist_deviation_weight * ((deviation ** 2) * (body & self.torso_mask)).sum(1),
        }
        leg_speed = (velocity.abs() * self.leg_mask).sum(1) / self.leg_joint_count
        return terms, leg_speed

    def compute_tracking_terms(self, state: RobotState) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Velocity tracking rewards for the forward speed and turn rate commands.

        Args:
            state: The robots' state.

        Returns:
            The unscaled terms by name, and the tracking diagnostics.
        """
        c = self.config
        forward_speed, lateral_speed = rotate_to_heading(
            state.root_lin[:, 0], state.root_lin[:, 1], rot.yaw_of(state.root_quat))
        yaw_rate = state.root_ang[:, 2]
        yaw_rate_error = self.yaw_rate - yaw_rate
        sigma = c.tracking_sigma if c.tracking_sigma > 0 else 1.0
        angular_sigma = c.angular_tracking_sigma if c.angular_tracking_sigma > 0 else sigma
        linear_error_squared = (self.forward - forward_speed) ** 2 + lateral_speed ** 2
        linear_score = torch.exp(-linear_error_squared / sigma)
        terms = {
            "linear_velocity": c.linear_velocity_weight * linear_score,
            "angular_velocity": c.angular_velocity_weight * torch.exp(-(yaw_rate_error ** 2) / angular_sigma),
        }
        diagnostics = {
            "forward_speed": forward_speed, "forward_command": self.forward.clone(),
            "linear_error": torch.sqrt(linear_error_squared), "yaw_error": yaw_rate_error.abs(),
            "linear_score": linear_score, "yaw_rate": yaw_rate, "yaw_command": self.yaw_rate.clone()}
        return terms, diagnostics

    def compute_gait_terms(
            self, state: RobotState) -> tuple[dict[str, torch.Tensor], GaitContacts, dict[str, torch.Tensor]]:
        """Gait terms from the timetable: stance, flight, phase changes, air time, contact count and contact force.

        Updates the contact and air-time timers.

        Args:
            state: The robots' state.

        Returns:
            The unscaled terms by name, the planned and actual contacts, and the gait diagnostics.
        """
        c = self.config
        n = self.num_envs
        dt = self.dt
        left = self.foot_left.unsqueeze(0)
        loads = state.wrench[:, self.pad_sensor, 2].abs()
        left_load = (loads * self.foot_left).sum(1)
        right_load = (loads * ~self.foot_left).sum(1)
        foot_speed_squared = (state.foot_vel ** 2).sum(-1)
        left_speed = (foot_speed_squared * left).sum(1) / self.pads_per_foot
        right_speed = (foot_speed_squared * ~left).sum(1) / self.pads_per_foot
        desired, segment = self.desired_contacts(self.clock_time(self.sim_time()), self.gait_period)
        walking = ~self.standing & (self.gait_period > 0)
        stance_score = torch.zeros(n, device=self.device)
        flight_score = torch.zeros(n, device=self.device)
        for foot, load, speed in ((LEFT, left_load, left_speed), (RIGHT, right_load, right_speed)):
            indicator = torch.where((desired & foot) != 0, 1.0, -1.0)
            stance_score += indicator * torch.clamp(load, max=self.robot.body_weight)
            flight_score -= torch.where(indicator > 0, indicator * speed, 0.0)
        stance_score = torch.where(walking, stance_score, 0.0)
        flight_score = torch.where(walking, flight_score, 0.0)
        limit = c.contact_force_limit
        contact_excess = torch.clamp(left_load - limit, min=0) + torch.clamp(right_load - limit, min=0)
        left_contact = (state.contact_force * left).sum(1) > c.physics_contact_threshold
        right_contact = (state.contact_force * ~left).sum(1) > c.physics_contact_threshold
        actual = left_contact.long() * LEFT + right_contact.long() * RIGHT
        clock_contacts = actual.clone()
        for f, foot in ((0, LEFT), (1, RIGHT)):
            short_lift = ((actual & foot) == 0) & (self.air_time[:, f] + dt < c.swing_min_air_time - 0.5 * dt)
            clock_contacts = torch.where(short_lift & ((desired & foot) == 0), clock_contacts | foot, clock_contacts)
        contact_number = torch.zeros(n, device=self.device)
        for foot in (LEFT, RIGHT):
            matches = ((clock_contacts & foot) != 0) == ((desired & foot) != 0)
            contact_number += 0.5 * torch.where(matches, 1.0, c.feet_contact_number_mismatch)
        contact_number = torch.where(walking | self.standing, contact_number, 0.0)
        phase_change = (walking & (clock_contacts == desired) & (self.gait_contacts >= 0)
                        & (self.gait_contacts != desired) & (segment != self.rewarded_segment))
        self.rewarded_segment = torch.where(phase_change, segment, self.rewarded_segment)
        self.gait_contacts = clock_contacts
        air_score = torch.zeros(n, device=self.device)
        touchdowns = torch.zeros(n, device=self.device)
        touchdown_air = torch.zeros(n, device=self.device)
        for f, loaded in ((0, left_contact), (1, right_contact)):
            landing = loaded & self.airborne[:, f]
            air_score += torch.where(landing, self.air_time[:, f] - c.feet_air_time_threshold, 0.0)
            touchdown_air += torch.where(landing, self.air_time[:, f], 0.0)
            touchdowns += landing.float()
            self.air_time[:, f] = torch.where(loaded, 0.0, self.air_time[:, f] + dt)
            self.airborne[:, f] = ~loaded
        terms = {
            "stance": c.stance_weight * stance_score,
            "flight": c.flight_weight * flight_score,
            "phase_change": c.phase_change_weight * phase_change.float(),
            "feet_air_time": torch.where(self.standing, 0.0, c.feet_air_time_weight * air_score),
            "feet_contact_number": c.feet_contact_number_weight * contact_number,
            "contact": c.contact_force_weight * contact_excess,
        }
        gait = GaitContacts(desired=desired, segment=segment, walking=walking, left_contact=left_contact,
                               right_contact=right_contact, actual=actual)
        diagnostics = {"touchdowns": touchdowns, "touchdown_air_time": touchdown_air,
                       "double_support": actual == (LEFT | RIGHT)}
        return terms, gait, diagnostics

    def compute_swing_terms(self, state: RobotState, gait: GaitContacts, roll: torch.Tensor,
                            pitch: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Swing-foot clearance reward and penalty.

        Updates the swing timers.

        Args:
            state: The robots' state.
            gait: This step's planned and actual contacts.
            roll: Roll of the posture body (rad).
            pitch: Pitch of the posture body (rad).

        Returns:
            The unscaled terms by name, and the swing diagnostics.
        """
        c = self.config
        heights = state.foot_pos[..., 2]
        lowest_left = heights[:, self.foot_left].min(1).values
        lowest_right = heights[:, ~self.foot_left].min(1).values
        swing_score = torch.zeros(self.num_envs, device=self.device)
        if c.swing_height_target > 0:
            single = (gait.desired == LEFT) | (gait.desired == RIGHT)
            active = gait.walking & single
            left_swings = gait.desired == RIGHT
            new_segment = active & (gait.segment != self.swing_segment)
            self.swing_segment = torch.where(new_segment, gait.segment, self.swing_segment)
            self.swing_lifted = torch.where(new_segment, False, self.swing_lifted)
            self.swing_spoiled = torch.where(new_segment, False, self.swing_spoiled)
            swing_contact = torch.where(left_swings, gait.left_contact, gait.right_contact)
            self.swing_spoiled = torch.where(active & swing_contact, self.swing_spoiled | self.swing_lifted,
                                             self.swing_spoiled)
            lifting = active & ~swing_contact & ~self.swing_spoiled
            self.swing_lifted = torch.where(lifting, True, self.swing_lifted)
            if c.swing_height_max_tilt > 0:
                upright = torch.sqrt(roll ** 2 + pitch ** 2) <= c.swing_height_max_tilt
            else:
                upright = torch.ones_like(lifting)
            clearance = torch.where(left_swings, lowest_left - lowest_right, lowest_right - lowest_left)
            score = torch.where(upright, torch.clamp(clearance / c.swing_height_target, 0.0, 1.0), 0.0)
            swing_score = torch.where(lifting, score, swing_score)
        single_actual = (gait.actual == LEFT) | (gait.actual == RIGHT)
        actual_clearance = torch.where(gait.actual == LEFT, lowest_right - lowest_left, lowest_left - lowest_right)
        swing_height_error = torch.where(single_actual, (actual_clearance - c.swing_height_target) ** 2, 0.0)
        terms = {
            "swing_height": c.swing_height_weight * swing_score,
            "swing_height_penalty": c.swing_height_penalty_weight * swing_height_error,
        }
        diagnostics = {"single_support": single_actual,
                       "swing_clearance": torch.where(single_actual, actual_clearance, 0.0)}
        return terms, diagnostics

    def compute_capture_point_terms(self, state: RobotState) -> dict[str, torch.Tensor]:
        """Capture-point reward: how close the capture point stays to the centre of the support.

        Args:
            state: The robots' state.

        Returns:
            The unscaled term by name.
        """
        c = self.config
        centroid, extent = state.support_centroid, state.support_extent
        usable = state.has_support & (extent > 1e-3)
        tc = pendulum_time_constant(state.com[:, 2] - centroid[:, 2], self.robot.gravity)
        safe_extent = torch.clamp(extent, min=1e-9)
        px = (state.com[:, 0] - centroid[:, 0] + state.com_vel[:, 0] * tc) / safe_extent
        py = (state.com[:, 1] - centroid[:, 1] + state.com_vel[:, 1] * tc) / safe_extent
        capture = torch.where(usable, torch.exp(-(px ** 2 + py ** 2) / (c.capture_point_sigma ** 2)), 0.0)
        return {"capture_point": c.capture_point_weight * capture}

    def reset_metrics(self) -> None:
        """Start new metric sums for the training and the evaluation robots."""
        def zeros() -> torch.Tensor:
            return torch.zeros((), device=self.device, dtype=torch.float64)

        self.metrics = {
            group: GroupMetrics(terms={k: zeros() for k in TERMS}, gait={k: zeros() for k in GAIT_FIELDS},
                                steps=zeros(), reward=zeros())
            for group in ("train", "eval")}
        self.negative_steps = zeros()
        self.worst_reward = zeros()

    def record_step_metrics(self, terms: dict[str, torch.Tensor], diagnostics: RewardDiagnostics,
                            heading_active: torch.Tensor, heading_error: torch.Tensor, reward: torch.Tensor) -> None:
        """Add this step's reward terms and gait statistics to the metric sums.

        Args:
            terms: The scaled reward terms by name.
            diagnostics: This step's diagnostics.
            heading_active: Robots under heading control.
            heading_error: Their absolute heading error (rad).
            reward: The total reward per robot.
        """
        expected = self.expected_turn()
        walking = diagnostics.walking
        standing = ~walking
        for group, mask in (("train", ~self.evaluator), ("eval", self.evaluator)):
            if not bool(mask.any()):
                continue
            m = self.metrics[group]
            mf = mask.double()
            for key, value in terms.items():
                m.terms[key] += (value.double() * mf).sum()
            m.steps += mf.sum()
            m.reward += (reward.double() * mf).sum()
            g = m.gait
            wm = (walking & mask).double()
            sm = (standing & mask).double()
            single = (diagnostics.single_support & walking & mask).double()
            g["walking_steps"] += wm.sum()
            g["forward_speed"] += (diagnostics.forward_speed.double() * wm).sum()
            g["forward_command"] += (diagnostics.forward_command.double() * wm).sum()
            g["touchdowns"] += (diagnostics.touchdowns.double() * wm).sum()
            g["touchdown_air_time"] += (diagnostics.touchdown_air_time.double() * wm).sum()
            g["linear_error"] += (diagnostics.linear_error.double() * wm).sum()
            g["yaw_error"] += (diagnostics.yaw_error.double() * wm).sum()
            g["linear_score"] += (diagnostics.linear_score.double() * wm).sum()
            g["turn_command"] += (diagnostics.yaw_command.abs().double() * wm).sum()
            g["turn_response"] += (self.turns[:, 1].double() * expected.double() * wm).sum()
            g["expected_turn_squares"] += ((expected.double() ** 2) * wm).sum()
            hm = (heading_active & walking & mask).double()
            g["heading_steps"] += hm.sum()
            g["heading_error"] += (heading_error.double() * hm).sum()
            g["single_support_steps"] += single.sum()
            g["swing_clearance"] += (diagnostics.swing_clearance.double() * single).sum()
            g["standing_steps"] += sm.sum()
            g["standing_double_support_steps"] += (diagnostics.double_support.double() * sm).sum()
            g["standing_touchdowns"] += (diagnostics.touchdowns.double() * sm).sum()
            g["standing_leg_joint_speed"] += (diagnostics.leg_joint_speed.double() * sm).sum()

    def reset_robots(self, ids: torch.Tensor) -> None:
        """Restart robots in a randomized reference pose with fresh timers, sensors and commands.

        Writes the start state into the simulation; run physics.step1 afterwards to update what depends on it.

        Args:
            ids: Robot indices.
        """
        if ids.numel() == 0:
            return
        c = self.config
        k = ids.numel()
        p = self.physics
        noise = c.reset_base_rotation_noise
        roll = self.uniform((k,), -noise, noise) if noise > 0 else torch.zeros(k, device=self.device)
        pitch = self.uniform((k,), -noise, noise) if noise > 0 else torch.zeros(k, device=self.device)
        quat = rot.quat_from_euler(roll, pitch, torch.zeros_like(roll))
        position_noise = c.reset_joint_position_noise
        velocity_noise = c.reset_joint_velocity_noise
        q = self.robot.reference_positions.unsqueeze(0).repeat(k, 1)
        if position_noise > 0:
            q = q + self.uniform((k, self.joint_count), -position_noise, position_noise)
        if velocity_noise > 0:
            qd = self.uniform((k, self.joint_count), -velocity_noise, velocity_noise)
        else:
            qd = torch.zeros(k, self.joint_count, device=self.device)
        q = self.flatten_feet(q, quat)
        qpos = p.qpos[ids]
        qpos[:, 0:3] = torch.tensor([0.0, 0.0, self.robot.reference_pose_root_height], device=self.device)
        qpos[:, 3:7] = quat
        qpos[:, self.robot.q_indices] = q
        p.qpos[ids] = qpos
        qvel = torch.zeros(k, p.qvel.shape[1], device=self.device)
        qvel[:, self.robot.q_dot_indices] = qd
        p.qvel[ids] = qvel
        p.qacc_warmstart[ids] = 0.0
        p.ctrl[ids] = 0.0
        self.steps[ids] = 0
        self.episode_return[ids] = 0.0
        self.turns[ids] = 0.0
        self.gait_contacts[ids] = -1
        self.rewarded_segment[ids] = -1
        self.air_time[ids] = 0.0
        self.airborne[ids] = False
        self.swing_segment[ids] = -1
        self.swing_lifted[ids] = False
        self.swing_spoiled[ids] = False
        self.previous_joint_velocities[ids] = 0.0
        self.earlier_joint_velocities[ids] = 0.0
        self.action[ids] = 0.0
        self.previous_action[ids] = 0.0
        self.torques[ids] = 0.0
        self.wrench[ids] = 0.0
        self.contact_force[ids] = 0.0
        interval = c.push_interval_seconds
        self.next_push[ids] = interval if interval > 0 else math.inf
        self.assign_commands(ids)
        self.start_gait_clock(ids)

    def flatten_feet(self, q: torch.Tensor, base_quat: torch.Tensor) -> torch.Tensor:
        """Set each leg's ankle pitch and roll so its sole is parallel to the floor.

        Args:
            q: Joint angles, changed in place, [robots, joints].
            base_quat: Root orientations (w, x, y, z), [robots, 4].

        Returns:
            q.
        """
        index = {name: i for i, name in enumerate(self.robot.joint_names)}
        sole = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(q.shape[0], 3)
        for chain in self.robot.leg_joint_chains:
            leg = base_quat
            for joint in chain[:-2]:
                axis_t = torch.tensor(joint.axis, device=self.device, dtype=torch.float32).expand(q.shape[0], 3)
                leg = rot.quat_multiply(leg, rot.quat_from_axis_angle(axis_t, q[:, index[joint.name]]))
            pitch, roll = chain[-2], chain[-1]
            pitch_axis_t = torch.tensor(pitch.axis, device=self.device, dtype=torch.float32)
            roll_axis_t = torch.tensor(roll.axis, device=self.device, dtype=torch.float32)
            third = torch.linalg.cross(roll_axis_t, pitch_axis_t)
            side = -1.0 if float(torch.dot(sole[0], third)) < 0 else 1.0
            normal = side * rot.quat_rotate_inverse(leg, sole)
            roll_angle = -torch.asin(torch.clamp(normal @ pitch_axis_t, -1.0, 1.0))
            pitch_angle = torch.atan2(normal @ roll_axis_t, normal @ third)
            q[:, index[roll.name]] = torch.clamp(roll_angle, roll.lower, roll.upper)
            q[:, index[pitch.name]] = torch.clamp(pitch_angle, pitch.lower, pitch.upper)
        return q

    def apply_pushes(self) -> torch.Tensor:
        """Push the robots whose push is due: replace their horizontal velocity with a random one.

        Returns:
            Indices of the pushed robots.
        """
        c = self.config
        if c.push_interval_seconds <= 0 or c.push_velocity <= 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        due = self.sim_time() >= self.next_push
        ids = torch.nonzero(due).flatten()
        if ids.numel() == 0:
            return ids
        self.next_push[ids] += c.push_interval_seconds
        if self.push_scale <= 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        magnitude = self.push_scale * c.push_velocity
        k = ids.numel()
        velocity = self.physics.qvel[ids]
        velocity[:, 0] = self.uniform((k,), -magnitude, magnitude)
        velocity[:, 1] = self.uniform((k,), -magnitude, magnitude)
        self.physics.qvel[ids] = velocity
        return ids

    def record_finished_episodes(self, ids: torch.Tensor) -> None:
        """Record the length and return of episodes that just ended, and their survival for the push curriculum.

        Args:
            ids: Robots whose episode ended.
        """
        lengths = self.steps[ids]
        returns = self.episode_return[ids]
        evaluators = self.evaluator[ids]
        for group, mask in (("train", ~evaluators), ("eval", evaluators)):
            if bool(mask.any()):
                self.metrics[group].finished_steps.append(lengths[mask])
                self.metrics[group].finished_returns.append(returns[mask])
        self.record_survival(lengths)

    def record_survival(self, steps: torch.Tensor) -> None:
        """Update the push curriculum from whether recent episodes lasted to the time limit.

        Args:
            steps: Lengths of the episodes that just ended.
        """
        c = self.config
        if not self.push_curriculum_active():
            return
        window = int(c.push_curriculum_window)
        limit = c.max_episode_seconds - 0.5 * self.dt
        for length in steps.tolist():
            survived = length * self.dt >= limit
            self.survival_window.append(survived)
            self.survived_in_window += int(survived)
            if len(self.survival_window) > window:
                self.survived_in_window -= int(self.survival_window.popleft())
        if len(self.survival_window) >= window:
            survival = self.survived_in_window / window
            start, full = c.push_curriculum_start_survival, c.push_curriculum_full_survival
            self.push_scale = min(max((survival - start) / (full - start), 0.0), 1.0)

    def latch_sensors(self) -> None:
        """Read the force-torque sensors (at force_torque_update_rate) and the foot contact forces."""
        if self.global_step % self.sensor_period_steps == 0:
            self.wrench = self.physics.get_wrenches()
        self.contact_force = self.physics.get_foot_contact_forces()

    def reset(self) -> torch.Tensor:
        """Restart every robot.

        Returns:
            Their first observations.
        """
        ids = torch.arange(self.num_envs, device=self.device)
        self.reset_robots(ids)
        self.physics.step1()
        state = self.observe_robot_state()
        self.update_heading(state)
        return self.get_robot_observation(state)

    def step(self, action: torch.Tensor) -> StepResult:
        """Apply actions for one physics step, then compute rewards, restart finished robots and push.

        Args:
            action: Actions in [-1, 1] (clipped), scaled by the joint torque limits.

        Returns:
            The step's observations, rewards and episode endings.
        """
        c = self.config
        action = torch.clamp(action, -1.0, 1.0)
        self.previous_action = self.action
        self.action = action
        self.torques = self.robot.joint_torque_limits * action
        self.physics.ctrl[:] = self.torques
        self.physics.step2()
        self.global_step += 1
        self.latch_sensors()
        self.physics.step1()
        self.steps += 1
        state = self.observe_robot_state()
        fallen = self.fallen(state)
        truncated = ~fallen & (self.sim_time() >= c.max_episode_seconds - 1e-6)
        if self.playback_only:
            reward = torch.zeros(self.num_envs, device=self.device)
            self.update_heading(state)
        else:
            reward, terms, diagnostics = self.compute_reward(state)
            heading_active, heading_error = self.update_heading(state)
            negative = (reward < 0) & ~self.evaluator
            self.negative_steps += negative.double().sum()
            if bool(negative.any()):
                self.worst_reward = torch.minimum(self.worst_reward, reward[negative].min().double())
            walking = diagnostics.walking
            self.turns[:, 0] += torch.where(walking, diagnostics.yaw_command * self.dt, torch.zeros_like(reward))
            self.turns[:, 1] += torch.where(walking, diagnostics.yaw_rate * self.dt, torch.zeros_like(reward))
            self.record_step_metrics(terms, diagnostics, heading_active, heading_error, reward)
        self.earlier_joint_velocities = self.previous_joint_velocities
        self.previous_joint_velocities = state.qd
        reward = reward - torch.where(fallen, self.reward_scale * c.fall_penalty, 0.0)
        self.episode_return += reward
        done = fallen | truncated
        next_obs = self.get_robot_observation(state)
        stepped = state.clone()
        ids = torch.nonzero(done).flatten()
        if ids.numel() > 0:
            self.record_finished_episodes(ids)
            self.reset_robots(ids)
        pushed = self.apply_pushes()
        if ids.numel() > 0 or pushed.numel() > 0:
            self.physics.step1()
            state = self.observe_robot_state()
            if ids.numel() > 0:
                self.update_heading(state, ids)
            obs = self.get_robot_observation(state)
        else:
            obs = next_obs
        return StepResult(obs=obs, next_obs=next_obs, stepped=stepped, reward=reward, fallen=fallen, done=done)

    def set_fixed_commands(self, forward: torch.Tensor, turn: torch.Tensor) -> None:
        """Give each robot a fixed command from its next reset on, as the test scripts do.

        Args:
            forward: Forward speeds (m/s).
            turn: Heading changes with heading_command (rad), else turn rates (rad/s).
        """
        self.fixed = {"forward": forward.to(self.device, torch.float32), "turn": turn.to(self.device, torch.float32)}

    def set_manual_command(self, forward: float, yaw: float) -> None:
        """Give every robot the same command now, as play's keys do; small commands count as standing.

        Args:
            forward: Forward speed (m/s).
            yaw: Turn rate (rad/s).
        """
        standing = bool(self.counts_as_standing(torch.tensor(forward), torch.tensor(yaw)))
        if standing:
            forward, yaw = 0.0, 0.0
        self.manual_command = (float(forward), float(yaw), standing)
        ids = torch.arange(self.num_envs, device=self.device)
        self.assign_commands(ids)

    def update_manual_rate(self, forward: float, yaw: float) -> None:
        """Change play's forward speed and turn rate in place, for driving patterns.

        The reference heading keeps its value and advances at the new rate (set_manual_command would restart it from the
        robot's heading).

        Args:
            forward: Forward speed (m/s).
            yaw: Turn rate (rad/s).
        """
        self.manual_command = (float(forward), float(yaw), False)
        self.forward[:] = float(forward)
        self.heading_rate[:] = float(yaw)
        if not self.config.heading_command:
            self.yaw_rate[:] = float(yaw)

    def mirror_matrices(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Build the matrices that turn an observation and an action into those of the mirrored robot.

        Returns:
            The observation matrix, the action matrix, and how far mirroring an observation twice is from the identity.

        Raises:
            RuntimeError: If mirroring twice does not restore the original.
        """
        r = self.robot
        assert r.mirror_symmetry is not None, "mirror_matrices() needs config.mirror_symmetry"
        mirror = r.mirror_symmetry
        n = self.obs_size
        state = torch.zeros(n, n, dtype=torch.float64)
        base_signs = [sign for signs in MIRROR_SIGNS_BEFORE_SENSORS.values() for sign in signs]
        for i, sign in enumerate(base_signs):
            state[i, i] = sign
        sensors = robot_module.FORCE_TORQUE_SENSORS
        wrenches = len(base_signs)
        for k, name in enumerate(sensors):
            partner = ("r_" if name.startswith("l_") else "l_") + name[2:]
            matrix = torch.tensor(mirror.force_matrices[name], dtype=torch.float64)
            to = wrenches + 6 * k
            source = wrenches + 6 * sensors.index(partner)
            state[to:to + 3, source:source + 3] = matrix
            state[to + 3:to + 6, source + 3:source + 6] = -matrix
        middle = wrenches + 6 * len(sensors)
        middle_signs = [sign for signs in MIRROR_SIGNS_AFTER_SENSORS.values() for sign in signs]
        for i, sign in enumerate(middle_signs):
            state[middle + i, middle + i] = sign
        joints = middle + len(middle_signs)
        ranges = r.joint_ranges.tolist()
        speeds = r.joint_speed_limits.tolist()
        torques = r.joint_torque_limits.tolist()
        action = torch.zeros(self.joint_count, self.joint_count, dtype=torch.float64)
        for j, (p, sign) in enumerate(zip(mirror.partners, mirror.signs, strict=True)):
            state[joints + 2 * p, joints + 2 * j] = sign * ranges[j] / ranges[p]
            state[joints + 2 * p + 1, joints + 2 * j + 1] = sign * speeds[j] / speeds[p]
            action[p, j] = sign * torques[j] / torques[p]
        state_error = (state @ state - torch.eye(n, dtype=torch.float64)).abs().max().item()
        action_error = (action @ action - torch.eye(self.joint_count, dtype=torch.float64)).abs().max().item()
        if state_error > 1e-3 or action_error > 1e-9:
            raise RuntimeError(
                f"mirror_symmetry: mirroring twice does not restore the original (observation error {state_error}, "
                f"action error {action_error})")
        return state, action, state_error

    def curriculum_state(self) -> dict[str, float]:
        """The curriculum state to save with a checkpoint.

        Returns:
            The push scale.
        """
        return {"push_scale": self.push_scale}

    def restore_curriculum(self, stored: dict[str, Any]) -> None:
        # Checkpoints from before 2026-11-18 also store "command_forward_range"; it is ignored.
        """Restore the curriculum state saved with a checkpoint.

        Args:
            stored: What curriculum_state returned.
        """
        if "push_scale" in stored and self.push_curriculum_active():
            self.push_scale = stored["push_scale"]
