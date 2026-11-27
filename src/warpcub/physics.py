"""MuJoCo Warp simulation of many robots on one GPU, with torch views of its arrays."""
import mujoco
import torch
import warp as wp
import mujoco_warp as mjw

from warpcub import robot as robot_module
from warpcub.config import Config
from warpcub.robot import Robot


# Torch views of MuJoCo Warp's GPU arrays: the same memory, not a copy, so writing them changes the simulation
#   qpos            [robots, 39]      root pose (7) + joint angles (32)
#   qvel            [robots, 38]      root velocity (6) + joint speeds (32)
#   ctrl            [robots, 32]      motor torques
#   xpos            [robots, 42, 3]   every body's position
#   xquat           [robots, 42, 4]   every body's orientation (w, x, y, z)
#   subtree_com     [robots, 42, 3]   centre of mass of each body plus everything below it
#   sensordata      [robots, 63]      all sensor readings: force-torque (36) + velocity (27)
#   cfrc_ext        [robots, 42, 6]   external force on each body (torque, force)
#   xfrc_applied    [robots, 42, 6]   force pushing on each body from outside (force, torque)
#   qacc_warmstart  [robots, 38]      the contact solver's starting guess
#   site_xpos       [robots, 6, 3]    every site's position (the force-torque sensor mounts)
#   site_xmat       [robots, 6, 3, 3] every site's orientation
class Physics:
    """Simulates num_envs copies of the robot with MuJoCo Warp, replaying each step as recorded CUDA graphs.

    The array attributes listed above the class are torch views of MuJoCo Warp's GPU memory.
    """
    def __init__(self, robot: Robot, config: Config, num_envs: int, device: torch.device | str) -> None:
        """Copy the robot onto the GPU for every simulated robot and record the physics step.

        Every robot starts in the reference pose at its standing height.

        Args:
            robot: The robot model and its constants.
            config: The settings; uses nconmax_per_env and njmax_per_env.
            num_envs: How many robots to simulate.
            device: The GPU to run on.
        """
        self.robot = robot
        self.model = robot.model
        self.device = torch.device(device)
        self.dt = float(self.model.opt.timestep)
        wp.init()
        self.wp_device = wp.device_from_torch(self.device)
        host = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, host, self.model.key(robot_module.REFERENCE_POSE).id)
        host.qpos[0:7] = (0.0, 0.0, robot.reference_pose_root_height, 1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, host)
        with wp.ScopedDevice(self.wp_device):
            self.mw = mjw.put_model(self.model)
            self.dw = mjw.put_data(
                self.model, host, nworld=num_envs, nconmax=int(config.nconmax_per_env),
                njmax=int(config.njmax_per_env))
        self.qpos: torch.Tensor = wp.to_torch(self.dw.qpos)
        self.qvel: torch.Tensor = wp.to_torch(self.dw.qvel)
        self.ctrl: torch.Tensor = wp.to_torch(self.dw.ctrl)
        self.xpos: torch.Tensor = wp.to_torch(self.dw.xpos)
        self.xquat: torch.Tensor = wp.to_torch(self.dw.xquat)
        self.subtree_com: torch.Tensor = wp.to_torch(self.dw.subtree_com)
        self.sensordata: torch.Tensor = wp.to_torch(self.dw.sensordata)
        self.cfrc_ext: torch.Tensor = wp.to_torch(self.dw.cfrc_ext)
        self.xfrc_applied: torch.Tensor = wp.to_torch(self.dw.xfrc_applied)
        self.qacc_warmstart: torch.Tensor = wp.to_torch(self.dw.qacc_warmstart)
        self.site_xpos: torch.Tensor = wp.to_torch(self.dw.site_xpos)
        self.site_xmat: torch.Tensor = wp.to_torch(self.dw.site_xmat)
        # Torch and Warp share one GPU stream, so their GPU work runs in the order the code gives it
        self.torch_stream = torch.cuda.Stream(self.device)
        self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))  # e.g. the robot's tensors, made before
        torch.cuda.set_stream(self.torch_stream)
        self.stream = wp.stream_from_torch(self.torch_stream)
        # Record the physics step once, so step1() and step2() can replay it
        self.capture()

    def capture(self) -> None:
        """Record the physics step once as two CUDA graphs, one per half (see step1 and step2).

        One real step runs first, so Warp compiles its kernels and allocates memory before recording.
        """
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(self.stream):
            mjw.step1(self.mw, self.dw)
            mjw.step2(self.mw, self.dw)
            with wp.ScopedCapture(stream=self.stream) as first:
                mjw.step1(self.mw, self.dw)
            with wp.ScopedCapture(stream=self.stream) as second:
                mjw.step2(self.mw, self.dw)
        self.graph1 = first.graph
        self.graph2 = second.graph

    def step1(self) -> None:
        """Replay the first half of a step: kinematics, contacts and the position and velocity sensors."""
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph1)

    def step2(self) -> None:
        """Replay the second half: apply ctrl, solve contact forces (filling the force-torque sensors), advance time."""
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph2)

    def get_joint_positions(self) -> torch.Tensor:
        """Joint angles of every robot.

        Returns:
            The angles (rad), [robots, joints].
        """
        return self.qpos[:, self.robot.q_indices]

    def get_joint_velocities(self) -> torch.Tensor:
        """Joint speeds of every robot.

        Returns:
            The speeds (rad/s), [robots, joints].
        """
        return self.qvel[:, self.robot.q_dot_indices]

    def get_wrenches(self) -> torch.Tensor:
        """Force-torque sensor readings, with the sign-flipped sensors corrected.

        Returns:
            Each sensor's force and torque in its own frame, [robots, sensors, 6] as (fx, fy, fz, tx, ty, tz).
        """
        signs = self.robot.force_torque_sensor_signs.unsqueeze(1)
        force = self.sensordata[:, self.robot.force_sensor_indices] * signs
        torque = self.sensordata[:, self.robot.torque_sensor_indices] * signs
        return torch.cat((force, torque), dim=-1)

    def get_foot_contact_forces(self) -> torch.Tensor:
        """Vertical contact force on each foot pad.

        Returns:
            The forces' sizes (N), [robots, foot pads].
        """
        return self.cfrc_ext[:, self.robot.foot_pad_body_ids, 5].abs()
