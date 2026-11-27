"""Play a checkpoint as one robot in the MuJoCo viewer, with keys, driving patterns, pushes, plots, trails and video."""
import argparse
import math
import queue
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt
import torch
from warpcub import rotations as rot
from warpcub.checkpoint import build_env, recorded_config
from warpcub.config import Config
from warpcub.env import Env, RobotState, StepResult
from warpcub.fast_sac import FastSac
from warpcub.robot import FORCE_TORQUE_SENSORS, MODELS

Array = npt.NDArray[Any]
OverlayText = tuple[mujoco.mjtFontScale, mujoco.mjtGridPos, str, str | None]
SensorPart = tuple[str, int, list[int], list[Array]]

KEYS = {
    265: ("forward", 0.05), 264: ("forward", -0.05), 263: ("turn", 0.05), 262: ("turn", -0.05),
    32: ("stand", 0.0),
}
# The MuJoCo viewer already uses every letter, 0-5 (geom groups; 1 hides the robot), Space, + -, the arrows,
# Tab, [ ], Esc, Page Up and F1-F5, so play uses 6-9 and F6-F8.
PLOT_KEY = 295  # F6
PLOT_SECONDS = 5.0  # 5 s at 5 ms = 1,000 points, within MuJoCo's 1,001-point figure limit, so every step is plotted
TRAIL_REDRAW_SECONDS = 0.5  # rebuilding 120 s of trails takes about 10 ms, so not every sample
MAX_STEPS_PER_FRAME = 20  # 0.1 s of physics; further behind (e.g. while the window is dragged) drops the backlog
PLOTS = [
    ("hip pitch torque (Nm)", ["l_hip_pitch", "r_hip_pitch"]),
    ("hip roll torque (Nm)", ["l_hip_roll", "r_hip_roll"]),
    ("hip yaw torque (Nm)", ["l_hip_yaw", "r_hip_yaw"]),
    ("knee torque (Nm)", ["l_knee", "r_knee"]),
    ("ankle pitch torque (Nm)", ["l_ankle_pitch", "r_ankle_pitch"]),
    ("ankle roll torque (Nm)", ["l_ankle_roll", "r_ankle_roll"]),
    ("torso torque (Nm)", ["torso_roll", "torso_pitch", "torso_yaw"]),
    ("lateral error (cm)", ["lateral_error"]),
    ("longitudinal error (cm)", ["longitudinal_error"]),
    ("heading error (deg)", ["heading_error"]),
]
EXTRA_SERIES = ["lateral_error", "longitudinal_error", "heading_error"]
# Force-torque sensor plots (second plot set, F6): size of each sensor's force and torque, N and Nm.
SENSOR_SERIES = [f"{name}_{kind}" for name in FORCE_TORQUE_SENSORS for kind in ("force", "torque")]
SENSOR_PLOTS = [
    ("foot forces (N)", ["l_foot_front_ft_sensor_force", "l_foot_rear_ft_sensor_force",
                         "r_foot_front_ft_sensor_force", "r_foot_rear_ft_sensor_force"]),
    ("foot torques (Nm)", ["l_foot_front_ft_sensor_torque", "l_foot_rear_ft_sensor_torque",
                           "r_foot_front_ft_sensor_torque", "r_foot_rear_ft_sensor_torque"]),
    ("leg forces (N)", ["l_leg_ft_sensor_force", "r_leg_ft_sensor_force"]),
    ("leg torques (Nm)", ["l_leg_ft_sensor_torque", "r_leg_ft_sensor_torque"]),
]
SENSOR_LINES = {"l_foot_front": ("L front", (0.4, 0.6, 1.0)), "l_foot_rear": ("L rear", (0.45, 0.9, 0.95)),
                "r_foot_front": ("R front", (0.95, 0.35, 0.35)), "r_foot_rear": ("R rear", (0.95, 0.7, 0.3)),
                "l_leg": ("L leg", (0.4, 0.6, 1.0)), "r_leg": ("R leg", (0.95, 0.35, 0.35))}
# Sensor display on the robot: each sensor's mesh turns red with its force and a blue curved arrow at the sensor shows
# its torque, both scaled like the actor's inputs (each axis divided by its range, the largest axis used, 1 = clipped).
SENSOR_RED = np.array([0.85, 0.12, 0.1])
SENSOR_DISPLAY_GAMMA = 0.5  # square root: one foot's body weight (0.2 of the 2521 N range) shows as 45 % red
SENSOR_TORQUE_RGBA = (0.15, 0.35, 0.9, 1.0)
# m, from a small torque to the full range; the legs' arrows are larger, as the top-of-leg mesh is thick
SENSOR_ARC_RADIUS = {"leg": (0.043, 0.083), "foot": (0.017, 0.05)}
# The sensors sit inside their meshes, so each ring is drawn this far out along its torque axis (on the side away from
# the robot's centre), on a thin blue axle from the sensor, where it is not hidden.
SENSOR_ARROW_OFFSET = {"leg": 0.12, "foot": 0.06}
# Arrow size uses one display scale for every sensor, so the same torque draws the same arrow on a leg or a foot:
# the legs' actor range (1368 Nm) is so wide that walking (30-60 Nm) would barely change the arrow. Square root
# again: a leg's typical 34 Nm draws a mid-sized arrow. Torques below SENSOR_TORQUE_MIN of it draw no arrow.
SENSOR_TORQUE_DISPLAY = 150.0  # Nm, about the largest seen (170 Nm in a hard shove)
SENSOR_TORQUE_MIN = 0.02  # 3 Nm
PLOT_WIDTH_FRACTION = 0.32
PLOT_BOTTOM_MARGIN = 0.08
TICK_LABEL_ROWS = 0.4
LABEL_RGB = (0.95, 0.95, 0.95)
SIDE_COLORS = {"l": (0.4, 0.6, 1.0), "r": (0.95, 0.35, 0.35)}
TORSO_COLORS = [(0.95, 0.8, 0.2), (0.35, 0.85, 0.35), (0.85, 0.45, 0.95)]
ERROR_COLORS = {"lateral_error": (0.95, 0.95, 0.95), "longitudinal_error": (0.95, 0.6, 0.2),
                "heading_error": (0.3, 0.9, 0.9)}
TRAIL_KEY = 296  # F7
PATTERNS = {54: "spiral", 55: "sinusoid", 56: "figure of 8"}  # keys 6, 7, 8
PUSH_DEMO_KEY = 57  # 9: random pushes and twists every DEMO_PUSH_INTERVAL on top of whatever is running
SENSOR_KEY = 53  # 5: force-torque sensor display on/off (the viewer's geom group 5 is empty in this model)
PATTERN_SPEED = 0.3  # m/s, the top of the trained 0 to 0.3
SINE_PERIOD = 22.5  # s; the heading swings +-60 deg, a wave about 2 m wide and 5 m long at 0.3 m/s (peak 0.29 rad/s)
SINE_HEADING = math.radians(60.0)
FIGURE8_RATE = 0.3  # rad/s, the trained maximum: 1 m circles at 0.3 m/s, 42 s per figure of 8
SPIRAL_START_RADIUS = 0.3  # m; starts slow (0.09 m/s at 0.3 rad/s), reaches 0.3 m/s at a 1 m radius
SPIRAL_GROWTH = 0.8  # m of radius added per turn; endless: radius ~ sqrt(time), about 7 m after 10 min
SPIRAL_RATE = 0.3  # rad/s, the trained maximum turn rate
DEMO_PUSH_INTERVAL = 3.0  # s between the push demo's random pushes
# Pushes (F8, and every DEMO_PUSH_INTERVAL while key 9's random pushes are on): a random body gets either a horizontal
# force or a twist about a random axis, held for PUSH_SECONDS, at a random strength in the range below.
PUSH_FORCE_RANGE = (100.0, 500.0)  # N
TWIST_TORQUE_RANGE = (50.0, 150.0)  # Nm; walking at 0.3 m/s the robot falls from about 3 in 20 (100-300 Nm: 16 in 20)
PUSH_SECONDS = 0.1
PUSH_ARROW_SECONDS = 1.0  # the arrow stays this long after the push ends
FORCE_ARROW_M_PER_N = 0.002  # 500 N draws a 1 m arrow
TWIST_ARC_RADIUS = (0.12, 0.3)  # m: a twist is drawn as a curved arrow around its axis, weakest small, strongest large
PUSH_RGBA = (0.85, 0.12, 0.1, 1.0)  # red, for pushes and twists
PUSH_KEY = 297  # F8
PULL_LABEL_LIFT = np.array([0.0, 0.0, 0.08])
TRAIL_SECONDS = 120.0  # long enough to keep almost two figure-of-8 loops on screen
TRAIL_SAMPLE_SECONDS = 0.2  # 6 cm segments at 0.3 m/s
TRAIL_LINE_PIXELS = 5.0  # trails are drawn as solid lines: capsules made rendering slow down as the trails grew
TRAIL_RGB = (0.45, 0.30, 0.18)  # muted orange once lit (the scene lights brighten colours a lot)
REFERENCE_RGB = (0.21, 0.35, 0.24)  # muted green once lit


class KeyHelp(NamedTuple):
    """One key of the viewer.

    Attributes:
        key: The key's name.
        on_screen: Its text in the viewer's key list.
        in_help: Its text in --help.
    """
    key: str
    on_screen: str
    in_help: str


KEY_HELP = [
    KeyHelp("up/down", "forward +-0.05", "forward speed"),
    KeyHelp("left/right", "turn +-0.05", "turn rate"),
    KeyHelp("space", "stand", "stand"),
    KeyHelp("5", "sensors on/off", "force-torque sensor display on or off (red part for force, blue arrow for torque)"),
    KeyHelp("6", "spiral", "walk an endless outward spiral from a 0.3 m radius"),
    KeyHelp("7", "sinusoid", "walk a sinusoid"),
    KeyHelp("8", "figure of 8", "walk a figure of 8"),
    KeyHelp("9", "random pushes on/off", "random pushes or twists every 3 s on or off, on top of any pattern"),
    KeyHelp("F6", "plots: torques (blue left, red right, torso yellow roll, green pitch, purple yaw) / sensors / off",
            "cycle the plots: joint torques and reference errors, force-torque sensors, off"),
    KeyHelp("F7", "trails", "show or hide the pelvis and reference trails"),
    KeyHelp("F8", "push/twist",
            "push or twist a random body once (100-500 N or 50-150 Nm for 0.1 s, shown as an arrow)"),
]
KEYS_ON_SCREEN = "\n".join(
    "   ".join(f"{k.key} {k.on_screen}" for k in KEY_HELP if k.key.startswith("F") == function_keys)
    for function_keys in (False, True))


def pattern_command(name: str, seconds: float) -> tuple[float, float]:
    """Forward speed and turn rate of a driving pattern, `seconds` after it started.

    Args:
        name: "spiral", "sinusoid" or "figure of 8".
        seconds: Time since the pattern started (s).

    Returns:
        The forward speed (m/s) and turn rate (rad/s).

    Raises:
        ValueError: For an unknown pattern.
    """
    if name == "sinusoid":
        turn = 2.0 * math.pi / SINE_PERIOD * SINE_HEADING * math.cos(2.0 * math.pi * seconds / SINE_PERIOD)
        return PATTERN_SPEED, turn
    if name == "spiral":
        # Outward spiral whose radius grows SPIRAL_GROWTH per turn: dR/dt = growth * speed / (2 pi R). Inside
        # speed / rate it turns at the maximum rate and the speed grows with the radius; outside it keeps full speed.
        growth = SPIRAL_GROWTH / (2.0 * math.pi)
        corner = PATTERN_SPEED / SPIRAL_RATE
        tight = max(corner - SPIRAL_START_RADIUS, 0.0) / (growth * SPIRAL_RATE)
        if seconds < tight:
            radius = SPIRAL_START_RADIUS + growth * SPIRAL_RATE * seconds
            return SPIRAL_RATE * radius, SPIRAL_RATE
        radius = math.sqrt(max(corner, SPIRAL_START_RADIUS) ** 2 + 2.0 * growth * PATTERN_SPEED * (seconds - tight))
        return PATTERN_SPEED, PATTERN_SPEED / radius
    if name == "figure of 8":
        circle = 2.0 * math.pi / FIGURE8_RATE
        return PATTERN_SPEED, FIGURE8_RATE if seconds % (2.0 * circle) < circle else -FIGURE8_RATE
    raise ValueError(f"unknown driving pattern {name!r}")


@dataclass
class Push:
    """A push or twist on one body.

    Attributes:
        body: MuJoCo id of the pushed body.
        wrench: The applied force and torque, (fx, fy, fz, tx, ty, tz), as MuJoCo's xfrc_applied lays them out.
        kind: "force" or "twist".
        size: Its strength (N for a force, Nm for a twist).
    """
    body: int
    wrench: np.ndarray
    kind: str
    size: float


def random_push(model: mujoco.MjModel, rng: np.random.Generator) -> Push:
    """A random body, and a wrench for it: a horizontal force (N) or a twist about a random axis (Nm).

    Args:
        model: The viewer's MuJoCo model.
        rng: The random number generator.

    Returns:
        The push.
    """
    body = int(rng.integers(1, model.nbody))
    wrench = np.zeros(6)
    if rng.random() < 0.5:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        size = rng.uniform(*PUSH_FORCE_RANGE)
        wrench[:3] = size * np.array([math.cos(angle), math.sin(angle), 0.0])
        kind = "force"
    else:
        axis = rng.normal(size=3)
        size = rng.uniform(*TWIST_TORQUE_RANGE)
        wrench[3:] = size * axis / np.linalg.norm(axis)
        kind = "twist"
    return Push(body, wrench, kind, size)


def add_marker(scene: mujoco.MjvScene, kind: mujoco.mjtGeom, width: float, start: npt.ArrayLike, end: npt.ArrayLike,
               rgba: npt.ArrayLike, label: str = "") -> mujoco.MjvGeom | None:
    """Add a marker between two points to a scene.

    Args:
        scene: The scene to draw into.
        kind: The geom type, e.g. a capsule, arrow or line.
        width: Its width (m, or pixels for lines).
        start: Where it starts.
        end: Where it ends.
        rgba: Its colour.
        label: Text shown next to it.

    Returns:
        The geom, or None if the scene is full.
    """
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(geom, kind, width, start, end)
    geom.label = label
    scene.ngeom += 1
    return geom


def add_label(scene: mujoco.MjvScene, position: npt.ArrayLike, text: str) -> None:
    """Add a text label at a point, drawn on an invisible sphere.

    Args:
        scene: The scene to draw into.
        position: Where the label goes.
        text: The label.
    """
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.001, 0.0, 0.0]), position, np.eye(3).flatten(),
                        np.zeros(4, np.float32))
    geom.label = text
    scene.ngeom += 1


def draw_push_arrow(scene: mujoco.MjvScene, data: mujoco.MjData, model: mujoco.MjModel, push: Push | None) -> None:
    """Red marker on the pushed body.

    A straight arrow along a force (N), or a curved arrow turning around a twist's axis in the twist's direction (Nm,
    right-hand rule); size in proportion to the strength.

    Args:
        scene: The scene to draw into.
        data: The viewer's MuJoCo data.
        model: The viewer's MuJoCo model.
        push: The push to show, or None.
    """
    if push is None:
        return
    centre = data.xipos[push.body].copy()
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, push.body)
    if push.kind == "force":
        add_marker(scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, centre, centre + push.wrench[:3] * FORCE_ARROW_M_PER_N,
                   PUSH_RGBA, f"{name} {push.size:.0f} N")
        return
    low, high = TWIST_TORQUE_RANGE
    strength = (push.size - low) / max(high - low, 1e-9)
    radius = TWIST_ARC_RADIUS[0] + (TWIST_ARC_RADIUS[1] - TWIST_ARC_RADIUS[0]) * strength
    draw_curved_arrow(scene, centre, push.wrench[3:], radius, PUSH_RGBA, f"{name} {push.size:.0f} Nm")


class Trail:
    """A path drawn behind the robot, sampled every TRAIL_SAMPLE_SECONDS and kept for TRAIL_SECONDS."""
    def __init__(self, dt: float, rgb: tuple[float, float, float]) -> None:
        """Start an empty trail.

        Args:
            dt: Physics timestep (s).
            rgb: Its colour.
        """
        self.every = max(1, int(round(TRAIL_SAMPLE_SECONDS / dt)))
        self.points: deque[Array | None] = deque(maxlen=int(round(TRAIL_SECONDS / TRAIL_SAMPLE_SECONDS)) + 1)
        self.rgb = rgb
        self.steps = 0
        self.changed = False

    def add(self, position: npt.ArrayLike) -> None:
        """Add the position of this physics step, keeping one point every TRAIL_SAMPLE_SECONDS.

        Args:
            position: The point to add.
        """
        if self.steps % self.every == 0:
            self.points.append(np.array(position, dtype=np.float64))
            self.changed = True
        self.steps += 1

    def break_line(self) -> None:
        """End the current line, so the next point starts a new one."""
        if self.points and self.points[-1] is not None:
            self.points.append(None)

    def clear(self) -> None:
        """Remove every point."""
        self.points.clear()
        self.steps = 0
        self.changed = True


class ReferencePath:
    """Pelvis path of a robot that follows the command perfectly, from the pose where the command started."""

    def __init__(self, env: Env) -> None:
        """Start at the origin.

        Args:
            env: The environment, whose command the path follows.
        """
        self.env = env
        self.position = np.zeros(2)
        self.yaw = 0.0

    def anchor(self, position: Array, yaw: float) -> Array:
        """Start the path at the robot's current pose.

        Args:
            position: The pelvis position.
            yaw: The pelvis heading (rad).

        Returns:
            The path's first point.
        """
        self.position = np.array(position[:2], dtype=np.float64)
        self.yaw = yaw
        return self.point()

    def advance(self) -> Array:
        """Move one physics step along the commanded path.

        Returns:
            The new point.
        """
        env = self.env
        if bool(env.heading_active[0]) and bool(env.heading_set[0]):
            self.yaw = float(env.heading_reference[0])
        else:
            self.yaw += float(env.yaw_rate[0]) * env.dt
        self.position += float(env.forward[0]) * env.dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return self.point()

    def point(self) -> Array:
        """The current point, at the reference-pose root height.

        Returns:
            The point (x, y, z).
        """
        return np.array([self.position[0], self.position[1], self.env.robot.reference_pose_root_height])


def draw_trails(scene: mujoco.MjvScene, trails: list[tuple[Trail, bool]]) -> None:
    """Draw the visible trails into the scene as lines, replacing what it held.

    Args:
        scene: The scene to draw into.
        trails: Each trail and whether it is shown.
    """
    scene.ngeom = 0
    for trail, visible in trails:
        points = list(trail.points) if visible else []
        for k in range(1, len(points)):
            start, end = points[k - 1], points[k]
            if start is None or end is None:
                continue
            geom = add_marker(scene, mujoco.mjtGeom.mjGEOM_LINE, TRAIL_LINE_PIXELS, start, end, (*trail.rgb, 1.0))
            if geom is not None:
                geom.specular = 0.0  # no shiny highlight, so the colour stays even
        trail.changed = False


def axis_limit(peak: float) -> float:
    """Smallest axis limit of 1, 2, 3 or 4 x 10^n that covers the peak (at least 1).

    MuJoCo widens any other limit to the next of these when it draws a figure, so asking for it directly keeps the axis
    as tight as MuJoCo allows.

    Args:
        peak: The largest value to show.

    Returns:
        The axis limit.
    """
    scale = 10.0 ** math.floor(math.log10(max(peak, 1.0)))
    return next(m * scale for m in (1, 2, 3, 4, 10) if m * scale >= peak)


def line_style(name: str, line: int) -> tuple[str, tuple[float, float, float]]:
    """Legend name and colour of a plotted series.

    Args:
        name: The series' name.
        line: Its position in its panel.

    Returns:
        The legend name (often empty) and the colour.
    """
    for prefix, (label, rgb) in SENSOR_LINES.items():
        if name.startswith(prefix + "_ft_sensor"):
            return label, rgb
    if name in EXTRA_SERIES:
        return "", ERROR_COLORS[name]
    side = name.partition("_")[0]
    if side in SIDE_COLORS:
        return "", SIDE_COLORS[side]
    return "", TORSO_COLORS[line % len(TORSO_COLORS)]


class LivePlots:
    """Rolling plots of the last PLOT_SECONDS.

    Each panel is (label, series, axis): axis is a fixed +- limit in the panel's unit, "auto" for a +- range that fits
    the data, or "positive" for 0 up to the data's peak.
    """

    def __init__(self, panels: list[tuple[str, list[str], float | str]], series: list[str], dt: float,
                 yformat: str = "%+.0f") -> None:
        """Set up one MuJoCo figure per panel.

        Args:
            panels: The panels, as (label, series names, axis).
            series: Names of the values add receives, in order.
            dt: Physics timestep (s).
            yformat: Format of the axis numbers.
        """
        self.dt = dt
        self.every = max(1, math.ceil(PLOT_SECONDS / dt / (mujoco.mjMAXLINEPNT - 1)))
        length = int(round(PLOT_SECONDS / (dt * self.every))) + 1
        self.times: deque[float] = deque(maxlen=length)
        self.values: deque[Array] = deque(maxlen=length)
        self.steps = 0
        self.placed: list[tuple[mujoco.MjrRect, mujoco.MjvFigure]] = []
        self.placed_steps = -1
        self.viewport: tuple[int, int, int, int] | None = None
        self.groups: list[tuple[mujoco.MjvFigure, list[int], int, float | str]] = []
        for row, (label, names, axis) in enumerate(panels):
            figure = mujoco.MjvFigure()
            mujoco.mjv_defaultFigure(figure)
            figure.flg_legend = 1
            figure.flg_extend = 0
            figure.yformat = yformat
            figure.gridsize[0] = int(PLOT_SECONDS) // 2 + 1
            figure.gridsize[1] = 3
            figure.flg_ticklabel[0] = int(row == len(panels) - 1)
            figure.figurergba[3] = 0.5
            for line, name in enumerate(names):
                figure.linename[line], figure.linergb[line] = line_style(name, line)
            figure.linename[len(names)] = label
            figure.linergb[len(names)] = LABEL_RGB
            self.groups.append((figure, [series.index(n) for n in names], row, axis))

    def add(self, time: float, values: npt.ArrayLike) -> None:
        """Add the values of one physics step, keeping one sample every few steps within MuJoCo's point limit.

        Args:
            time: Simulation time (s).
            values: One value per series.
        """
        if self.steps % self.every == 0:
            self.times.append(time)
            self.values.append(np.asarray(values, dtype=np.float64))
        self.steps += 1

    def figures(self, viewport: mujoco.MjrRect) -> list[tuple[mujoco.MjrRect, mujoco.MjvFigure]]:
        """Lay the figures out at the right of the viewport; reused until a new sample arrives or the viewport changes.

        Args:
            viewport: The viewer's viewport.

        Returns:
            Each figure with the rectangle it is drawn in.
        """
        size = (viewport.left, viewport.bottom, viewport.width, viewport.height)
        if self.placed and size == self.viewport and self.steps == self.placed_steps:
            return self.placed
        self.placed_steps = self.steps
        self.viewport = size
        times = np.array(self.times)
        values = np.array(self.values)
        count = len(times)
        bottom = int(viewport.height * PLOT_BOTTOM_MARGIN)
        width = int(viewport.width * PLOT_WIDTH_FRACTION)
        unit = (viewport.height - bottom) / (len(self.groups) + TICK_LABEL_ROWS)
        top = viewport.bottom + viewport.height
        self.placed = []
        for figure, ids, row, axis in self.groups:
            last = row == len(self.groups) - 1
            height = int(unit * (1.0 + TICK_LABEL_ROWS)) if last else int(unit)
            lower = viewport.bottom + bottom if last else int(top - (row + 1) * unit)
            for line, j in enumerate(ids):
                figure.linepnt[line] = count
                figure.linedata[line, 0:2 * count:2] = times
                figure.linedata[line, 1:2 * count:2] = values[:, j]
            if isinstance(axis, str):
                limit = axis_limit(float(np.abs(values[:, ids]).max()))
                figure.range[1] = (0.0, limit) if axis == "positive" else (-limit, limit)
            else:
                figure.range[1] = (-axis, axis)
            figure.range[0] = (times[0], max(times[-1], times[0] + self.dt))
            rect = mujoco.MjrRect(viewport.left + viewport.width - width, lower, width, height)
            self.placed.append((rect, figure))
        return self.placed


def torque_plots(joint_names: list[str], torque_limits: torch.Tensor, dt: float) -> LivePlots:
    """Plots of the joint torques and the reference errors.

    Joint torques on one fixed scale (the largest torque limit among the plotted joints, so plot heights compare
    directly in Nm and nothing is cut off) and the reference errors on their own scales.

    Args:
        joint_names: The robot's joint names.
        torque_limits: Their torque limits (Nm).
        dt: Physics timestep (s).

    Returns:
        The plots.
    """
    plotted = {n for _, names in PLOTS for n in names if n not in EXTRA_SERIES}
    limit = axis_limit(max(float(torque_limits[joint_names.index(n)]) for n in plotted))
    panels = [(label, names, "auto" if names[0] in EXTRA_SERIES else limit) for label, names in PLOTS]
    return LivePlots(panels, list(joint_names) + EXTRA_SERIES, dt)


def sensor_values(wrench: Array) -> Array:
    """Size of each sensor's force and torque, in SENSOR_SERIES order.

    Args:
        wrench: The force-torque readings, [sensors, 6].

    Returns:
        The sizes, two per sensor.
    """
    return np.stack((np.linalg.norm(wrench[:, :3], axis=1), np.linalg.norm(wrench[:, 3:], axis=1)), 1).reshape(-1)


def sensor_parts(model: mujoco.MjModel) -> list[SensorPart]:
    """For each force-torque sensor: its site and the visual meshes of the body it sits on.

    Args:
        model: The viewer's MuJoCo model.

    Returns:
        Each sensor's name, site id, mesh geom ids and the meshes' original colours.
    """
    parts = []
    for name in FORCE_TORQUE_SENSORS:
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        body = model.site_bodyid[site]
        meshes = [int(g) for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_group[g] == 1]
        base = [model.mat_rgba[model.geom_matid[g]].copy() if model.geom_matid[g] >= 0 else model.geom_rgba[g].copy()
                for g in meshes]
        parts.append((name, site, meshes, base))
    return parts


def draw_curved_arrow(scene: mujoco.MjvScene, centre: Array, axis: Array, radius: float, rgba: npt.ArrayLike,
                      label: str = "") -> None:
    """Arc of 3/4 turn around `axis` with an arrowhead, turning in the right-hand direction of `axis`.

    Args:
        scene: The scene to draw into.
        centre: The arc's centre.
        axis: The axis it turns around.
        radius: The arc's radius (m).
        rgba: Its colour.
        label: Text shown at the arrowhead.
    """
    axis = axis / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0.0, 1.5 * math.pi, 19)
    points = [centre + radius * (u * math.cos(a) + v * math.sin(a)) for a in angles]
    width = max(0.004, 0.06 * radius)
    for start, end in zip(points[:-1], points[1:]):
        add_marker(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, width, start, end, rgba)
    tangent = -u * math.sin(angles[-1]) + v * math.cos(angles[-1])
    add_marker(scene, mujoco.mjtGeom.mjGEOM_ARROW, 2.5 * width, points[-1], points[-1] + 0.35 * radius * tangent, rgba,
               label)


def show_sensors(scene: mujoco.MjvScene, model: mujoco.MjModel, data: mujoco.MjData, parts: list[SensorPart],
                 wrench: Array, force_range: float, torque_ranges: Array) -> None:
    """Show each force-torque sensor's reading on the robot.

    Tint each sensor's mesh red with its force and draw a blue curved arrow for its torque, scaled like the actor's
    inputs. Above the actor's range (its input is clipped at 1) a label gives the actual value.

    Args:
        scene: The scene to draw into.
        model: The viewer's MuJoCo model, whose mesh colours are changed.
        data: The viewer's MuJoCo data.
        parts: The sensors' sites and meshes, from sensor_parts.
        wrench: The force-torque readings, [sensors, 6].
        force_range: The actor's force range (N).
        torque_ranges: The actor's torque range per sensor (Nm).
    """
    for i, (name, site, meshes, base) in enumerate(parts):
        force, torque = wrench[i, :3], wrench[i, 3:]
        force_level = float(np.abs(force).max()) / force_range
        torque_level = float(np.abs(torque).max()) / float(torque_ranges[i])
        red = min(force_level, 1.0) ** SENSOR_DISPLAY_GAMMA
        for g, rgba in zip(meshes, base):
            model.geom_rgba[g, :3] = (1.0 - red) * rgba[:3] + red * SENSOR_RED
            model.geom_rgba[g, 3] = rgba[3]
        short = name.replace("_ft_sensor", "")
        rotation = data.site_xmat[site].reshape(3, 3)
        if force_level > 1.0:
            add_label(scene, data.site_xpos[site] + np.array([0.0, 0.0, 0.08]),
                      f"{short} {np.linalg.norm(force):.0f} N (beyond {force_range:.0f} N)")
        display_level = float(np.abs(torque).max()) / SENSOR_TORQUE_DISPLAY
        if display_level >= SENSOR_TORQUE_MIN:
            level = min(display_level, 1.0) ** SENSOR_DISPLAY_GAMMA
            part = "foot" if "foot" in name else "leg"
            smallest, largest = SENSOR_ARC_RADIUS[part]
            radius = smallest + (largest - smallest) * level
            label = (f"{short} {np.linalg.norm(torque):.0f} Nm (beyond {float(torque_ranges[i]):.0f} Nm)"
                     if torque_level > 1.0 else "")
            axis = rotation @ torque
            axis /= np.linalg.norm(axis)
            start = data.site_xpos[site].copy()
            # Either side of the sensor along the axis shows the same torque (the turning direction comes from the
            # axis), so use the side farther from the robot's centre, where the body does not hide it.
            sides = [start + SENSOR_ARROW_OFFSET[part] * axis, start - SENSOR_ARROW_OFFSET[part] * axis]
            middle = data.xipos[1]
            centre = max(sides, key=lambda point: np.linalg.norm(point[:2] - middle[:2]))
            add_marker(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.003, start, centre, SENSOR_TORQUE_RGBA)
            draw_curved_arrow(scene, centre, axis, radius, SENSOR_TORQUE_RGBA, label)

def reference_error(position: npt.ArrayLike, yaw: float, reference: ReferencePath) -> tuple[float, float, float, float]:
    """Pelvis error against the reference point at the same time.

    Distance, lateral (+ left of the reference path), longitudinal (+ ahead of the reference point), all in m, and
    heading (+ turned further left) in degrees.

    Args:
        position: The pelvis position.
        yaw: The pelvis heading (rad).
        reference: The reference path.

    Returns:
        The distance, lateral and longitudinal errors (m) and the heading error (degrees).
    """
    offset = np.asarray(position, dtype=np.float64) - reference.point()
    longitudinal = offset[0] * math.cos(reference.yaw) + offset[1] * math.sin(reference.yaw)
    lateral = -offset[0] * math.sin(reference.yaw) + offset[1] * math.cos(reference.yaw)
    heading = math.degrees(math.atan2(math.sin(yaw - reference.yaw), math.cos(yaw - reference.yaw)))
    return float(np.linalg.norm(offset)), float(lateral), float(longitudinal), heading


def reference_offset(position: npt.ArrayLike, yaw: float, reference: ReferencePath | None) -> str:
    """The position and heading error as two lines of overlay text.

    Args:
        position: The pelvis position.
        yaw: The pelvis heading (rad).
        reference: The reference path, or None.

    Returns:
        The two lines, or dashes without a reference path.
    """
    if reference is None:
        return "-\n-"
    distance, lateral, longitudinal, heading = reference_error(position, yaw, reference)
    return (f"{100.0 * distance:.1f} cm (lateral {100.0 * lateral:+.1f}, longitudinal {100.0 * longitudinal:+.1f})\n"
            f"{heading:+.1f} deg")


def mouse_push(model: mujoco.MjModel, data: mujoco.MjData,
               viewer: mujoco.viewer.Handle) -> tuple[Array, int, Array | None, bool]:
    """Force and torque of the viewer's Ctrl + drag on the selected body, in the simulation's applied-force layout.

    Args:
        model: The viewer's MuJoCo model.
        data: The viewer's MuJoCo data, whose xfrc_applied is overwritten.
        viewer: The viewer.

    Returns:
        The applied forces of every body, the pulled body (0 if none), where to put its label, and whether it is a
        twist.
    """
    data.xfrc_applied[:] = 0.0
    with viewer.lock():
        perturb = viewer.perturb
        if perturb.active and perturb.select > 0:
            if perturb.localmass <= 0:
                perturb.localmass = model.body_subtreemass[perturb.select]
            mujoco.mjv_applyPerturbForce(model, data, perturb)
            body = int(perturb.select)
            rotating = bool(perturb.active & mujoco.mjtPertBit.mjPERT_ROTATE)
            anchor = data.xipos[body] if rotating else perturb.refselpos
            return data.xfrc_applied, body, np.array(anchor) + PULL_LABEL_LIFT, rotating
    return data.xfrc_applied, 0, None, False


def draw_pull_label(scene: mujoco.MjvScene, first: int, data: mujoco.MjData, body: int, position: Array | None,
                    rotating: bool) -> None:
    """Write the pull's force (or the twist's torque) next to the viewer's red perturbation arrow.

    Args:
        scene: The scene to draw into; geoms from first on are replaced.
        first: How many geoms to keep (the trails).
        data: The viewer's MuJoCo data.
        body: The pulled body, 0 for none.
        position: Where the label goes.
        rotating: True for a twist.
    """
    scene.ngeom = first
    if body <= 0:
        return
    assert position is not None
    force, torque = np.linalg.norm(data.xfrc_applied[body, :3]), np.linalg.norm(data.xfrc_applied[body, 3:])
    add_label(scene, position, f"{torque:.1f} Nm" if rotating else f"{force:.0f} N")


def push_text(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> str:
    """The overlay line about the mouse pull.

    Args:
        model: The viewer's MuJoCo model.
        data: The viewer's MuJoCo data.
        body: The pulled body, 0 for none.

    Returns:
        The pull's force and torque, or a hint how to pull.
    """
    if body <= 0:
        return "Ctrl + right drag on a double-clicked body, or 9"
    force, torque = np.linalg.norm(data.xfrc_applied[body, :3]), np.linalg.norm(data.xfrc_applied[body, 3:])
    return f"{force:.0f} N, {torque:.1f} Nm on {model.body(body).name}"


def overlay(env: Env, state: RobotState, reference: ReferencePath | None = None, push: str = "-",
            pattern: str | None = None) -> list[OverlayText]:
    """The viewer's text: the status block at the top left and the key list at the bottom left.

    Args:
        env: The environment.
        state: The robot's state.
        reference: The reference path, or None.
        push: The line about pushes.
        pattern: The running driving pattern and push demo, or None.

    Returns:
        The two text blocks, as MuJoCo overlay entries.
    """
    yaw = rot.yaw_of(state.root_quat[:1])
    lin = state.root_lin[0]
    forward = float(torch.cos(yaw) * lin[0] + torch.sin(yaw) * lin[1])
    if bool(env.standing[0]):
        command = "stand"
    else:
        command = f"forward {float(env.forward[0]):.2f} m/s, turn {float(env.yaw_rate[0]):+.2f} rad/s"
    if pattern:
        command = f"{pattern}: {command}"
    x, y, z = (float(v) for v in state.root_pos[0])
    roll, pitch = (math.degrees(float(a[0])) for a in rot.roll_pitch_of(state.root_quat[:1]))
    status = (f"{command}\n{forward:+.2f} m/s, {float(state.root_ang[0, 2]):+.2f} rad/s\n"
              f"x {x:+.3f}  y {y:+.3f}  z {z:.3f} m\n"
              f"roll {roll:+.1f}  pitch {pitch:+.1f}  yaw {math.degrees(float(yaw[0])):+.1f} deg\n"
              f"{reference_offset((x, y, z), float(yaw[0]), reference)}\n"
              f"{push}\n"
              + (f"{float(env.sim_time()[0]):.1f} s" if math.isinf(env.config.max_episode_seconds)
                 else f"{float(env.sim_time()[0]):.1f} s of {env.config.max_episode_seconds:g} s"))
    return [(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
             "Command\nMeasured\nPelvis position\nPelvis orientation\nPosition error\nHeading error\nPush\nEpisode",
             status),
            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, KEYS_ON_SCREEN, None)]


GEOM_FIELDS = ["type", "dataid", "objtype", "objid", "category", "matid", "texid", "texrepeat", "texuniform",
               "texcoord", "segid", "size", "pos", "mat", "rgba", "emission", "specular", "shininess", "reflectance",
               "label", "castshadow", "transparent"]


class Recorder:
    """Writes what the viewer shows to an H.264 MP4 at a fixed frame rate in simulation time, rendered off screen.

    The camera, trails, arrows, sensor colours, plots and the status text follow the viewer; the key list is left
    out. Frames are taken on simulation time, so the video plays at real speed even if the viewer stutters.
    """

    def __init__(self, model: mujoco.MjModel, path: Path, width: int, height: int, fps: float) -> None:
        """Open an off-screen rendering context and the video file.

        Args:
            model: The viewer's MuJoCo model.
            path: The video file.
            width: Video width (pixels).
            height: Video height (pixels).
            fps: Frames per second of simulation time.
        """
        import imageio_ffmpeg
        from mujoco.egl import GLContext

        self.model, self.path, self.width, self.height, self.fps = model, path, width, height, fps
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.gl = GLContext(width, height)
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene = mujoco.MjvScene(model, 10000)
        self.camera = mujoco.MjvCamera()
        self.option = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()
        self.rect = mujoco.MjrRect(0, 0, width, height)
        self.pixels = np.empty((height, width, 3), np.uint8)
        self.frames = 0
        self.writer = imageio_ffmpeg.write_frames(
            str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
            quality=None, macro_block_size=8, ffmpeg_log_level="error", output_params=["-preset", "fast", "-crf", "18"])
        self.writer.send(None)

    def due(self, seconds: float) -> bool:
        """Whether the next frame is due.

        Args:
            seconds: Simulation time (s).

        Returns:
            True when a frame should be taken.
        """
        return seconds * self.fps >= self.frames

    def capture(self, data: mujoco.MjData, viewer: mujoco.viewer.Handle, texts: list[OverlayText],
                plots: LivePlots | None) -> None:
        """Render what the viewer shows and write it as the next frame.

        Args:
            data: The viewer's MuJoCo data.
            viewer: The viewer, for its camera, options and extra geoms.
            texts: The overlay text to draw.
            plots: The plots to draw, or None.
        """
        with viewer.lock():
            for name in ("type", "fixedcamid", "trackbodyid", "distance", "azimuth", "elevation"):
                setattr(self.camera, name, getattr(viewer.cam, name))
            self.camera.lookat[:] = data.qpos[0:3]  # the viewer follows the pelvis too, but only once per screen frame
            mujoco.mjv_updateScene(self.model, data, viewer.opt, viewer.perturb, self.camera,
                                   mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            extra = viewer.user_scn
            for i in range(min(extra.ngeom, self.scene.maxgeom - self.scene.ngeom)):
                source, target = extra.geoms[i], self.scene.geoms[self.scene.ngeom]
                for name in GEOM_FIELDS:
                    setattr(target, name, getattr(source, name))
                self.scene.ngeom += 1
        self.gl.make_current()
        mujoco.mjr_render(self.rect, self.scene, self.context)
        for rect, figure in (plots.figures(self.rect) if plots else []):
            mujoco.mjr_figure(rect, figure, self.context)
        for _, gridpos, text1, text2 in texts:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, gridpos, self.rect, text1, text2 or "", self.context)
        mujoco.mjr_readPixels(self.pixels, None, self.rect, self.context)
        self.writer.send(np.ascontiguousarray(self.pixels[::-1]))
        self.frames += 1

    def close(self) -> None:
        """Finish the video file and free the rendering context."""
        self.writer.close()
        self.context.free()
        self.gl.free()
        print(f"Saved {self.frames / self.fps:.1f} s of video ({self.width}x{self.height}, {self.fps:g} fps) "
              f"to {self.path}")


@dataclass
class Timing:
    """Frame and physics timing since the last --timing report.

    Attributes:
        since: When the report period started (perf_counter seconds).
        sim_start: Physics step count when it started.
        frames: Frames drawn.
        steps: Physics steps run.
        max_steps: Most physics steps in one frame.
        physics: Time spent stepping physics (s).
        trails: Time spent rebuilding trails (s).
        sync: Time spent in viewer.sync (s).
        frame_max: Longest frame (s).
        dropped: Simulation time skipped to stay in real time (s).
    """
    since: float
    sim_start: int = 0
    frames: int = 0
    steps: int = 0
    max_steps: int = 0
    physics: float = 0.0
    trails: float = 0.0
    sync: float = 0.0
    frame_max: float = 0.0
    dropped: float = 0.0


class Player:
    """One robot in the MuJoCo viewer, driven by keys and driving patterns, disturbed by pushes and mouse pulls."""
    def __init__(self, args: argparse.Namespace, env: Env, policy: FastSac, config: Config,
                 record: tuple[Path, int, int, float] | None) -> None:
        """Load the viewer's model and set up plots, trails and the optional recorder.

        Args:
            args: The command line.
            env: The single-robot environment.
            policy: The trained policy.
            config: The settings.
            record: Video file, width, height and frame rate, or None for no video.
        """
        self.args, self.env, self.policy = args, env, policy
        self.model = mujoco.MjModel.from_xml_path(str(MODELS / "icub.xml"))
        self.data = mujoco.MjData(self.model)
        self.commands: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.forward, self.turn = 0.0, 0.0
        self.pattern: str | None = None
        self.pattern_steps = 0
        self.plots = 1
        self.trails_on = True
        self.sensors_on = False
        self.push_demo, self.next_push = False, 0
        self.push_requested = False
        self.push: Push | None = None
        self.push_until, self.arrow_until = 0, 0
        self.anchor = True
        self.trail_geoms, self.trail_drawn, self.trail_toggled = 0, -10 ** 9, False
        self.plot_sets = [torque_plots(env.robot.joint_names, env.robot.joint_torque_limits, env.dt),
                          LivePlots([(label, names, "positive") for label, names in SENSOR_PLOTS], SENSOR_SERIES,
                                    env.dt, "%.0f")]
        self.parts = sensor_parts(self.model)
        self.original_rgba = self.model.geom_rgba.copy()
        self.force_range = float(env.force_range)
        self.torque_ranges = env.torque_range.flatten().cpu().numpy()
        self.trail = Trail(env.dt, TRAIL_RGB)
        self.reference_trail = Trail(env.dt, REFERENCE_RGB)
        self.reference = ReferencePath(env)
        self.factor = float(config.playback_real_time_factor)
        self.rng = np.random.default_rng()
        self.recorder = Recorder(self.model, *record) if record else None
        self.steps = 0
        self.obs: torch.Tensor | None = None
        self.result: StepResult | None = None
        self.timing = Timing(since=time.perf_counter())

    def on_key(self, key: int) -> None:
        """Handle a key from the viewer; runs on the viewer's thread, so most keys are queued.

        Args:
            key: The key code.
        """
        if key == PLOT_KEY:
            self.plots = (self.plots + 1) % (len(self.plot_sets) + 1)  # torques, sensors, off
        elif key == TRAIL_KEY:
            self.trails_on = not self.trails_on
            self.trail_toggled = True
        elif key == PUSH_KEY:
            self.push_requested = True
        elif key in PATTERNS:
            self.commands.put(("pattern", PATTERNS[key]))
        elif key == PUSH_DEMO_KEY:
            self.commands.put(("push demo", 0.0))
        elif key == SENSOR_KEY:
            self.commands.put(("sensors", 0.0))
        elif key in KEYS:
            self.commands.put(KEYS[key])

    def handle_commands(self, viewer: mujoco.viewer.Handle) -> None:
        """Apply the commands queued by on_key.

        Args:
            viewer: The viewer.
        """
        env = self.env
        while not self.commands.empty():
            kind, amount = self.commands.get()
            self.anchor = True
            if kind == "sensors":
                self.sensors_on = not self.sensors_on
                if not self.sensors_on:
                    with viewer.lock():
                        self.model.geom_rgba[:] = self.original_rgba
                print(f"force-torque sensor display {'on' if self.sensors_on else 'off'}")
                continue
            if kind == "push demo":
                self.push_demo = not self.push_demo
                self.next_push = self.steps + int(round(DEMO_PUSH_INTERVAL / env.dt))
                print(f"random pushes {'on' if self.push_demo else 'off'}")
                continue
            if kind == "pattern":
                # A new pattern starts with clean trails, so only its own path is drawn.
                self.trail.clear()
                self.reference_trail.clear()
                self.trail_toggled = True
                self.pattern, self.pattern_steps = amount, 0
                self.forward, self.turn = pattern_command(amount, 0.0)
                env.set_manual_command(self.forward, self.turn)
                print(f"pattern: {amount}")
                continue
            self.pattern = None
            if kind == "stand":
                self.forward, self.turn = 0.0, 0.0
            elif kind == "forward":
                self.forward = round(self.forward + amount, 3)
            else:
                self.turn = round(self.turn + amount, 3)
            env.set_manual_command(self.forward, self.turn)
            print(f"command: forward {self.forward:.2f} m/s, turn {self.turn:.2f} rad/s")

    def overlay_texts(self, pulled: int) -> list[OverlayText]:
        """The overlay text for the current state.

        Args:
            pulled: The body pulled with the mouse, 0 for none.

        Returns:
            The text blocks.
        """
        assert self.result is not None
        label = " + ".join(x for x in (self.pattern, "random pushes" if self.push_demo else None) if x)
        return overlay(self.env, self.result.stepped, self.reference, push_text(self.model, self.data, pulled), label)

    def shown_plots(self) -> LivePlots | None:
        """The plot set being shown.

        Returns:
            The plots, or None when plots are off.
        """
        return self.plot_sets[self.plots - 1] if self.plots else None

    def step_physics(self, viewer: mujoco.viewer.Handle, due: int, pull: Array, pulled: int) -> None:
        """Run physics steps: driving pattern, pushes, policy, reference path, trails, plots and video frames.

        Args:
            viewer: The viewer.
            due: Number of physics steps to run.
            pull: The mouse pull's applied forces.
            pulled: The pulled body, 0 for none.
        """
        env, model = self.env, self.model
        for _ in range(due):
            if self.pattern:
                seconds = self.pattern_steps * env.dt
                env.update_manual_rate(*pattern_command(self.pattern, seconds))
                self.pattern_steps += 1
            if self.push_demo and self.steps >= self.next_push:
                self.push_requested = True
                self.next_push += int(round(DEMO_PUSH_INTERVAL / env.dt))
            if self.push_requested:
                self.push_requested = False
                self.push = random_push(model, self.rng)
                self.push_until = self.steps + int(round(PUSH_SECONDS / env.dt))
                self.arrow_until = self.steps + int(round((PUSH_SECONDS + PUSH_ARROW_SECONDS) / env.dt))
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, self.push.body)
                print(f"{self.push.kind}: {self.push.size:.0f} {'N' if self.push.kind == 'force' else 'Nm'} on {name} "
                      f"for {PUSH_SECONDS:g} s")
            wrench = pull.copy()
            if self.steps < self.push_until:
                assert self.push is not None
                wrench[self.push.body] += self.push.wrench
            env.physics.xfrc_applied[0] = torch.as_tensor(wrench, dtype=torch.float32, device=env.device)
            assert self.obs is not None
            with torch.no_grad():
                action = self.policy.act_deterministic(self.obs)
            self.result = env.step(action)
            self.obs = self.result.obs
            pelvis = self.result.stepped.root_pos[0].cpu().numpy()
            pelvis_yaw = float(rot.yaw_of(self.result.stepped.root_quat[:1])[0])
            if self.anchor:
                self.reference_trail.break_line()
                target = self.reference.anchor(pelvis, pelvis_yaw)
                self.anchor = False
            else:
                target = self.reference.advance()
            _, lateral, longitudinal, heading_error = reference_error(pelvis, pelvis_yaw, self.reference)
            errors = [100.0 * lateral, 100.0 * longitudinal, heading_error]
            self.plot_sets[0].add(self.steps * env.dt, np.concatenate((env.torques[0].cpu().numpy(), errors)))
            self.plot_sets[1].add(self.steps * env.dt, sensor_values(env.wrench[0].cpu().numpy()))
            self.trail.add(pelvis)
            self.reference_trail.add(target)
            if bool(self.result.done[0]):
                self.trail.clear()
                self.reference_trail.clear()
                self.anchor = True
            self.steps += 1
            if self.recorder and self.recorder.due(self.steps * env.dt):
                sync_data(env, model, self.data)
                self.recorder.capture(self.data, viewer, self.overlay_texts(pulled)[:1], self.shown_plots())

    def draw(self, viewer: mujoco.viewer.Handle, pulled: int, label_position: Array | None, rotating: bool) -> None:
        """Update what the viewer draws: camera, texts, trails, labels, arrows, sensors and plots.

        Args:
            viewer: The viewer.
            pulled: The pulled body, 0 for none.
            label_position: Where the pull's label goes.
            rotating: True for a twist.
        """
        env = self.env
        sync_data(env, self.model, self.data)
        viewer.cam.lookat[:] = self.data.qpos[0:3]
        viewer.set_texts(self.overlay_texts(pulled))
        with viewer.lock():
            redraw = self.steps - self.trail_drawn >= int(round(TRAIL_REDRAW_SECONDS / env.dt))
            if self.trail_toggled or ((self.trail.changed or self.reference_trail.changed) and redraw):
                trails_start = time.perf_counter()
                draw_trails(viewer.user_scn, [(self.trail, self.trails_on), (self.reference_trail, self.trails_on)])
                self.timing.trails += time.perf_counter() - trails_start
                self.trail_geoms = viewer.user_scn.ngeom
                self.trail_drawn, self.trail_toggled = self.steps, False
            draw_pull_label(viewer.user_scn, self.trail_geoms, self.data, pulled, label_position, rotating)
            if self.steps < self.arrow_until:
                draw_push_arrow(viewer.user_scn, self.data, self.model, self.push)
            if self.sensors_on:
                show_sensors(viewer.user_scn, self.model, self.data, self.parts, env.wrench[0].cpu().numpy(),
                             self.force_range, self.torque_ranges)
        viewport = viewer.viewport
        plots = self.shown_plots()
        if plots is not None and viewport is not None and viewport.width > 0:
            viewer.set_figures(plots.figures(viewport))
        else:
            viewer.clear_figures()

    def report_timing(self, now: float) -> None:
        """Print the timing since the last report and start a new period.

        Args:
            now: The current perf_counter time (s).
        """
        t = self.timing
        span, frames = now - t.since, t.frames
        print(f"timing: {frames / span:.0f} fps, frame {1000 * span / frames:.1f} ms average / "
              f"{1000 * t.frame_max:.1f} ms worst, {t.steps / frames:.1f} steps per frame "
              f"(max {t.max_steps}), per frame: physics {1000 * t.physics / frames:.1f} ms, "
              f"trails {1000 * t.trails / frames:.1f} ms, sync {1000 * t.sync / frames:.1f} ms; "
              f"speed {(self.steps - t.sim_start) * self.env.dt / span:.2f}x real time, "
              f"dropped {t.dropped:.2f} s", flush=True)
        self.timing = Timing(since=now, sim_start=self.steps)

    def run(self) -> None:
        """Open the viewer and play until it is closed."""
        env = self.env
        self.obs = env.reset()
        # Start standing and follow only the keys: without a manual command the robot would get the
        # random commands training draws, and new ones after every reset.
        env.set_manual_command(0.0, 0.0)
        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.on_key) as viewer:
            viewer.cam.distance = 3.0
            start = time.perf_counter()
            self.timing = Timing(since=time.perf_counter())
            while viewer.is_running():
                frame_start = time.perf_counter()
                # One frame: run as many 5 ms physics steps as wall-clock time requires, then draw once. Drawing
                # follows the screen's own rate and always shows the newest state, while the simulation stays at
                # real-time speed.
                self.handle_commands(viewer)
                pull, pulled, label_position, rotating = mouse_push(self.model, self.data, viewer)
                due = int((time.perf_counter() - start) * self.factor / env.dt) - self.steps if self.factor > 0 else 1
                if due > MAX_STEPS_PER_FRAME:
                    start += (due - MAX_STEPS_PER_FRAME) * env.dt / self.factor
                    self.timing.dropped += (due - MAX_STEPS_PER_FRAME) * env.dt
                    due = MAX_STEPS_PER_FRAME
                if due <= 0:
                    time.sleep(0.001)
                    continue
                physics_start = time.perf_counter()
                self.step_physics(viewer, due, pull, pulled)
                self.timing.physics += time.perf_counter() - physics_start
                self.draw(viewer, pulled, label_position, rotating)
                sync_start = time.perf_counter()
                viewer.sync()
                now = time.perf_counter()
                self.timing.sync += now - sync_start
                self.timing.frames += 1
                self.timing.steps += due
                self.timing.max_steps = max(self.timing.max_steps, due)
                self.timing.frame_max = max(self.timing.frame_max, now - frame_start)
                if self.args.timing and now - self.timing.since >= 5.0:
                    self.report_timing(now)


def sync_data(env: Env, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Copy the robot's state from the GPU into the viewer's MuJoCo data and update its kinematics.

    Args:
        env: The environment.
        model: The viewer's MuJoCo model.
        data: The viewer's MuJoCo data.
    """
    data.qpos[:] = env.physics.qpos[0].double().cpu().numpy()
    data.qvel[:] = env.physics.qvel[0].double().cpu().numpy()
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    mujoco.mj_comVel(model, data)


def main() -> None:
    """Parse the command line and play the checkpoint."""
    parser = argparse.ArgumentParser(
        description="Play a WarpCub checkpoint as one robot in the MuJoCo viewer with the settings its training "
                    "run recorded. " + "; ".join(f"{k.key}: {k.in_help}" for k in KEY_HELP)
                    + "; double-click a body and Ctrl + right drag (or Ctrl + left drag to twist) to pull it.")
    parser.add_argument("checkpoint")
    parser.add_argument("--settings", metavar="CHECKPOINT")
    parser.add_argument("--timing", action="store_true",
                        help="print frame rate, frame times and real-time speed every 5 s, to find stutter")
    parser.add_argument("--record", metavar="VIDEO.mp4",
                        help="also write what the viewer shows to this MP4 (H.264) until the viewer is closed")
    parser.add_argument("--record-size", default="1920x1080", metavar="WIDTHxHEIGHT",
                        help="video size (default 1920x1080)")
    parser.add_argument("--record-fps", type=float, default=30.0, help="video frame rate (default 30)")
    parser.add_argument("--episode-seconds", type=float, default=float("inf"),
                        help="episode length; by default there is no limit, so the robot only resets after a fall "
                             "(training used 10)")
    args = parser.parse_intermixed_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"No checkpoint at {checkpoint}")
    record = None
    if args.record:
        record_path = Path(args.record).expanduser().resolve()
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_width, record_height = (int(v) for v in args.record_size.lower().split("x"))
        record = (record_path, record_width, record_height, args.record_fps)
    # Unlimited episodes by default. (0 would end every step and switch the push curriculum off, so infinity is used.)
    recorded, saved = recorded_config(checkpoint, args.settings)
    config = replace(recorded, max_episode_seconds=args.episode_seconds)
    env, policy, config = build_env(checkpoint, config, 1)
    env.playback_only = True
    print(f"Playing {checkpoint}")
    if saved:
        print(f"Saved at update {saved.get('update')}: {saved.get('reason')} (return {saved.get('return_mean')})")
    player = Player(args, env, policy, config, record)
    if player.recorder:
        print(f"Recording to {player.recorder.path} until the viewer is closed")
    try:
        player.run()
    finally:
        if player.recorder:
            player.recorder.close()


if __name__ == "__main__":
    main()
