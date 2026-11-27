"""Rotation helpers for batched quaternions in MuJoCo's (w, x, y, z) order, on torch tensors."""
import torch


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by the inverse of quaternions, i.e. express world vectors in the rotated frames.

    Args:
        q: Quaternions (w, x, y, z), [..., 4].
        v: Vectors, [..., 3].

    Returns:
        The rotated vectors, [..., 3].
    """
    w = q[..., :1]
    u = -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply quaternions (Hamilton product a * b).

    Args:
        a: Quaternions (w, x, y, z), [..., 4].
        b: Quaternions (w, x, y, z), [..., 4].

    Returns:
        The products, [..., 4].
    """
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw), dim=-1)


def quat_from_euler(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Build quaternions from roll, pitch and yaw angles, applied as yaw, then pitch, then roll.

    Args:
        roll: Rotation about x (rad).
        pitch: Rotation about y (rad).
        yaw: Rotation about z (rad).

    Returns:
        Quaternions (w, x, y, z), [..., 4].
    """
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack((
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy), dim=-1)


def quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Build quaternions for rotations by angles about axes.

    Args:
        axis: Unit rotation axes, [..., 3].
        angle: Rotation angles (rad), [...].

    Returns:
        Quaternions (w, x, y, z), [..., 4].
    """
    half = angle.unsqueeze(-1) / 2
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    """Heading of quaternions: the rotation about the vertical axis.

    Args:
        q: Quaternions (w, x, y, z), [..., 4].

    Returns:
        Yaw angles (rad).
    """
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def roll_pitch_of(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll and pitch angles of quaternions, matching quat_from_euler.

    Args:
        q: Quaternions (w, x, y, z), [..., 4].

    Returns:
        Roll and pitch angles (rad).
    """
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def tilt_of(q: torch.Tensor) -> torch.Tensor:
    """Angle between the rotated frame's up axis and the world's vertical.

    Args:
        q: Quaternions (w, x, y, z), [..., 4].

    Returns:
        Tilt angles (rad), 0 when upright.
    """
    _, x, y, _ = q.unbind(-1)
    return torch.acos(torch.clamp(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles into [-pi, pi).

    Args:
        a: Angles (rad).

    Returns:
        The wrapped angles.
    """
    return torch.remainder(a + torch.pi, 2.0 * torch.pi) - torch.pi
