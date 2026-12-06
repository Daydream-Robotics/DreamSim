"""Poses between Isaac Sim's world and robot-core's field frame.

Isaac Sim world: metres, Z up, yaw 0 along +x and anticlockwise.
robot-core field frame: inches, field-centre origin, +x away from the red
driver station, heading 0 along +y and pi/2 along +x (clockwise).

The field scene isn't laid out in robot-core's frame: it is turned by
config.FIELD_ROTATION_DEG (180: the scene's red driver station is at +x).
A field point is the world point turned back by that angle, in inches.

TruthPose turns the robot's true world pose into the noisy field pose fed to
robot-core's LiDAR pipeline in place of the EKF's.

Isaac Sim isn't needed, so this is tested offline (test_field_frame.py).
"""

import math
import random

import drivetrain_config as config
import drivetrain_model as model


def _rotation():
    """(cos, sin) of the turn from world to field (minus the scene's)."""
    angle = -math.radians(config.FIELD_ROTATION_DEG)
    return math.cos(angle), math.sin(angle)


def field_from_world(x_m, y_m, yaw):
    """robot-core field pose (x in, y in, heading rad) from a world pose
    (x m, y m, Isaac yaw rad)."""
    c, s = _rotation()
    x = (c * x_m - s * y_m) / config.INCH
    y = (s * x_m + c * y_m) / config.INCH
    heading = model.heading_from_yaw(yaw + math.atan2(s, c))
    return x, y, heading


def world_from_field(x_in, y_in, heading):
    """World pose (x m, y m, Isaac yaw rad) from a robot-core field pose
    (x in, y in, heading rad); the inverse of field_from_world."""
    c, s = _rotation()
    x = (c * x_in + s * y_in) * config.INCH
    y = (-s * x_in + c * y_in) * config.INCH
    yaw = model.wrap_angle(model.yaw_from_heading(heading) - math.atan2(s, c))
    return x, y, yaw


class TruthPose:
    """The true field pose plus Gaussian noise (config.LIDAR_POSE_NOISE_XY in,
    LIDAR_POSE_NOISE_HEADING deg), drawn fresh for every pose."""

    def __init__(self, seed=config.LIDAR_SEED):
        self.rng = random.Random(seed)

    def __call__(self, x_m, y_m, yaw):
        """Noisy field pose (x in, y in, heading rad) from a world pose."""
        x, y, heading = field_from_world(x_m, y_m, yaw)
        sigma_xy = config.LIDAR_POSE_NOISE_XY
        sigma_heading = math.radians(config.LIDAR_POSE_NOISE_HEADING)
        return (
            x + self.rng.gauss(0.0, sigma_xy),
            y + self.rng.gauss(0.0, sigma_xy),
            model.wrap_angle(heading + self.rng.gauss(0.0, sigma_heading)),
        )
