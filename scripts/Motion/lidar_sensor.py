"""Simulated Slamtec RPLIDAR C1s, robot-core's LiDARs, for DreamSim.

Each sensor is a ring of config.LIDAR_SAMPLES_PER_SWEEP PhysX rays in its
scan plane, cast every physics step. A head turning clockwise at one turn per
config.LIDAR_SWEEP_PERIOD picks, each step, the samples it passed over since
the last step, and those are measured at that step's pose. A sweep runs from
the step whose samples include the head's 0 deg to the next such step, like
the C1's sync sample.

Scans match robot-core's LidarDriver output (lidarDriver.hpp's Scan): range
in inches, bearing in the sensor frame, clockwise positive, in (-pi, pi], a
monotonic timestamp per point (us), no-return samples dropped. One difference:
a point is stamped with the physics step that measured it, so the stamp always
matches the pose its geometry came from. The C1 driver interpolates stamps by
angle instead.

SweepAssembler and the frame helpers don't need Isaac Sim, so they can be
tested offline (test_lidar_sensor.py). SimLidars is the Isaac Sim side.
"""

import math
import random
from dataclasses import dataclass, field

import drivetrain_config as config

TWO_PI = 2.0 * math.pi
# LidarConfig::minPoints default in robot-core: the driver drops sweeps with
# fewer returns than this.
MIN_POINTS = 50
# Prim under the robot that holds the sensors, in the session layer.
ROOT_NAME = "DreamSimLidar"


@dataclass
class LidarPoint:
    """One return, as robot-core's LidarPoint."""

    range_in: float
    bearing_rad: float  # sensor frame, clockwise positive, (-pi, pi]
    stamp_us: int
    quality: int


@dataclass
class Scan:
    """One sensor's sweep, as robot-core's Scan."""

    sensor_id: int
    t_start_us: int
    t_end_us: int
    points: list = field(default_factory=list)


def wrap_angle(angle):
    """Wrap an angle to (-pi, pi]."""
    wrapped = math.atan2(math.sin(angle), math.cos(angle))
    return math.pi if wrapped == -math.pi else wrapped


def sample_bearing(index, samples_per_sweep):
    """Bearing of ring sample index (rad, sensor frame, clockwise from the
    sensor's forward, in [0, 2pi)).
    """
    return TWO_PI * index / samples_per_sweep


def body_direction(mount, bearing):
    """Unit ray direction (forward, left) in the robot body frame Isaac Sim
    uses, for a bearing in the sensor frame (rad, clockwise positive).

    robot-core's mount yaw psi is clockwise from the robot's forward, so the
    ray is psi + bearing clockwise from forward.
    """
    angle = mount["psi_rad"] + bearing
    return math.cos(angle), -math.sin(angle)


def body_position(mount):
    """Sensor (forward, left) in the robot body frame (m). robot-core's
    robot frame has x to the right and y forward.
    """
    return mount["y_in"] * config.INCH, -mount["x_in"] * config.INCH


class SweepAssembler:
    """Turns per-step ring measurements into C1-style sweeps for one sensor."""

    def __init__(self, sensor_id, samples_per_sweep, period, phase=0.0,
                 noise_in=0.0, dropout=0.0, quality=47, rng=None):
        self.sensor_id = sensor_id
        self.samples = samples_per_sweep
        self.period = period
        self.phase = phase
        self.noise_in = noise_in
        self.dropout = dropout
        self.quality = quality
        self.rng = rng or random.Random()
        # extras (e.g. world hit points) of the last finished sweep, one per
        # point, in the same order
        self.last_extras = []
        self.reset()

    def reset(self):
        """Drop the sweep in progress; the next one starts at the next sync,
        like the driver discarding its partial first revolution.
        """
        self._revolution = None
        self._building = None
        self._extras = None
        self._t_start_us = 0

    def _turns(self, t):
        """Head position at time t (s), in turns since time 0."""
        return t / self.period + self.phase

    def add_step(self, t_prev, t_now, depths, max_range, extras=None):
        """Measure the samples the head passed over in (t_prev, t_now] (s).

        depths: per-ray depth (m) of the ring at t_now's pose, ray k at
        sample_bearing(k); max_range or more, or not finite, is no return.
        extras: optional per-ray values kept alongside each point.
        Returns the sweeps this step finished.
        """
        n = self.samples
        # the tolerance keeps a sample that lands exactly on a step (e.g.
        # 0.3 / 0.1 * 500 = 1499.9999...) in that step
        first = math.floor(self._turns(t_prev) * n + 1e-6) + 1
        last = math.floor(self._turns(t_now) * n + 1e-6)
        stamp = round(t_now * 1e6)
        scans = []
        for j in range(first, last + 1):
            revolution, k = divmod(j, n)
            if revolution != self._revolution:
                # the sync is the step that measured the head's 0 deg, so
                # every stamp is the time of the step that measured it
                sync_us = stamp
                if self._building is not None:
                    scan = self._finish(sync_us)
                    if scan is not None:
                        scans.append(scan)
                # the first revolution seen is partial unless it started at
                # its sync, so it's discarded like the driver does
                if self._revolution is not None:
                    self._building = []
                    self._extras = []
                    self._t_start_us = sync_us
                self._revolution = revolution
            if self._building is None:
                continue

            depth = float(depths[k])
            if not math.isfinite(depth) or depth <= 0.0:
                continue
            if depth >= max_range * (1.0 - 1e-6):
                continue
            if self.dropout > 0.0 and self.rng.random() < self.dropout:
                continue
            range_in = depth / config.INCH
            if self.noise_in > 0.0:
                range_in += self.rng.gauss(0.0, self.noise_in)
            if range_in <= 0.0:
                continue
            bearing = wrap_angle(sample_bearing(k, n))
            self._building.append(
                LidarPoint(range_in, bearing, max(stamp, self._t_start_us),
                           self.quality)
            )
            self._extras.append(None if extras is None else extras[k])
        return scans

    def _finish(self, t_end_us):
        points, extras = self._building, self._extras
        self._building = self._extras = None
        if len(points) < MIN_POINTS:
            return None
        # points the last step measured before the head's 0 deg share the
        # sync's stamp; keep them inside this sweep like the driver does
        for point in points:
            point.stamp_us = min(point.stamp_us, t_end_us - 1)
        self.last_extras = extras
        return Scan(self.sensor_id, self._t_start_us, t_end_us, points)


class SimLidars:
    """config.LIDAR_MOUNTS as PhysX raycast sensors on a robot in Isaac Sim.

    The prims go in the stage's session layer under <robot>/DreamSimLidar,
    so saving the scene doesn't keep them. Create while the timeline is
    stopped, call update() every physics step, and close() when done.
    """

    def __init__(self, robot_prim):
        from isaacsim.sensors.experimental.physics import (
            Raycast,
            RaycastSensor,
        )
        from pxr import Gf, Usd, UsdGeom

        self.stage = robot_prim.GetStage()
        self.root = robot_prim.GetPath().AppendChild(ROOT_NAME)
        seed = config.LIDAR_SEED
        self.sensors = []

        world = UsdGeom.Xformable(robot_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        scale = Gf.Transform(world).GetScale()
        # the robot's origin above its lowest point, which rests on the floor
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
        ).ComputeWorldBound(robot_prim).ComputeAlignedRange()
        origin_height = world.ExtractTranslation()[2] - bounds.GetMin()[2]

        n = config.LIDAR_SAMPLES_PER_SWEEP
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.stage.GetPrimAtPath(self.root):
                self.stage.RemovePrim(self.root)
            # undo the robot prim's scale, so sensor offsets are in metres
            mount_root = UsdGeom.Xform.Define(self.stage, self.root)
            mount_root.AddScaleOp().Set(
                Gf.Vec3f(1.0 / scale[0], 1.0 / scale[1], 1.0 / scale[2])
            )
            # TODO(real robot): rays start at the sensor. The placeholder
            # robot is below the scan plane, so nothing of it is hit; a full
            # robot model will be, so start rays where they leave its body
            # (or filter its own hits) then.
            for i, mount in enumerate(config.LIDAR_MOUNTS):
                forward, left = body_position(mount)
                height = mount["height_in"] * config.INCH - origin_height
                directions = [
                    [*body_direction(mount, sample_bearing(k, n)), 0.0]
                    for k in range(n)
                ]
                raycast = Raycast.create(
                    str(self.root.AppendChild(f"Lidar{mount['sensor_id']}")),
                    translations=[[forward, left, height]],
                    min_range=config.LIDAR_MIN_RANGE,
                    max_range=config.LIDAR_MAX_RANGE,
                    ray_origins=[[0.0, 0.0, 0.0]] * n,
                    ray_directions=directions,
                    output_frame="WORLD",
                )
                rng = random.Random(None if seed is None else seed + i)
                phases = config.LIDAR_PHASES
                assembler = SweepAssembler(
                    mount["sensor_id"], n, config.LIDAR_SWEEP_PERIOD,
                    phase=phases[i % len(phases)],
                    noise_in=config.LIDAR_RANGE_NOISE,
                    dropout=config.LIDAR_DROPOUT,
                    quality=config.LIDAR_QUALITY,
                    rng=rng,
                )
                self.sensors.append(_SimSensor(
                    mount, RaycastSensor(raycast), assembler
                ))

    def reset(self):
        """Drop every sweep in progress, e.g. after the robot is moved."""
        for sensor in self.sensors:
            sensor.assembler.reset()

    def update(self):
        """Read the sensors' last physics step. Returns the sweeps finished,
        as [(scan, world points)], world points being each point's hit
        position (m) for drawing.
        """
        import numpy as np

        finished = []
        for sensor in self.sensors:
            reading = sensor.runtime.get_sensor_reading()
            if not reading.is_valid:
                continue
            t = float(reading.time)
            # first reading, or the timeline was stopped and time restarted
            if sensor.last_time is None or t < sensor.last_time:
                sensor.last_time = t
                sensor.assembler.reset()
                continue
            if t == sensor.last_time:
                continue
            # reading.depths can't be used: in Isaac Sim 6.1.0-rc every
            # element repeats ray 0's depth. Measure from the world origins
            # and hit positions instead; a ray with no surface normal missed.
            origins = np.asarray(reading.ray_origins_world).reshape(-1, 3)
            hits = np.asarray(reading.hit_positions).reshape(-1, 3)
            normals = np.asarray(reading.hit_normals).reshape(-1, 3)
            depths = np.linalg.norm(hits - origins, axis=1)
            depths[np.linalg.norm(normals, axis=1) < 1e-6] = np.inf
            for scan in sensor.assembler.add_step(
                sensor.last_time, t, depths, config.LIDAR_MAX_RANGE,
                extras=hits,
            ):
                world = [tuple(float(v) for v in p)
                         for p in sensor.assembler.last_extras]
                finished.append((scan, world))
            sensor.last_time = t
        return finished

    def close(self):
        """Remove the sensor prims."""
        from pxr import Usd

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.stage.GetPrimAtPath(self.root):
                self.stage.RemovePrim(self.root)
        self.sensors = []


@dataclass
class _SimSensor:
    mount: dict
    runtime: object
    assembler: SweepAssembler
    last_time: float = None
