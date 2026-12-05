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
a point is stamped with the physics step whose pose its geometry came from.
The C1 driver interpolates stamps by angle instead.

That step isn't always the reading's: the raycasts see the scene as of an
earlier step (1-2 physics steps, 10-20 ms at 100 Hz, more when frames run
slow), and reading.time doesn't say so. SimLidars.update(robot_pose) finds
the step by matching the readings' ray origins to the robot's recent poses.

SweepAssembler and the frame helpers don't need Isaac Sim, so they can be
tested offline (test_lidar_sensor.py). SimLidars is the Isaac Sim side.
"""

import collections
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


def blocked(mount, bearing, epsilon=1e-9):
    """True if a bearing (rad, sensor frame) is in one of the mount's blocked
    ranges, each (start, end) running clockwise from start to end, edges
    included.
    """
    for start, end in mount.get("blocked", ()):
        width = (end - start) % TWO_PI
        if (bearing - start) % TWO_PI <= width + epsilon:
            return True
        # the start edge seen from just below, e.g. bearing -pi vs start pi
        if (bearing - start) % TWO_PI >= TWO_PI - epsilon:
            return True
    return False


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
                 noise_in=0.0, dropout=0.0, quality=47, rng=None,
                 mount=None):
        self.sensor_id = sensor_id
        self.samples = samples_per_sweep
        # ring samples that look across the robot (mount["blocked"]) never
        # return
        self.masked = [
            mount is not None
            and blocked(mount, wrap_angle(sample_bearing(k, samples_per_sweep)))
            for k in range(samples_per_sweep)
        ]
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
        self._last_stamp_us = 0

    def _turns(self, t):
        """Head position at time t (s), in turns since time 0."""
        return t / self.period + self.phase

    def add_step(self, t_prev, t_now, depths, max_range, extras=None,
                 t_stamp=None):
        """Measure the samples the head passed over in (t_prev, t_now] (s).

        depths: per-ray depth (m) of the ring, ray k at sample_bearing(k);
        max_range or more, or not finite, is no return.
        extras: optional per-ray values kept alongside each point.
        t_stamp: time (s) of the pose depths were measured at, if not t_now;
        the points get it as their stamp. Never earlier than the last one.
        Returns the sweeps this step finished.
        """
        n = self.samples
        # the tolerance keeps a sample that lands exactly on a step (e.g.
        # 0.3 / 0.1 * 500 = 1499.9999...) in that step
        first = math.floor(self._turns(t_prev) * n + 1e-6) + 1
        last = math.floor(self._turns(t_now) * n + 1e-6)
        stamp = round((t_now if t_stamp is None else t_stamp) * 1e6)
        # stamps never go backwards, even if the geometry did
        stamp = max(stamp, self._last_stamp_us)
        self._last_stamp_us = stamp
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
            if self._building is None or self.masked[k]:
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

    Robots are see-through: a ray that hits any prim in robot_paths (or
    under one) is cast again with a PhysX scene query and takes the first
    hit past the robots. That covers this robot's own body and every other
    robot, e.g. robots run in parallel on one field.
    """

    def __init__(self, robot_prim, robot_paths=None):
        from isaacsim.sensors.experimental.physics import (
            Raycast,
            RaycastSensor,
        )
        from pxr import Gf, Usd, UsdGeom

        self.stage = robot_prim.GetStage()
        self.root = robot_prim.GetPath().AppendChild(ROOT_NAME)
        # prim paths the rays pass through: every robot, this one included
        self.robot_paths = tuple(
            str(path) for path in (robot_paths or [robot_prim.GetPath()])
        )
        if str(robot_prim.GetPath()) not in self.robot_paths:
            self.robot_paths += (str(robot_prim.GetPath()),)
        # "<robot>/" for each, so one startswith checks a robot and its
        # descendants
        self._robot_prefixes = tuple(path + "/" for path in self.robot_paths)
        seed = config.LIDAR_SEED
        self.sensors = []
        # the robot's recent (t s, x m, y m, yaw rad) world poses, newest last
        self._poses = collections.deque(maxlen=12)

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
                    # to find the rays that hit a robot
                    report_hit_prim_paths=True,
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
                    mount=mount,
                )
                self.sensors.append(_SimSensor(
                    mount, RaycastSensor(raycast), assembler
                ))

    def is_robot(self, path):
        """True if path is one of the robots or a prim under one."""
        return bool(path) and (path + "/").startswith(self._robot_prefixes)

    def _cast_past_robots(self, origin, direction):
        """Distance (m) to the first non-robot surface along a ray, or inf.
        A PhysX scene query that reports every hit along the ray.
        """
        import carb
        from omni.physx import get_physx_scene_query_interface

        nearest = [math.inf]

        def report(hit):
            if (hit.distance >= config.LIDAR_MIN_RANGE
                    and hit.distance < nearest[0]
                    and not self.is_robot(hit.collision)
                    and not self.is_robot(hit.rigid_body)):
                nearest[0] = hit.distance
            return True

        get_physx_scene_query_interface().raycast_all(
            carb.Float3(*(float(v) for v in origin)),
            carb.Float3(*(float(v) for v in direction)),
            config.LIDAR_MAX_RANGE, report,
        )
        return nearest[0]

    @property
    def time(self):
        """Sim time (s) of the latest reading update() used, or None. Scan
        stamps are on this clock."""
        times = [s.last_time for s in self.sensors if s.last_time is not None]
        return max(times) if times else None

    def reset(self):
        """Drop every sweep in progress, e.g. after the robot is moved."""
        self._poses.clear()
        for sensor in self.sensors:
            sensor.assembler.reset()

    def _geometry_time(self, mount, origin, t):
        """Time (s) of the recent robot pose whose sensor position is
        closest to origin (world m), i.e. the step this reading's geometry
        came from; t if no poses were given."""
        fwd, left = body_position(mount)
        best_t, best = t, math.inf
        # newest first, and an older pose has to be closer by 0.1 mm, so
        # ties (robot still) go to the newest
        for t_pose, x, y, yaw in reversed(self._poses):
            if t_pose > t:
                continue
            c, s = math.cos(yaw), math.sin(yaw)
            d = math.hypot(x + fwd * c - left * s - origin[0],
                           y + fwd * s + left * c - origin[1])
            if d < best - 1e-4:
                best_t, best = t_pose, d
        return best_t

    def update(self, robot_pose=None):
        """Read the sensors' last physics step. Returns the sweeps finished,
        as [(scan, world points)], world points being each point's hit
        position (m) for drawing.

        robot_pose: this step's (x m, y m, yaw rad) world pose of the robot.
        With it, each point is stamped with the step its geometry came from
        (see the module docstring); without it, with the reading's time.
        """
        import numpy as np

        readings = [sensor.runtime.get_sensor_reading() for sensor in self.sensors]
        times = [float(r.time) for r in readings if r.is_valid]
        if robot_pose is not None and times:
            t_pose = max(times)
            if self._poses and t_pose < self._poses[-1][0]:
                self._poses.clear()
            if not self._poses or t_pose > self._poses[-1][0]:
                self._poses.append((t_pose, *robot_pose))

        finished = []
        for sensor, reading in zip(self.sensors, readings):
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
            origins = np.array(reading.ray_origins_world).reshape(-1, 3)
            t_geometry = self._geometry_time(sensor.mount, origins[0], t)
            sensor.lag_steps = round((t - t_geometry) * config.PHYSICS_STEPS_PER_SECOND)
            hits = np.array(reading.hit_positions).reshape(-1, 3)
            normals = np.array(reading.hit_normals).reshape(-1, 3)
            depths = np.linalg.norm(hits - origins, axis=1)
            depths[np.linalg.norm(normals, axis=1) < 1e-6] = np.inf
            # cast the rays that hit a robot again, past the robots
            paths = reading.hit_prim_paths
            masked = sensor.assembler.masked
            for k, path in enumerate(paths):
                if (masked[k] or not math.isfinite(depths[k])
                        or not self.is_robot(path)):
                    continue
                direction = (hits[k] - origins[k]) / depths[k]
                depths[k] = self._cast_past_robots(origins[k], direction)
                if math.isfinite(depths[k]):
                    hits[k] = origins[k] + direction * depths[k]
            for scan in sensor.assembler.add_step(
                sensor.last_time, t, depths, config.LIDAR_MAX_RANGE,
                extras=hits, t_stamp=t_geometry,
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
    # physics steps between the last reading's time and its geometry's
    lag_steps: int = 0
