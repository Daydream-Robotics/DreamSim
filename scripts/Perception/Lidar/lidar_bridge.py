"""Python access to robot-core's LiDAR localization (build/lidar_bridge.dll).

The DLL is built from native/tools/lidar_bridge.cpp by scripts/build_native.bat.
It runs robot-core's LidarTransform, LidarPipeline, StaticLayer, DynamicLayer
and MockEkf. The sim gives it scans (lidar_sensor.Scan) and a pose every
physics step (field_frame.TruthPose), and reads back the LiDAR poses.

Frames and units are robot-core's: field frame, inches, theta 0 along +y and
pi/2 along +x (clockwise), times in us on the sim's clock.
"""

import ctypes
import sys

import drivetrain_config as config
import mpc_bridge

LIBRARY_NAME = (
    "lidar_bridge.dll" if sys.platform == "win32" else "liblidar_bridge.so"
)
LIBRARY_PATH = mpc_bridge.REPO_ROOT / "build" / LIBRARY_NAME
# robot-core's jetson-nano/: the static map's path in constants.h is relative to it
JETSON_NANO_DIR = (
    mpc_bridge.REPO_ROOT / "native" / "robotcore_mpc" / "third_party"
    / "robotcore" / "jetson-nano"
)

# robot-core's FrameOutcome, in order (lidarPipeline.hpp: keep in sync; the
# DLL checks the count)
OUTCOMES = (
    "PUBLISHED",
    "NOT_PUBLISHING",
    "NO_CLOUD",
    "NO_GUESS",
    "TOO_FEW_STATIC",
    "CORRECTION_TOO_LARGE",
    "SINGULAR",
    "AMBIGUOUS",
    "HEADING_WRONG",
    "RELOCALIZED",
)
PUBLISHED = 0
NO_CLOUD = 2
ERROR = -1

# LidarMeasurement::healthFlags bits (lidarPipeline.hpp's LidarHealth)
HEALTH_FLAGS = (
    "SINGLE_SENSOR",
    "DEGENERATE",
    "NOT_CONVERGED",
    "DROPPED_POINTS",
    "RELOCALIZED",
)

_d = ctypes.c_double
_d_p = ctypes.POINTER(ctypes.c_double)
_i64 = ctypes.c_int64
_i64_p = ctypes.POINTER(ctypes.c_int64)
_int_p = ctypes.POINTER(ctypes.c_int)
_u32_p = ctypes.POINTER(ctypes.c_uint32)
_u8_p = ctypes.POINTER(ctypes.c_uint8)
_vp = ctypes.c_void_p
_i32 = ctypes.c_int32

HEADING_CHECKS = ("UNIQUE", "AMBIGUOUS", "WRONG")


class FrameInfo(ctypes.Structure):
    """BridgeFrame in native/tools/lidar_bridge.cpp (keep in sync): robot-core's
    FrameDiagnostics for the last step."""

    _fields_ = [
        ("outcome", _i32),
        ("single_sensor", _i32),
        ("t_ref_us", _i64),
        ("cloud_points", _i64),
        ("dropped_points", _i64),
        ("merge_points", _i64),
        ("icp_points", _i64),
        ("tracking", _i32),
        ("has_guess", _i32),
        ("guess", _d * 3),
        ("warmup_frames_left", _i32),
        ("warming_up", _i32),
        ("sigma_in", _d),
        ("tau_in", _d),
        ("wide_retry", _i32),
        ("wide_retry_kept", _i32),
        ("has_result", _i32),
        ("correspondences", _i32),
        ("result_pose", _d * 3),
        ("static_correspondences", _i32),
        ("iterations", _i32),
        ("inlier_ratio", _d),
        ("mean_residual", _d),
        ("converged", _i32),
        ("degenerate", _i32),
        ("hessian", _d * 9),
        ("static_share", _d),
        ("fit_score", _d),
        ("icp_us", _i64),
        ("heading_checked", _i32),
        ("heading", _i32),
        ("heading_check_us", _i64),
        ("total_us", _i64),
    ]


def _load_library():
    if not LIBRARY_PATH.is_file():
        raise RuntimeError(
            f"{LIBRARY_PATH} not found. Build it with: "
            "scripts\\build_native.bat"
        )
    lib = ctypes.CDLL(str(mpc_bridge._shadow_copy(LIBRARY_PATH)))
    signatures = {
        "lidar_bridge_sizes": ([_int_p, _int_p], None),
        "lidar_bridge_create": ([ctypes.c_char_p, _d], _vp),
        "lidar_bridge_destroy": ([_vp], None),
        "lidar_bridge_map_points": ([_vp], ctypes.c_int),
        "lidar_bridge_set_mount": (
            [_vp, ctypes.c_int, _d, _d, _d, _d, _d_p, ctypes.c_int],
            ctypes.c_int,
        ),
        "lidar_bridge_pose": ([_vp, _i64, _d, _d, _d], None),
        "lidar_bridge_reset": ([_vp, _i64, _d, _d, _d], None),
        "lidar_bridge_add_scan": (
            [_vp, ctypes.c_int, _i64, _i64, ctypes.c_int, _d_p, _d_p,
             _i64_p, _u8_p],
            ctypes.c_int,
        ),
        "lidar_bridge_step": ([_vp, _i64], ctypes.c_int),
        "lidar_bridge_measurement": (
            [_vp, _i64_p, _d_p, _d_p, _d_p, _d_p, _u32_p], ctypes.c_int,
        ),
        "lidar_bridge_main_pose": ([_vp, _d_p, _d_p, _d_p], None),
        "lidar_bridge_guess": ([_vp, _i64_p, _d_p, _d_p, _d_p], ctypes.c_int),
        "lidar_bridge_odom": ([_vp, _i64_p, _d_p, _d_p, _d_p], ctypes.c_int),
        "lidar_bridge_local_map": ([_vp, _i64_p, _i64_p], None),
        "lidar_bridge_last_frame": (
            [_vp, ctypes.POINTER(FrameInfo), ctypes.c_int], ctypes.c_int,
        ),
        "lidar_bridge_set_publishing": ([_vp, ctypes.c_int], None),
        "lidar_bridge_stats": (
            [_vp, _u32_p, ctypes.c_int, _int_p, _i64_p, _i64_p, _i64_p,
             _i64_p],
            None,
        ),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    outcomes, sensors = ctypes.c_int(), ctypes.c_int()
    lib.lidar_bridge_sizes(ctypes.byref(outcomes), ctypes.byref(sensors))
    if outcomes.value != len(OUTCOMES):
        raise RuntimeError(
            f"lidar_bridge.dll has {outcomes.value} frame outcomes, "
            f"lidar_bridge.py knows {len(OUTCOMES)}: update OUTCOMES"
        )
    return lib, sensors.value


class Measurement:
    """A pose the pipeline published: time (us), field pose (in, rad),
    covariance (3x3 list, x y theta) and health flag names."""

    def __init__(self, t_us, x, y, theta, cov, flags):
        self.t_us = t_us
        self.x, self.y, self.theta = x, y, theta
        self.cov = cov
        self.flags = [name for bit, name in enumerate(HEALTH_FLAGS)
                      if flags & (1 << bit)]


class LidarBridge:
    """One robot's LiDAR localization. scan_height_in picks the static map
    slice; mounts are config.LIDAR_MOUNTS-style dicts.
    """

    def __init__(self, scan_height_in=None, mounts=None):
        self.lib, self.sensor_count = _load_library()
        mounts = config.LIDAR_MOUNTS if mounts is None else mounts
        if scan_height_in is None:
            scan_height_in = mounts[0]["height_in"]
        self.handle = self.lib.lidar_bridge_create(
            str(JETSON_NANO_DIR).encode(), scan_height_in
        )
        if not self.handle:
            raise RuntimeError(
                "lidar_bridge: robot-core's static map didn't load "
                "(see the console)"
            )
        for mount in mounts:
            blocked = [v for pair in mount.get("blocked", ()) for v in pair]
            array = (_d * max(len(blocked), 1))(*blocked)
            if self.lib.lidar_bridge_set_mount(
                self.handle, mount["sensor_id"], mount["x_in"],
                mount["y_in"], mount["psi_rad"], mount["height_in"],
                array, len(blocked) // 2,
            ) != 0:
                self.close()
                raise RuntimeError(
                    f"lidar_bridge: robot-core rejected sensor "
                    f"{mount['sensor_id']}'s mount (see the console)"
                )

    @property
    def map_points(self):
        return self.lib.lidar_bridge_map_points(self.handle)

    def pose(self, t_us, x, y, theta):
        """The pose the EKF follows at t_us (field frame). Every step."""
        self.lib.lidar_bridge_pose(self.handle, int(t_us), x, y, theta)

    def reset(self, t_us, x, y, theta):
        """A pose reset: auton start or the robot moved by hand."""
        self.lib.lidar_bridge_reset(self.handle, int(t_us), x, y, theta)

    def add_scan(self, scan):
        """A finished lidar_sensor.Scan. Returns the points kept after
        robot-core's self-filter, or -1."""
        n = len(scan.points)
        ranges = (_d * n)(*(p.range_in for p in scan.points))
        bearings = (_d * n)(*(p.bearing_rad for p in scan.points))
        stamps = (_i64 * n)(*(p.stamp_us for p in scan.points))
        quality = (ctypes.c_uint8 * n)(*(p.quality for p in scan.points))
        return self.lib.lidar_bridge_add_scan(
            self.handle, scan.sensor_id, scan.t_start_us, scan.t_end_us, n,
            ranges, bearings, stamps, quality,
        )

    def step(self, now_us):
        """One registration frame. Returns the FrameOutcome index (see
        OUTCOMES), or ERROR."""
        return self.lib.lidar_bridge_step(self.handle, int(now_us))

    def measurement(self):
        """The last published pose (Measurement), or None since the reset."""
        t, x, y, th = _i64(), _d(), _d(), _d()
        cov = (_d * 9)()
        flags = ctypes.c_uint32()
        if self.lib.lidar_bridge_measurement(
            self.handle, ctypes.byref(t), ctypes.byref(x), ctypes.byref(y),
            ctypes.byref(th), cov, ctypes.byref(flags),
        ) != 0:
            return None
        return Measurement(
            t.value, x.value, y.value, th.value,
            [list(cov[3 * r:3 * r + 3]) for r in range(3)], flags.value,
        )

    def main_pose(self):
        """main_ekf_'s latest pose (x in, y in, theta rad)."""
        x, y, th = _d(), _d(), _d()
        self.lib.lidar_bridge_main_pose(
            self.handle, ctypes.byref(x), ctypes.byref(y), ctypes.byref(th)
        )
        return x.value, y.value, th.value

    def guess(self):
        """The main_ekf_ pose behind the last step's initial guess:
        (t_us, x, y, theta, source), source "main_at_ref" (main_ekf_ at the
        cloud's time) or "main_latest" (fallback), or None if the step read
        none (no cloud, or it tracked a re-localized pose)."""
        t, x, y, th = _i64(), _d(), _d(), _d()
        source = self.lib.lidar_bridge_guess(
            self.handle, ctypes.byref(t), ctypes.byref(x), ctypes.byref(y),
            ctypes.byref(th),
        )
        if source == 0:
            return None
        return (t.value, x.value, y.value, th.value,
                "main_at_ref" if source == 1 else "main_latest")

    def odom(self):
        """The newest odom_ekf_ pose (t_us, x, y, theta), or None."""
        t, x, y, th = _i64(), _d(), _d(), _d()
        if self.lib.lidar_bridge_odom(
            self.handle, ctypes.byref(t), ctypes.byref(x), ctypes.byref(y),
            ctypes.byref(th),
        ) != 0:
            return None
        return t.value, x.value, y.value, th.value

    def local_map(self):
        """The dynamic local map's size: (voxels, points)."""
        voxels, points = _i64(), _i64()
        self.lib.lidar_bridge_local_map(
            self.handle, ctypes.byref(voxels), ctypes.byref(points)
        )
        return voxels.value, points.value

    def last_frame(self):
        """robot-core's FrameDiagnostics for the last step, as a dict (see
        lidarPipeline.hpp). ICP and guess fields are None if the frame
        stopped before them."""
        info = FrameInfo()
        if self.lib.lidar_bridge_last_frame(
            self.handle, ctypes.byref(info), ctypes.sizeof(FrameInfo)
        ) != 0:
            raise RuntimeError(
                "lidar_bridge: FrameInfo doesn't match the DLL's BridgeFrame"
            )
        frame = {
            "outcome": OUTCOMES[info.outcome],
            "t_ref_us": info.t_ref_us,
            "cloud_points": info.cloud_points,
            "dropped_points": info.dropped_points,
            "single_sensor": bool(info.single_sensor),
            "merge_points": info.merge_points,
            "icp_points": info.icp_points,
            "tracking": bool(info.tracking),
            "guess": tuple(info.guess) if info.has_guess else None,
            "warmup_frames_left": info.warmup_frames_left,
            "sigma_in": info.sigma_in,
            "tau_in": info.tau_in,
            "warming_up": bool(info.warming_up),
            "wide_retry": bool(info.wide_retry),
            "wide_retry_kept": bool(info.wide_retry_kept),
            "result": None,
            "static_share": info.static_share,
            "fit_score": info.fit_score,
            "icp_us": info.icp_us,
            "heading_check": (HEADING_CHECKS[info.heading]
                              if info.heading_checked else None),
            "heading_check_us": info.heading_check_us,
            "total_us": info.total_us,
        }
        if info.has_result:
            frame["result"] = {
                "pose": tuple(info.result_pose),
                "correspondences": info.correspondences,
                "static_correspondences": info.static_correspondences,
                "inlier_ratio": info.inlier_ratio,
                "mean_residual": info.mean_residual,
                "iterations": info.iterations,
                "converged": bool(info.converged),
                "degenerate": bool(info.degenerate),
                "hessian": [list(info.hessian[3 * r:3 * r + 3])
                            for r in range(3)],
            }
        return frame

    def set_publishing(self, enabled):
        self.lib.lidar_bridge_set_publishing(self.handle, int(bool(enabled)))

    def stats(self):
        """Counters since create: {outcome name: frames}, plus reject_streak,
        last_latency_us, max_latency_us, max_search_us, wide_retries."""
        outcomes = (ctypes.c_uint32 * len(OUTCOMES))()
        streak = ctypes.c_int()
        last, worst, search, wide = _i64(), _i64(), _i64(), _i64()
        self.lib.lidar_bridge_stats(
            self.handle, outcomes, len(OUTCOMES), ctypes.byref(streak),
            ctypes.byref(last), ctypes.byref(worst), ctypes.byref(search),
            ctypes.byref(wide),
        )
        result = dict(zip(OUTCOMES, outcomes))
        result.update(
            reject_streak=streak.value, last_latency_us=last.value,
            max_latency_us=worst.value, max_search_us=search.value,
            wide_retries=wide.value,
        )
        return result

    def close(self):
        if self.handle:
            self.lib.lidar_bridge_destroy(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
