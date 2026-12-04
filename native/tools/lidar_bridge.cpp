// Runs robot-core's LiDAR localization for DreamSim, called from Python through ctypes
// (scripts/Perception/Lidar/lidar_bridge.py).
//
// Everything after the sensor is robot-core's: LidarTransform (mount, blocked bearings, footprint
// self-filter), LidarPipeline (deskew, merge, downsample, ICP, gates, covariance, re-localization),
// StaticLayer (the field map's slice at the scan height) and DynamicLayer (local map). The EKF is
// robot-core's MockEkf, driven by the pose the sim gives it each physics step, the way the Nano will
// wire it once the real EKF is in (jetson-nano/src/main.cpp).
//
// The sim side makes the scans (scripts/Perception/Lidar/lidar_sensor.py, as robot-core's Scan) and the pose
// (scripts/Perception/field_frame.py's TruthPose: true pose plus Gaussian noise).
//
// Frames and units are robot-core's: field frame (field-centre origin, +x away from the red driver
// station), inches, theta 0 along +y and pi/2 along +x (clockwise), times in us on one clock (the
// sim's).
#include "config/constants.h"
#include "localization/ekf/mockEkf.hpp"
#include "mapping/dynamicLayer.hpp"
#include "mapping/staticLayer.hpp"
#include "perception/lidar/lidarExtrinsics.hpp"
#include "perception/lidar/lidarPipeline.hpp"
#include "perception/lidar/poseBuffer.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#define BRIDGE_API extern "C" __declspec(dllexport)
#else
#define BRIDGE_API extern "C"
#endif

static_assert(FRAME_OUTCOME_COUNT == 10,
              "FrameOutcome changed: update OUTCOMES in scripts/Perception/Lidar/lidar_bridge.py");

// lidar_bridge_step result when the bridge itself failed (the rest are robot-core's FrameOutcome)
constexpr int BRIDGE_ERROR = -1;

struct Bridge {
    // MockEkf with no drift: odom_ekf_ and main_ekf_ follow the pose the sim gives exactly
    // TODO: move the pose noise from field_frame.TruthPose into MockEkf::DriftConfig
    MockEkf ekf{MockEkf::DriftConfig{}};
    PoseBuffer odom;
    StaticLayer staticMap;
    std::unique_ptr<DynamicLayer> localMap;
    std::unique_ptr<LidarPipeline> pipeline;
    std::vector<std::optional<LidarTransform>> transforms =
        std::vector<std::optional<LidarTransform>>(LIDAR_NUM_SENSORS);
    // last published measurement
    std::optional<LidarMeasurement> last;
};

namespace {

void logError(const char* where, const std::exception& e) {
    std::fprintf(stderr, "[lidar_bridge] %s: %s\n", where, e.what());
}

}  // namespace

// The number of FrameOutcome values and of LiDAR sensors robot-core was built with.
BRIDGE_API void lidar_bridge_sizes(int* outcomes, int* sensors) {
    *outcomes = static_cast<int>(FRAME_OUTCOME_COUNT);
    *sensors = static_cast<int>(LIDAR_NUM_SENSORS);
}

// Loads the static map and sets up the pipeline. jetsonNanoDir is robot-core's jetson-nano/ folder:
// the map and venue files (LIDAR_STATIC_MAP_FILE, LIDAR_STATIC_VENUE_FILE) are relative to it.
// scanHeightIn picks the map slice. Returns nullptr if the map doesn't load.
BRIDGE_API Bridge* lidar_bridge_create(const char* jetsonNanoDir, double scanHeightIn) {
    try {
        auto bridge = std::make_unique<Bridge>();
        const std::string root = std::string(jetsonNanoDir) + "/";
        const std::string venue = LIDAR_STATIC_VENUE_FILE;
        if (!bridge->staticMap.load(root + LIDAR_STATIC_MAP_FILE, venue.empty() ? "" : root + venue,
                                    scanHeightIn, LIDAR_STATIC_VOXEL_IN, LIDAR_STATIC_SPACING_IN)) {
            std::fprintf(stderr, "[lidar_bridge] could not load the static map %s%s\n", root.c_str(),
                         LIDAR_STATIC_MAP_FILE);
            return nullptr;
        }
        bridge->odom.subscribe(bridge->ekf);
        bridge->localMap = std::make_unique<DynamicLayer>(&bridge->staticMap);
        bridge->pipeline = std::make_unique<LidarPipeline>(bridge->ekf, bridge->odom, &bridge->staticMap,
                                                           bridge->localMap.get());
        return bridge.release();
    } catch (const std::exception& e) {
        logError("create", e);
        return nullptr;
    }
}

BRIDGE_API void lidar_bridge_destroy(Bridge* bridge) {
    delete bridge;
}

// Number of points in the static map (sampled from the slice), for a load check.
BRIDGE_API int lidar_bridge_map_points(const Bridge* bridge) {
    return static_cast<int>(bridge->staticMap.points().size());
}

// Sets one sensor's mount (robot frame: x right, y forward, in; psi clockwise, rad) and the bearings
// blocked by the robot: blockedCount (start, end) pairs in blocked, sensor frame, clockwise from start
// to end. Range limits and the footprint self-filter are robot-core's (LIDAR_R_MIN_IN, LIDAR_R_MAX,
// LIDAR_FOOTPRINT_*). Returns 0, or -1 if robot-core rejects the mount.
BRIDGE_API int lidar_bridge_set_mount(Bridge* bridge, int sensorId, double xIn, double yIn, double psiRad,
                                      double heightIn, const double* blocked, int blockedCount) {
    if (sensorId < 0 || sensorId >= static_cast<int>(LIDAR_NUM_SENSORS)) {
        return -1;
    }
    try {
        LidarMount mount;
        mount.sensorId = static_cast<uint8_t>(sensorId);
        mount.xIn = xIn;
        mount.yIn = yIn;
        mount.psiRad = psiRad;
        mount.rMinIn = LIDAR_R_MIN_IN;
        mount.rMaxIn = LIDAR_R_MAX;
        mount.mountHeightIn = heightIn;
        for (int i = 0; i < blockedCount; ++i) {
            mount.blockedBearings.push_back(LidarBearingMask{blocked[2 * i], blocked[2 * i + 1]});
        }
        mount.footprint = LidarRobotFootprint{LIDAR_FOOTPRINT_FRONT_IN, LIDAR_FOOTPRINT_REAR_IN,
                                              LIDAR_FOOTPRINT_LEFT_IN, LIDAR_FOOTPRINT_RIGHT_IN,
                                              LIDAR_FOOTPRINT_MARGIN_IN};
        bridge->transforms[sensorId].emplace(mount);
        return 0;
    } catch (const std::exception& e) {
        logError("set_mount", e);
        return -1;
    }
}

// Feeds the EKF the robot's pose at time tUs (field frame). Call every physics step, times increasing.
BRIDGE_API void lidar_bridge_pose(Bridge* bridge, int64_t tUs, double x, double y, double theta) {
    bridge->ekf.step(StampedPose{tUs, Pose{x, y, theta}, Eigen::Matrix3d::Zero()});
}

// A pose reset (auton start, setPose, the robot moved by hand): main_ekf_ jumps to the pose and the
// pipeline restarts its threshold, warm-up and heading check.
BRIDGE_API void lidar_bridge_reset(Bridge* bridge, int64_t tUs, double x, double y, double theta) {
    bridge->ekf.firePoseReset(StampedPose{tUs, Pose{x, y, theta}, Eigen::Matrix3d::Zero()});
    bridge->last.reset();
}

// Gives one finished sweep, as robot-core's Scan (count points: range in, bearing rad, stamp us,
// quality). It is self-filtered and moved to the robot frame with the sensor's mount, then stored for
// the next step. Returns the points kept, or -1 (no mount set for the sensor, or robot-core refused
// the scan).
BRIDGE_API int lidar_bridge_add_scan(Bridge* bridge, int sensorId, int64_t tStartUs, int64_t tEndUs, int count,
                                     const double* ranges, const double* bearings, const int64_t* stamps,
                                     const uint8_t* quality) {
    if (sensorId < 0 || sensorId >= static_cast<int>(LIDAR_NUM_SENSORS) || !bridge->transforms[sensorId]) {
        return -1;
    }
    try {
        Scan scan;
        scan.sensorId = static_cast<uint8_t>(sensorId);
        scan.tStartUs = static_cast<uint64_t>(tStartUs);
        scan.tEndUs = static_cast<uint64_t>(tEndUs);
        scan.points.resize(count);
        for (int i = 0; i < count; ++i) {
            scan.points[i] = LidarPoint{ranges[i], bearings[i], static_cast<uint64_t>(stamps[i]), quality[i]};
        }
        const RobotScan robotScan = bridge->transforms[sensorId]->toRobotFrame(scan);
        bridge->pipeline->addScan(robotScan);
        return static_cast<int>(robotScan.points.size());
    } catch (const std::exception& e) {
        logError("add_scan", e);
        return -1;
    }
}

// Runs one registration frame at time nowUs. Returns robot-core's FrameOutcome (PUBLISHED = 0 when a
// pose went to the EKF, NO_CLOUD = 2 while waiting for both sensors' next sweeps), or -1.
//
// TODO(robot-core): slow frames once a second. While correcting an offset start, one frame in ten takes
// 340-520 ms (others ~30 ms; ~10 ms while tracking), on the frames where the heading-ambiguity check
// re-runs ICP at the other 90 deg rotations (LIDAR_AMBIGUITY_EVERY_FRAMES = 10). Too slow for 10 Hz,
// and the Nano is slower. Repro: scripts/Perception/Lidar/test_lidar_bridge.py, case 2. Until then the sim should
// run this on a background thread so it doesn't stall physics.
// TODO(robot-core): ICP hits LIDAR_ICP_MAX_ITERS (30) on about a third of tracking frames (NOT_CONVERGED
// flag) even though those poses are accurate (0.19 in / 0.19 deg mean error): check the convergence
// threshold (LIDAR_ICP_CONVERGENCE) or the iteration cap. Repro: test_lidar_bridge.py, case 1.
BRIDGE_API int lidar_bridge_step(Bridge* bridge, int64_t nowUs) {
    try {
        const std::size_t before = bridge->ekf.submitted().size();
        const FrameOutcome outcome = bridge->pipeline->step(nowUs);
        if (bridge->ekf.submitted().size() > before) {
            bridge->last = bridge->ekf.submitted().back();
        }
        return static_cast<int>(outcome);
    } catch (const std::exception& e) {
        logError("step", e);
        return BRIDGE_ERROR;
    }
}

// The last pose the pipeline published: its time (us, the cloud's reference time), field pose,
// covariance (3x3 row-major, x y theta, in^2 and rad^2) and health flags. Returns 0, or -1 if none
// since the last reset.
BRIDGE_API int lidar_bridge_measurement(const Bridge* bridge, int64_t* tUs, double* x, double* y, double* theta,
                                        double* cov, uint32_t* flags) {
    if (!bridge->last) {
        return -1;
    }
    const LidarMeasurement& m = *bridge->last;
    *tUs = m.tUs;
    *x = m.pose.x;
    *y = m.pose.y;
    *theta = m.pose.theta;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            cov[3 * r + c] = m.cov(r, c);
        }
    }
    *flags = m.healthFlags;
    return 0;
}

// main_ekf_'s latest pose: the pose given plus the LiDAR corrections the mock has fused.
BRIDGE_API void lidar_bridge_main_pose(const Bridge* bridge, double* x, double* y, double* theta) {
    const StampedPose p = bridge->ekf.mainPoseLatest();
    *x = p.pose.x;
    *y = p.pose.y;
    *theta = p.pose.theta;
}

// Turns publishing to the EKF on or off (robot-core's LIDAR_PUBLISH_ENABLED at start).
BRIDGE_API void lidar_bridge_set_publishing(Bridge* bridge, int enabled) {
    bridge->pipeline->setPublishing(enabled != 0);
}

// Counters since create: frames per FrameOutcome (outcomeCount of them), then the reject streak,
// last and largest latency (us), longest seed search (us) and wide retries.
BRIDGE_API void lidar_bridge_stats(const Bridge* bridge, uint32_t* outcomes, int outcomeCount, int* rejectStreak,
                                   int64_t* lastLatencyUs, int64_t* maxLatencyUs, int64_t* maxSearchUs,
                                   int64_t* wideRetries) {
    const PipelineStats stats = bridge->pipeline->stats();
    for (int i = 0; i < outcomeCount && i < static_cast<int>(FRAME_OUTCOME_COUNT); ++i) {
        outcomes[i] = stats.outcomes[i];
    }
    *rejectStreak = stats.rejectStreak;
    *lastLatencyUs = stats.lastLatencyUs;
    *maxLatencyUs = stats.maxLatencyUs;
    *maxSearchUs = stats.maxSearchUs;
    *wideRetries = stats.wideRetries;
}
