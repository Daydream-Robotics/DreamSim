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

// robot-core's MockEkf, passed through, recording what the pipeline asks it for so the sim can log it:
// the main_ekf_ pose behind each frame's initial guess and the newest odom_ekf_ pose.
class SimEkf : public EkfInterface {
public:
    // MockEkf with no drift: odom_ekf_ and main_ekf_ follow the pose the sim gives exactly
    // TODO: move the pose noise from field_frame.TruthPose into MockEkf::DriftConfig
    MockEkf mock{MockEkf::DriftConfig{}};

    SimEkf() {
        mock.onOdomPose([this](const StampedPose& p) { lastOdom = p; });
    }

    void onOdomPose(PoseCallback cb) override { mock.onOdomPose(std::move(cb)); }

    std::optional<StampedPose> mainPoseAt(int64_t tUs) const override {
        std::optional<StampedPose> p = mock.mainPoseAt(tUs);
        if (p && !guess) {
            guess = p;
            guessSource = 1;
        }
        return p;
    }

    StampedPose mainPoseLatest() const override {
        StampedPose p = mock.mainPoseLatest();
        if (!guess) {
            guess = p;
            guessSource = 2;
        }
        return p;
    }

    void submitLidarMeasurement(const LidarMeasurement& m) override { mock.submitLidarMeasurement(m); }
    void onPoseReset(PoseCallback cb) override { mock.onPoseReset(std::move(cb)); }

    // the first main_ekf_ pose the pipeline read in the current frame (its initial guess, unless it was
    // tracking a re-localized pose), 1 from mainPoseAt or 2 from the mainPoseLatest fallback
    mutable std::optional<StampedPose> guess;
    mutable int guessSource = 0;
    std::optional<StampedPose> lastOdom;
};

struct Bridge {
    SimEkf ekf;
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
    bridge->ekf.mock.step(StampedPose{tUs, Pose{x, y, theta}, Eigen::Matrix3d::Zero()});
}

// A pose reset (auton start, setPose, the robot moved by hand): main_ekf_ jumps to the pose and the
// pipeline restarts its threshold, warm-up and heading check.
BRIDGE_API void lidar_bridge_reset(Bridge* bridge, int64_t tUs, double x, double y, double theta) {
    bridge->ekf.mock.firePoseReset(StampedPose{tUs, Pose{x, y, theta}, Eigen::Matrix3d::Zero()});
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
// The slowdown follows large corrections and fades slowly: after a 5 in / 3 deg offset, frames cost 661 ms
// per sim second over the first 5 s and still 212 ms at 25-30 s (85 ms with no offset, 128 ms after a
// reset to the exact pose), long after the pose error is back under 0.2 in. In Isaac (game pieces in
// the local map) it passes 1 s per sim second. Cause (FrameDiagnostics): the adaptive threshold jumps after
// the big correction, sigma 0.9 -> 6.4 in and tau 2.7 -> 19 in, and decays slowly (sigma 5.2 in 1.3 s later)
// though the pose is already right, so every ICP search is ~19 in wide (~55 ms vs ~8 ms). Check
// AdaptiveThreshold's decay or cap tau. The sim skips frames when behind (lidar_localizer.py) meanwhile.
// TODO(robot-core): ICP hits LIDAR_ICP_MAX_ITERS (30) on about a third of tracking frames (NOT_CONVERGED
// flag) even though those poses are accurate (0.19 in / 0.19 deg mean error): check the convergence
// threshold (LIDAR_ICP_CONVERGENCE) or the iteration cap. Repro: test_lidar_bridge.py, case 1.
BRIDGE_API int lidar_bridge_step(Bridge* bridge, int64_t nowUs) {
    try {
        const std::size_t before = bridge->ekf.mock.submitted().size();
        bridge->ekf.guess.reset();
        bridge->ekf.guessSource = 0;
        const FrameOutcome outcome = bridge->pipeline->step(nowUs);
        if (bridge->ekf.mock.submitted().size() > before) {
            bridge->last = bridge->ekf.mock.submitted().back();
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
    const StampedPose p = bridge->ekf.mock.mainPoseLatest();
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

// The main_ekf_ pose behind the last step's initial guess: its time (us), field pose, and where it came
// from (1 mainPoseAt at the cloud's time, 2 the latest pose as a fallback). Returns that source, or 0 if
// the step read none (no cloud, or it tracked a re-localized pose).
BRIDGE_API int lidar_bridge_guess(const Bridge* bridge, int64_t* tUs, double* x, double* y, double* theta) {
    if (!bridge->ekf.guess) {
        return 0;
    }
    *tUs = bridge->ekf.guess->tUs;
    *x = bridge->ekf.guess->pose.x;
    *y = bridge->ekf.guess->pose.y;
    *theta = bridge->ekf.guess->pose.theta;
    return bridge->ekf.guessSource;
}

// The newest odom_ekf_ pose published (its own frame, us). Returns 0, or -1 before the first.
BRIDGE_API int lidar_bridge_odom(const Bridge* bridge, int64_t* tUs, double* x, double* y, double* theta) {
    if (!bridge->ekf.lastOdom) {
        return -1;
    }
    *tUs = bridge->ekf.lastOdom->tUs;
    *x = bridge->ekf.lastOdom->pose.x;
    *y = bridge->ekf.lastOdom->pose.y;
    *theta = bridge->ekf.lastOdom->pose.theta;
    return 0;
}

// Size of the dynamic local map (DynamicLayer): voxels and points.
BRIDGE_API void lidar_bridge_local_map(const Bridge* bridge, int64_t* voxels, int64_t* points) {
    *voxels = static_cast<int64_t>(bridge->localMap->voxelCount());
    *points = static_cast<int64_t>(bridge->localMap->pointCount());
}

// robot-core's FrameDiagnostics for the last step, flattened for ctypes (keep in sync with FrameInfo in
// scripts/Perception/Lidar/lidar_bridge.py). Poses are field frame (in, rad); times us.
struct BridgeFrame {
    int32_t outcome;
    int32_t singleSensor;
    int64_t tRefUs;
    int64_t cloudPoints;
    int64_t droppedPoints;
    int64_t mergePoints;
    int64_t icpPoints;
    int32_t tracking;
    int32_t hasGuess;
    double guess[3];
    int32_t warmupFramesLeft;
    int32_t warmingUp;
    double sigmaIn;
    double tauIn;
    int32_t wideRetry;
    int32_t wideRetryKept;
    int32_t hasResult;
    int32_t correspondences;
    double resultPose[3];
    int32_t staticCorrespondences;
    int32_t iterations;
    double inlierRatio;
    double meanResidual;
    int32_t converged;
    int32_t degenerate;
    double hessian[9];
    double staticShare;
    double fitScore;
    int64_t icpUs;
    int32_t headingChecked;
    int32_t heading;
    int64_t headingCheckUs;
    int64_t totalUs;
};

// Fills out with what the last step() saw and did. size must be sizeof(BridgeFrame), so a Python struct out of
// step is caught. Returns 0, or -1 on a size mismatch.
BRIDGE_API int lidar_bridge_last_frame(const Bridge* bridge, BridgeFrame* out, int size) {
    if (size != static_cast<int>(sizeof(BridgeFrame))) {
        return -1;
    }
    const FrameDiagnostics d = bridge->pipeline->lastFrame();
    BridgeFrame f{};
    f.outcome = static_cast<int32_t>(d.outcome);
    f.singleSensor = d.singleSensor;
    f.tRefUs = d.tRefUs;
    f.cloudPoints = static_cast<int64_t>(d.cloudPoints);
    f.droppedPoints = static_cast<int64_t>(d.droppedPoints);
    f.mergePoints = static_cast<int64_t>(d.mergePoints);
    f.icpPoints = static_cast<int64_t>(d.icpPoints);
    f.tracking = d.tracking;
    f.hasGuess = d.guess.has_value();
    if (d.guess) {
        f.guess[0] = d.guess->x;
        f.guess[1] = d.guess->y;
        f.guess[2] = d.guess->theta;
    }
    f.warmupFramesLeft = d.warmupFramesLeft;
    f.warmingUp = d.warmingUp;
    f.sigmaIn = d.sigmaIn;
    f.tauIn = d.tauIn;
    f.wideRetry = d.wideRetry;
    f.wideRetryKept = d.wideRetryKept;
    f.hasResult = d.result.has_value();
    if (d.result) {
        const IcpResult& r = *d.result;
        f.resultPose[0] = r.pose.x;
        f.resultPose[1] = r.pose.y;
        f.resultPose[2] = r.pose.theta;
        f.correspondences = r.correspondences;
        f.staticCorrespondences = r.staticCorrespondences;
        f.iterations = r.iterations;
        f.inlierRatio = r.inlierRatio;
        f.meanResidual = r.meanResidual;
        f.converged = r.converged;
        f.degenerate = r.degenerate;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                f.hessian[3 * i + j] = r.hessian(i, j);
            }
        }
    }
    f.staticShare = d.staticShare;
    f.fitScore = d.fitScore;
    f.icpUs = d.icpUs;
    f.headingChecked = d.headingChecked;
    f.heading = static_cast<int32_t>(d.heading);
    f.headingCheckUs = d.headingCheckUs;
    f.totalUs = d.totalUs;
    *out = f;
    return 0;
}
