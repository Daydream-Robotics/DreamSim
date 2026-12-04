// Runs robot-core's MPC path following for DreamSim, called from Python through ctypes
// (scripts/Motion/mpc_bridge.py).
//
// Loads a JerryIO file with robot-core's own Path::buildAllPathsFromJerryIO and solves with
// its MPC, so paths, reference generation (VelocityProfile), tuning and delay compensation all
// come from robot-core. Only the follower loop is copied: the Nano's PathFollower::step talks to
// the brain through SerialLink, so it can't be linked here. Keep mpc_bridge_set_path,
// mpc_bridge_stop and mpc_bridge_step in sync with jetson-nano/src/motion/pathFollower.cpp.
//
// The bridge's API is left/right, so robot-core's RobotDrive must be a diff drive.
//
// Frames and units are robot-core's: JerryIO field frame (field-centre origin, +x forward,
// +y left), inches, theta 0 along +y and pi/2 along +x, wheel speeds in rad/s at the wheel.
//
// For tuning in the sim, the MPC's parameters can be overridden at runtime
// (mpc_bridge_set_params) and the last solve's constraints read back (mpc_bridge_constraints).
// Neither changes robot-core: the real robot always uses constants.h.
#include "config/constants.h"
#include "config/robotDrive.hpp"
#include "motion/control/mpc.hpp"
#include "motion/control/velocityProfile.hpp"
#include "motion/pathing/paths.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define BRIDGE_API extern "C" __declspec(dllexport)
#else
#define BRIDGE_API extern "C"
#endif

static_assert(RobotDrive::MODE == kinematics::DriveMode::DIFF,
              "the MPC bridge's API is left/right: robot-core's RobotDrive must be a diff drive");

// mpc_bridge_step results
enum BridgeStatus {
    BRIDGE_RUNNING = 0,
    // the path is done; the drive keeps its last command (the next path continues from it)
    BRIDGE_FINISHED = 1,
    // still following, but the solve failed so the voltages are 0 V (robot-core's failsafe)
    BRIDGE_SOLVE_FAILED = 2,
    BRIDGE_ERROR = -1,
};

// The values Python can override, in the order mpc_bridge_default_params and
// mpc_bridge_set_params use: the MPC's parameters, its reference's limits, and the follower
// loop's search and finish distances. Per-group values apply to both sides. Keep in sync with
// PARAM_NAMES in scripts/Motion/mpc_bridge.py.
enum ParamIndex {
    PARAM_MOTOR_A,
    PARAM_MOTOR_B,
    PARAM_P_X,
    PARAM_P_Y,
    PARAM_P_THETA,
    PARAM_Q_U,
    PARAM_Q_ZERO_MULT,
    PARAM_Q_FINAL_MULT,
    PARAM_P_FINAL_MULT,
    PARAM_V_MAX,
    PARAM_DELTA_U_MAX,
    PARAM_DELTA_U_MIN,
    PARAM_X_FIELD_MAX,
    PARAM_Y_FIELD_MAX,
    PARAM_OMEGA_WHEEL_MAX,
    PARAM_A_MAX,
    PARAM_A_LAT_MAX,
    PARAM_PATH_SEARCH_AHEAD,
    PARAM_END_TOLERANCE,
    PARAM_COUNT,
};

// MPC keeps its last QP and its reference private. Naming a private member is allowed in an
// explicit template instantiation, so this reaches them without changing robot-core: the
// constraints are only read, and the reference is only rebuilt with overridden limits.
template <typename Tag, typename Tag::type Member>
struct PrivateAccess {
    friend typename Tag::type privateMember(Tag) { return Member; }
};

constexpr int CONTROL_HORIZON = static_cast<int>(MPC_CONTROL_HORIZON);
constexpr int PREDICTION_HORIZON = static_cast<int>(MPC_PREDICTION_HORIZON);
constexpr int INPUT_COUNT = static_cast<int>(MPC::m_inputs) * CONTROL_HORIZON;
// rows of G*U <= b in MPCController::assembleConstraints order: slew, voltage and battery
// (2 * INPUT_COUNT rows each), then field position (4 * F) and wheel speed (2 * groups * F)
constexpr int CONSTRAINT_ROWS = static_cast<int>(MPC::n_constr);

struct SolverTag {
    using type = OSQPSolver* MPC::*;
    friend type privateMember(SolverTag);
};
struct ConstraintMatrixTag {
    using type = Eigen::Matrix<double, CONSTRAINT_ROWS, INPUT_COUNT> MPC::*;
    friend type privateMember(ConstraintMatrixTag);
};
struct ConstraintBoundTag {
    using type = Eigen::Matrix<double, CONSTRAINT_ROWS, 1> MPC::*;
    friend type privateMember(ConstraintBoundTag);
};
template struct PrivateAccess<SolverTag, &MPC::m_solver>;
template struct PrivateAccess<ConstraintMatrixTag, &MPC::m_G>;
template struct PrivateAccess<ConstraintBoundTag, &MPC::m_b>;

using Reference = MPCReference<RobotDrive, MPC_PREDICTION_HORIZON>;
struct ReferenceTag {
    using type = Reference MPC::*;
    friend type privateMember(ReferenceTag);
};
struct ReferenceParamsTag {
    using type = Reference::Params Reference::*;
    friend type privateMember(ReferenceParamsTag);
};
template struct PrivateAccess<ReferenceTag, &MPC::m_reference>;
template struct PrivateAccess<ReferenceParamsTag, &Reference::m_params>;

// Everything the bridge runs with: constants.h's values unless overridden.
struct Settings {
    MPC::Params mpc;
    double aMax = MPC_A_MAX;
    double aLatMax = MPC_A_LAT_MAX;
    double pathSearchAhead = PATH_SEARCH_AHEAD;
    double endTolerance = END_TOLERANCE;
};

// A fresh MPC running settings. MPC builds its reference (and the reference its VelocityProfile)
// from robot-core's a_max and a_lat_max, so the reference is rebuilt with the bridge's.
static std::unique_ptr<MPC> makeMpc(const Settings& settings) {
    auto mpc = std::make_unique<MPC>(settings.mpc);
    Reference& reference = (*mpc).*privateMember(ReferenceTag{});
    Reference::Params params = reference.*privateMember(ReferenceParamsTag{});
    // untouched unless overridden, so robot-core's values run robot-core's own reference
    if (params.a_max != settings.aMax || params.a_lat_max != settings.aLatMax) {
        params.a_max = settings.aMax;
        params.a_lat_max = settings.aLatMax;
        reference = Reference(params);
    }
    return mpc;
}

struct Bridge {
    std::vector<ALS_Path> paths;
    std::vector<PathFlag> flags;
    Pose startPose{0.0, 0.0, 0.0};

    Settings settings;
    std::unique_ptr<MPC> mpc = makeMpc(settings);
    const ALS_Path* path = nullptr;
    PathFlag flag = PathFlag::FORWARDS;
    std::size_t currentSampleIdx = 0;
    bool finished = true;
    // PathFollower's m_driveStopped: the next set_path resets fully instead of continuing from
    // the last command
    bool driveStopped = true;
    // the last mpc_bridge_step solved, so its constraints can be read
    bool solved = false;
};

static void settingsToArray(const Settings& settings, double* values) {
    const MPC::Params& p = settings.mpc;
    values[PARAM_MOTOR_A] = p.a[0];
    values[PARAM_MOTOR_B] = p.b[0];
    values[PARAM_P_X] = p.p_x;
    values[PARAM_P_Y] = p.p_y;
    values[PARAM_P_THETA] = p.p_theta;
    values[PARAM_Q_U] = p.q_u;
    values[PARAM_Q_ZERO_MULT] = p.q_zero_multiplier;
    values[PARAM_Q_FINAL_MULT] = p.q_final_multiplier;
    values[PARAM_P_FINAL_MULT] = p.p_final_multiplier;
    values[PARAM_V_MAX] = p.V_max;
    values[PARAM_DELTA_U_MAX] = p.delta_u_max[0];
    values[PARAM_DELTA_U_MIN] = p.delta_u_min[0];
    values[PARAM_X_FIELD_MAX] = p.x_field_max;
    values[PARAM_Y_FIELD_MAX] = p.y_field_max;
    values[PARAM_OMEGA_WHEEL_MAX] = p.omega_motor_max[0];
    values[PARAM_A_MAX] = settings.aMax;
    values[PARAM_A_LAT_MAX] = settings.aLatMax;
    values[PARAM_PATH_SEARCH_AHEAD] = settings.pathSearchAhead;
    values[PARAM_END_TOLERANCE] = settings.endTolerance;
}

static void arrayToSettings(const double* values, Settings& settings) {
    MPC::Params& p = settings.mpc;
    p.a.fill(values[PARAM_MOTOR_A]);
    p.b.fill(values[PARAM_MOTOR_B]);
    p.p_x = values[PARAM_P_X];
    p.p_y = values[PARAM_P_Y];
    p.p_theta = values[PARAM_P_THETA];
    p.q_u = values[PARAM_Q_U];
    p.q_zero_multiplier = values[PARAM_Q_ZERO_MULT];
    p.q_final_multiplier = values[PARAM_Q_FINAL_MULT];
    p.p_final_multiplier = values[PARAM_P_FINAL_MULT];
    p.V_max = values[PARAM_V_MAX];
    p.delta_u_max.fill(values[PARAM_DELTA_U_MAX]);
    p.delta_u_min.fill(values[PARAM_DELTA_U_MIN]);
    p.x_field_max = values[PARAM_X_FIELD_MAX];
    p.y_field_max = values[PARAM_Y_FIELD_MAX];
    p.omega_motor_max.fill(values[PARAM_OMEGA_WHEEL_MAX]);
    settings.aMax = values[PARAM_A_MAX];
    settings.aLatMax = values[PARAM_A_LAT_MAX];
    settings.pathSearchAhead = values[PARAM_PATH_SEARCH_AHEAD];
    settings.endTolerance = values[PARAM_END_TOLERANCE];
}

// Writes the values this build has from constants.h (PARAM_COUNT values, ParamIndex order).
// Returns the number written, or -1 if capacity is too small.
BRIDGE_API int mpc_bridge_default_params(double* values, int capacity) {
    if (capacity < PARAM_COUNT) {
        return BRIDGE_ERROR;
    }
    settingsToArray(Settings(), values);
    return PARAM_COUNT;
}

// The horizons MPC was compiled with (steps). They size its matrices, so can't be overridden.
BRIDGE_API void mpc_bridge_horizons(int* control, int* prediction) {
    *control = CONTROL_HORIZON;
    *prediction = PREDICTION_HORIZON;
}

// Loads every path in a JerryIO file. Returns null if the file has no paths.
BRIDGE_API Bridge* mpc_bridge_create(const char* pathFile) {
    auto bridge = std::make_unique<Bridge>();
    bridge->paths = Path::buildAllPathsFromJerryIO(pathFile, bridge->startPose, bridge->flags);
    if (bridge->paths.empty()) {
        std::fprintf(stderr, "[MPC bridge] no paths loaded from %s\n", pathFile);
        return nullptr;
    }
    return bridge.release();
}

BRIDGE_API void mpc_bridge_destroy(Bridge* bridge) {
    delete bridge;
}

BRIDGE_API int mpc_bridge_path_count(const Bridge* bridge) {
    return static_cast<int>(bridge->paths.size());
}

// The file's starting pose: the first point of the first path, facing the file's heading.
BRIDGE_API void mpc_bridge_start_pose(const Bridge* bridge, double* x, double* y, double* theta) {
    *x = bridge->startPose.x;
    *y = bridge->startPose.y;
    *theta = bridge->startPose.theta;
}

// Number of spline samples in a path, or -1 for a bad index.
BRIDGE_API int mpc_bridge_sample_count(const Bridge* bridge, int index) {
    if (index < 0 || index >= static_cast<int>(bridge->paths.size())) {
        return BRIDGE_ERROR;
    }
    return static_cast<int>(bridge->paths[index].getSamples().size());
}

// Copies up to capacity of a path's spline samples (x, y in inches, v in the file's speed
// units): the exact points the MPC follows, for drawing. Returns the number copied, or -1.
BRIDGE_API int mpc_bridge_samples(const Bridge* bridge, int index, double* x, double* y,
                                  double* v, int capacity) {
    if (index < 0 || index >= static_cast<int>(bridge->paths.size())) {
        return BRIDGE_ERROR;
    }
    const std::vector<Sample>& samples = bridge->paths[index].getSamples();
    const int count = std::min(capacity, static_cast<int>(samples.size()));
    for (int i = 0; i < count; i++) {
        x[i] = samples[i].x;
        y[i] = samples[i].y;
        v[i] = samples[i].v;
    }
    return count;
}

// The speed (in/s) robot-core's reference plans at each of a path's spline samples: its own
// VelocityProfile, built as the reference builds it for a robot starting the path from rest, with
// the bridge's (maybe overridden) motor model and limits. Writes up to capacity values. Returns
// the number written, or -1 for a bad index.
BRIDGE_API int mpc_bridge_reference_speeds(const Bridge* bridge, int index, double* speeds, int capacity) {
    if (index < 0 || index >= static_cast<int>(bridge->paths.size())) {
        return BRIDGE_ERROR;
    }
    const ALS_Path& path = bridge->paths[index];
    const Settings& settings = bridge->settings;
    VelocityProfile<RobotDrive> profile(VelocityProfile<RobotDrive>::Limits{
        settings.mpc.geom, settings.mpc.a, settings.mpc.b, settings.aMax, settings.aLatMax});
    profile.build(path, bridge->flags[index] == PathFlag::REVERSE, HeadingMode::TANGENT, 0.0, 0.0);
    if (!profile.valid()) {
        return BRIDGE_ERROR;
    }
    const std::vector<Sample>& samples = path.getSamples();
    const int count = std::min(capacity, static_cast<int>(samples.size()));
    for (int i = 0; i < count; i++) {
        speeds[i] = profile.vAt(profile.timeAtS(samples[i].s));
    }
    return count;
}

// The path point the follower last matched the robot to (in, field frame): the closest-point
// search in mpc_bridge_step, run on the delay-compensated pose. Returns 0, or -1 with no path.
BRIDGE_API int mpc_bridge_closest_point(const Bridge* bridge, double* x, double* y) {
    if (!bridge->path || bridge->path->getSamples().empty()) {
        return BRIDGE_ERROR;
    }
    const std::vector<Sample>& samples = bridge->path->getSamples();
    const Sample& closest = samples[std::min(bridge->currentSampleIdx, samples.size() - 1)];
    *x = closest.x;
    *y = closest.y;
    return 0;
}

// The path at the point the follower last matched the robot to, for scoring runs: the path's
// heading there (rad, Pose convention), its signed curvature (1/in), how far along the path that
// point is (0 to 1), and whether the path is driven in reverse (then the robot faces the path
// heading + pi). Returns 0, or -1 with no path.
BRIDGE_API int mpc_bridge_tracking(const Bridge* bridge, double* heading, double* curvature,
                                   double* progress, int* reversed) {
    if (!bridge->path || bridge->path->getSamples().empty()) {
        return BRIDGE_ERROR;
    }
    const std::vector<Sample>& samples = bridge->path->getSamples();
    const Sample& closest = samples[std::min(bridge->currentSampleIdx, samples.size() - 1)];
    const double length = bridge->path->getTotalLength();
    *heading = closest.heading;
    *curvature = closest.curvature;
    *progress = length > 0.0 ? std::clamp(closest.s / length, 0.0, 1.0) : 1.0;
    *reversed = bridge->flag == PathFlag::REVERSE ? 1 : 0;
    return 0;
}

// Replaces the bridge's settings with values (PARAM_COUNT of them, ParamIndex order), building a
// fresh MPC. Call before mpc_bridge_set_path. Returns 0, or -1 for a wrong count.
BRIDGE_API int mpc_bridge_set_params(Bridge* bridge, const double* values, int count) {
    if (count != PARAM_COUNT) {
        return BRIDGE_ERROR;
    }
    arrayToSettings(values, bridge->settings);
    bridge->mpc = makeMpc(bridge->settings);
    bridge->driveStopped = true;
    bridge->solved = false;
    return 0;
}

// The last solve's constraints, one row each of G*U <= b in MPCController::assembleConstraints
// order: lhs = (G*U)_i for the solved voltages U, rhs = b_i, dual = OSQP's multiplier (positive
// while the row holds the solution back). Also writes U itself (stage by stage, left then right)
// when inputs isn't null. Returns the row count, or -1 if the last step didn't solve or a
// capacity is too small.
BRIDGE_API int mpc_bridge_constraints(const Bridge* bridge, double* lhs, double* rhs, double* dual,
                                      int capacity, double* inputs, int inputCapacity) {
    const MPC& mpc = *bridge->mpc;
    const OSQPSolver* solver = mpc.*privateMember(SolverTag{});
    if (!bridge->solved || !solver || capacity < CONSTRAINT_ROWS ||
        (inputs && inputCapacity < INPUT_COUNT)) {
        return BRIDGE_ERROR;
    }
    const auto& G = mpc.*privateMember(ConstraintMatrixTag{});
    const auto& b = mpc.*privateMember(ConstraintBoundTag{});
    Eigen::Matrix<double, INPUT_COUNT, 1> U;
    for (int i = 0; i < INPUT_COUNT; i++) {
        U(i) = solver->solution->x[i];
    }
    const Eigen::Matrix<double, CONSTRAINT_ROWS, 1> GU = G * U;
    for (int i = 0; i < CONSTRAINT_ROWS; i++) {
        lhs[i] = GU(i);
        rhs[i] = b(i);
        dual[i] = solver->solution->y[i];
    }
    if (inputs) {
        for (int i = 0; i < INPUT_COUNT; i++) {
            inputs[i] = U(i);
        }
    }
    return CONSTRAINT_ROWS;
}

// Starts following a path (PathFollower::setPath): a full reset if the drive is stopped,
// otherwise the MPC continues from the command the drive is still applying. Returns 0, or -1
// for a bad index.
BRIDGE_API int mpc_bridge_set_path(Bridge* bridge, int index) {
    if (index < 0 || index >= static_cast<int>(bridge->paths.size())) {
        return BRIDGE_ERROR;
    }
    bridge->path = &bridge->paths[index];
    bridge->flag = bridge->flags[index];
    bridge->currentSampleIdx = 0;
    bridge->finished = false;
    bridge->solved = false;
    if (bridge->driveStopped) {
        bridge->mpc->reset();
    }
    else {
        bridge->mpc->startPath();
    }
    return 0;
}

// The caller stopped the drive (PathFollower::stop): the next set_path resets fully.
BRIDGE_API void mpc_bridge_stop(Bridge* bridge) {
    bridge->driveStopped = true;
}

// One control step (PathFollower::step). Writes the drive voltages (V), the distance left
// along the path (in), and how far the measured pose is from the closest path sample (in).
// Returns BRIDGE_RUNNING, BRIDGE_SOLVE_FAILED (0 V this step), BRIDGE_FINISHED (path done; like
// robot-core, the drive isn't stopped, so the next path continues from the last command) or
// BRIDGE_ERROR (no path set).
//
// omegaLeft/omegaRight are the measured wheel speeds and age is how old they are (s). The MPC
// predicts the robot forward by that age plus MPC_COMMAND_DELAY, so the caller must apply the
// returned voltages MPC_COMMAND_DELAY after this call.
BRIDGE_API int mpc_bridge_step(Bridge* bridge, double x, double y, double theta,
                               double omegaLeft, double omegaRight, double batteryVolts, double age,
                               double* vLeft, double* vRight, double* distanceLeft, double* offPath) {
    *vLeft = 0.0;
    *vRight = 0.0;
    *distanceLeft = 0.0;
    *offPath = 0.0;
    bridge->solved = false;
    if (!bridge->path) {
        return BRIDGE_ERROR;
    }
    const ALS_Path& path = *bridge->path;
    if (bridge->finished || !path.isValid() || path.getSamples().empty()) {
        bridge->finished = true;
        return BRIDGE_FINISHED;
    }

    DriveState drive;
    drive.omega[0] = omegaLeft;
    drive.omega[1] = omegaRight;
    drive.batteryVolts = batteryVolts;
    drive.age = age;
    Pose currentPose{x, y, theta};
    bridge->mpc->predict(currentPose, drive);

    // only search a short way ahead
    const std::vector<Sample>& samples = path.getSamples();
    const double searchLimit = samples[std::min(bridge->currentSampleIdx, samples.size() - 1)].s + bridge->settings.pathSearchAhead;
    std::size_t searchEnd = bridge->currentSampleIdx;
    while (searchEnd < samples.size() && samples[searchEnd].s <= searchLimit) {
        searchEnd++;
    }
    bridge->currentSampleIdx = path.findClosestSampleIndex({currentPose.x, currentPose.y}, bridge->currentSampleIdx, searchEnd);

    if (bridge->currentSampleIdx >= samples.size()) {
        std::fprintf(stderr, "[MPC bridge] sample index %zu out of bounds (size %zu)\n", bridge->currentSampleIdx, samples.size());
        bridge->finished = true;
        return BRIDGE_FINISHED;
    }

    const Sample& closest = samples[bridge->currentSampleIdx];
    *distanceLeft = path.getTotalLength() - closest.s;
    *offPath = std::hypot(x - closest.x, y - closest.y);
    if (*distanceLeft < bridge->settings.endTolerance) {
        bridge->finished = true;
        return BRIDGE_FINISHED;
    }

    // compute returns mV per group in voltage mode, and 0 V after a failed solve
    const DriveCommand command = bridge->mpc->compute(currentPose, drive, path, bridge->currentSampleIdx, bridge->flag);
    if (command.input != ControlMode::INPUT_VOLTAGE) {
        std::fprintf(stderr, "[MPC bridge] controller returned velocities, expected voltages\n");
        return BRIDGE_ERROR;
    }
    // the drive is running a command again
    bridge->driveStopped = false;
    *vLeft = command.value[0] / 1000.0;
    *vRight = command.value[1] / 1000.0;
    // a failed solve returns exactly 0 V on both sides; a real solve practically never does
    if (command.value[0] == 0.0 && command.value[1] == 0.0) {
        return BRIDGE_SOLVE_FAILED;
    }
    bridge->solved = true;
    return BRIDGE_RUNNING;
}
