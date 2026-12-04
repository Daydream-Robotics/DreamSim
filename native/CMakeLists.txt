cmake_minimum_required(VERSION 3.18)

project(DreamSimNative LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# compile_commands.json for VS Code IntelliSense
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# robot-core's LiDAR mounts and robot-frame transform (LidarTransform) live in its driver library with the
# Slamtec SDK, which is off under add_subdirectory by default. The sim's LiDAR bridge needs the transform.
set(ROBOTCORE_BUILD_LIDAR_DRIVER ON CACHE BOOL "" FORCE)

# robot-core's portable libraries: robotcore_mpc (MPC/ALS), robotcore_lidar (LiDAR pipeline, static and
# local maps, needs yaml-cpp), robotcore_ekf (MockEkf), robotcore_lidar_driver (mounts, Slamtec SDK)
add_subdirectory(robotcore_mpc/third_party/robotcore/jetson-nano robotcore)
# MSVC only defines M_PI with _USE_MATH_DEFINES; robot-core sets it on robotcore_mpc only
# TODO(robot-core): set it on these targets there and drop this
if(MSVC)
    foreach(_target robotcore_lidar robotcore_ekf robotcore_lidar_driver)
        if(TARGET ${_target})
            target_compile_definitions(${_target} PUBLIC _USE_MATH_DEFINES)
        endif()
    endforeach()
endif()

# dumps ALS path samples from a JerryIO file as CSV (used by scripts/draw_als_path.py)
add_executable(als_dump tools/als_dump.cpp)
target_link_libraries(als_dump PRIVATE robotcore_mpc)

# robot-core MPC path following for the sim, loaded from Python with ctypes (scripts/Motion/mpc_bridge.py)
add_library(mpc_bridge SHARED tools/mpc_bridge.cpp)
target_link_libraries(mpc_bridge PRIVATE robotcore_mpc)
# robot-core LiDAR localization for the sim, loaded from Python with ctypes (scripts/Perception/Lidar/lidar_bridge.py)
add_library(lidar_bridge SHARED tools/lidar_bridge.cpp)
target_link_libraries(lidar_bridge PRIVATE robotcore_lidar robotcore_ekf robotcore_lidar_driver)
if(MSVC)
    target_compile_options(lidar_bridge PRIVATE /bigobj)
endif()

# put the DLLs next to als_dump in build/ rather than a subfolder
set_target_properties(mpc_bridge lidar_bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})