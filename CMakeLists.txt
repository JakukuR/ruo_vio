cmake_minimum_required(VERSION 3.16)
project(r680_vio VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(R680_VIO_BUILD_TESTS "Build GoogleTest unit and integration tests" ON)
option(R680_VIO_BUILD_APPS "Build offline CLI dataset runner" ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d features2d dnn)
find_package(g2o REQUIRED)
find_package(yaml-cpp REQUIRED)
if(NOT TARGET yaml-cpp::yaml-cpp AND TARGET yaml-cpp)
  add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()
find_package(fmt REQUIRED)
find_package(Threads REQUIRED)

# Sophus is header-only in /usr/local/include/sophus on this workstation.
find_path(SOPHUS_INCLUDE_DIR NAMES sophus/se3.hpp PATHS /usr/local/include /usr/include REQUIRED)

add_library(r680_vio_core STATIC
  src/common/config.cpp
  src/common/camera_model.cpp
  src/imu/preintegrator.cpp
  src/imu/conditioner.cpp
  src/frontend/optical_flow.cpp
  src/frontend/hfnet_frontend.cpp
  src/frontend/hf_direct.cpp
  src/frontend/local_feature_matcher.cpp
  src/frontend/edge_aligner.cpp
  src/backend/cabin_monitor.cpp
  src/backend/cabin_trial.cpp
  src/backend/initializer.cpp
  src/backend/safety_guard.cpp
  src/backend/landmark_geometry.cpp
  src/backend/metric_consistency.cpp
  src/backend/factor_probe.cpp
  src/backend/sliding_window.cpp
  src/loop/feature_net.cpp
  src/loop/hfnet_model.cpp
  src/loop/onnx_backend.cpp
  src/loop/pose_graph.cpp
  src/vio_system.cpp
)

add_library(r680_vio::core ALIAS r680_vio_core)

target_include_directories(r680_vio_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${SOPHUS_INCLUDE_DIR}
)

target_link_libraries(r680_vio_core
  PUBLIC
    Eigen3::Eigen
    opencv_core
    opencv_imgproc
    opencv_calib3d
    opencv_features2d
    opencv_dnn
    g2o::core
    g2o::types_slam3d
    g2o::solver_eigen
    yaml-cpp::yaml-cpp
    fmt::fmt
    Threads::Threads
)

# Compile the X5 backend only when the native DNN SDK is present.
find_path(R680_HBDNN_INCLUDE dnn/hb_dnn.h)
find_library(R680_HBDNN_LIBRARY NAMES dnn)
if(R680_HBDNN_INCLUDE AND R680_HBDNN_LIBRARY)
  target_sources(r680_vio_core PRIVATE src/loop/hfnet_bpu.cpp)
  target_include_directories(r680_vio_core SYSTEM PRIVATE "${R680_HBDNN_INCLUDE}")
  target_link_libraries(r680_vio_core PRIVATE "${R680_HBDNN_LIBRARY}")
  set_property(SOURCE src/loop/hfnet_model.cpp APPEND PROPERTY COMPILE_DEFINITIONS R680_HAVE_HBDNN)
endif()

set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional ONNX Runtime SDK for the published HFNet-SLAM model")
if(ONNXRUNTIME_ROOT)
  list(APPEND CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(ORT_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_include_directories(r680_vio_core SYSTEM PRIVATE "${ORT_INCLUDE}")
  target_link_libraries(r680_vio_core PRIVATE "${ORT_LIBRARY}")
  target_compile_definitions(r680_vio_core PRIVATE R680_HAVE_ORT)
endif()

target_compile_features(r680_vio_core PUBLIC cxx_std_20)

target_compile_options(r680_vio_core
  PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wno-unused-parameter
)

if(R680_VIO_BUILD_APPS)
  add_executable(r680_vio_euroc_runner apps/euroc_runner.cpp)
  target_link_libraries(r680_vio_euroc_runner
    PRIVATE
      r680_vio::core
      opencv_imgcodecs
  )
  target_compile_options(r680_vio_euroc_runner PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(vio_las2_runner apps/vio_las2_runner.cpp)
  target_link_libraries(vio_las2_runner
    PRIVATE
      r680_vio::core
      yaml-cpp::yaml-cpp
  )
  target_compile_options(vio_las2_runner PRIVATE -Wall -Wextra -Wpedantic)

  set(RTABMAP_ROOT "" CACHE PATH "Optional RTAB-Map SDK root for r680_vio_rtabmap_runner")
  if(RTABMAP_ROOT)
    find_path(RTABMAP_INCLUDE_DIR rtabmap/core/Rtabmap.h
      HINTS "${RTABMAP_ROOT}/include/rtabmap-0.23" "${RTABMAP_ROOT}/include")
    find_library(RTABMAP_CORE_LIB rtabmap_core
      HINTS "${RTABMAP_ROOT}/lib" "${RTABMAP_ROOT}/lib/x86_64-linux-gnu" "${RTABMAP_ROOT}/lib/aarch64-linux-gnu")
    find_library(RTABMAP_UTILITE_LIB rtabmap_utilite
      HINTS "${RTABMAP_ROOT}/lib" "${RTABMAP_ROOT}/lib/x86_64-linux-gnu" "${RTABMAP_ROOT}/lib/aarch64-linux-gnu")
    if(RTABMAP_INCLUDE_DIR AND RTABMAP_CORE_LIB AND RTABMAP_UTILITE_LIB)
      find_package(PCL QUIET COMPONENTS common)
      find_library(OCTOMAP_LIB octomap HINTS "${RTABMAP_ROOT}/lib" "${RTABMAP_ROOT}/lib/aarch64-linux-gnu")
      add_executable(r680_vio_rtabmap_runner apps/rtabmap_runner.cpp)
      add_executable(live_runner apps/live_runner.cpp)
      foreach(runner IN ITEMS r680_vio_rtabmap_runner live_runner)
        target_include_directories(${runner} PRIVATE
          ${RTABMAP_INCLUDE_DIR}
          ${PCL_INCLUDE_DIRS}
        )
        target_link_libraries(${runner}
          PRIVATE
            r680_vio::core
            ${RTABMAP_CORE_LIB}
            ${RTABMAP_UTILITE_LIB}
            ${PCL_LIBRARIES}
            ${OCTOMAP_LIB}
            opencv_imgcodecs
            opencv_calib3d
            opencv_imgproc
        )
        set(_rtabmap_rpath "${RTABMAP_ROOT}/lib;${RTABMAP_ROOT}/lib/aarch64-linux-gnu;${RTABMAP_ROOT}/lib/x86_64-linux-gnu")
        if(ONNXRUNTIME_ROOT)
          list(APPEND _rtabmap_rpath "${ONNXRUNTIME_ROOT}/lib")
        endif()
        set_target_properties(${runner} PROPERTIES
          BUILD_RPATH "${_rtabmap_rpath}"
        )
      endforeach()
    else()
      message(WARNING "RTABMAP_ROOT=${RTABMAP_ROOT} specified but RTAB-Map headers/libs not found")
    endif()
  endif()
endif()

if(R680_VIO_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)

  function(r680_vio_add_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name}
      PRIVATE
        r680_vio::core
        GTest::gtest
        GTest::gtest_main
    )
    target_compile_definitions(${target_name} PRIVATE
      R680_VIO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${target_name} COMMAND ${target_name})
  endfunction()

  r680_vio_add_test(test_camera_model tests/test_camera_model.cpp)
  r680_vio_add_test(test_preintegrator tests/test_preintegrator.cpp)
  r680_vio_add_test(test_optical_flow tests/test_optical_flow.cpp)
  r680_vio_add_test(test_hfnet_frontend tests/test_hfnet_frontend.cpp)
  r680_vio_add_test(test_hybrid_frontend tests/test_hybrid_frontend.cpp)
  r680_vio_add_test(test_edge_aligner tests/test_edge_aligner.cpp)
  r680_vio_add_test(test_safety_guard tests/test_safety_guard.cpp)
  r680_vio_add_test(test_feature_net tests/test_feature_net.cpp)
  r680_vio_add_test(test_pose_graph tests/test_pose_graph.cpp)
  r680_vio_add_test(test_track_qr tests/test_track_qr.cpp)
  r680_vio_add_test(test_vio_pipeline tests/test_vio_pipeline.cpp)
  add_executable(check_conditional_nees EXCLUDE_FROM_ALL tests/check_conditional_nees.cpp)
  target_link_libraries(check_conditional_nees PRIVATE r680_vio::core)
  add_executable(check_patch_noise EXCLUDE_FROM_ALL tests/check_patch_noise.cpp)
  target_link_libraries(check_patch_noise PRIVATE r680_vio::core opencv_imgcodecs)
endif()
