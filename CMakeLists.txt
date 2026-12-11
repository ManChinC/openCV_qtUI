cmake_minimum_required(VERSION 3.16)

project(OpenCV_qtUI VERSION 0.1 LANGUAGES CXX)

set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)
find_package(OpenCV REQUIRED)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    PATH_SUFFIXES aarch64-linux-gnu x86_64-linux-gnu
)
find_library(TENSORRT_LIBRARY NAMES nvinfer)
find_path(TENSORRT_ONNX_PARSER_INCLUDE_DIR NvOnnxParser.h
    PATH_SUFFIXES aarch64-linux-gnu x86_64-linux-gnu
)

find_library(TENSORRT_ONNX_PARSER_LIBRARY NAMES nvonnxparser)
find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h
    PATHS /usr/local/cuda/include
)
find_library(CUDART_LIBRARY NAMES cudart
    PATHS /usr/local/cuda/lib64
          "/usr/local/cuda/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/lib"
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY OR
   NOT TENSORRT_ONNX_PARSER_INCLUDE_DIR OR NOT TENSORRT_ONNX_PARSER_LIBRARY OR
   NOT CUDA_INCLUDE_DIR OR NOT CUDART_LIBRARY)
    message(FATAL_ERROR "TensorRT and CUDA development files are required")
endif()

set(QDEEP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/models/qdeep_l4t-t36-4_203_9_5_2")
set(QDEEP_INCLUDE_DIR "${QDEEP_ROOT}/include")
set(QDEEP_LIBRARY_DIR "${QDEEP_ROOT}/lib")
set(QDEEP_RUNTIME_DIR "${QDEEP_ROOT}/bin")

if(NOT EXISTS "${QDEEP_INCLUDE_DIR}/QDEEP.H")
    message(FATAL_ERROR "QDEEP header not found: ${QDEEP_INCLUDE_DIR}/QDEEP.H")
endif()

find_library(QDEEP_LIBRARY
    NAMES QDEEP
    PATHS "${QDEEP_LIBRARY_DIR}"
    NO_DEFAULT_PATH
)
if(NOT QDEEP_LIBRARY)
    message(FATAL_ERROR "QDEEP library not found in ${QDEEP_LIBRARY_DIR}")
endif()
find_library(QDEEP_LICENSE_LIBRARY
    NAMES qcap2_lic
    PATHS "${QDEEP_RUNTIME_DIR}"
    NO_DEFAULT_PATH
)
if(NOT QDEEP_LICENSE_LIBRARY)
    message(FATAL_ERROR "QDEEP license library not found in ${QDEEP_RUNTIME_DIR}")
endif()
set(PROJECT_SOURCES
        src/main.cpp
        src/mainwindow.cpp
        src/mainwindow.h
        src/detection.h
        src/detectors/qdeep_detector.h
        src/detectors/qdeep_detector.cpp
        src/detectors/yolo_onnx_detector.h
        src/detectors/yolo_onnx_detector.cpp
        src/detectors/model_catalog.h
        src/detectors/model_catalog.cpp
        src/detectors/tensorRT_detector.h
        src/detectors/tensorRT_detector.cpp
        src/tensorrt_engine_builder.h
        src/tensorrt_engine_builder.cpp
        ui/mainwindow.ui
)

if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
    qt_add_executable(OpenCV_qtUI
        MANUAL_FINALIZATION
        ${PROJECT_SOURCES}
    )

# Define target properties for Android with Qt 6 as:
#    set_property(TARGET OpenCV_project APPEND PROPERTY QT_ANDROID_PACKAGE_SOURCE_DIR
#                 ${CMAKE_CURRENT_SOURCE_DIR}/android)
# For more information, see https://doc.qt.io/qt-6/qt-add-executable.html#target-creation
else()
    if(ANDROID)
        add_library(OpenCV_qtUI SHARED
            ${PROJECT_SOURCES}
        )
# Define properties for Android with Qt 5 after find_package() calls as:
#    set(ANDROID_PACKAGE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/android")
    else()
        add_executable(OpenCV_qtUI
            ${PROJECT_SOURCES}
        )
    endif()
endif()

if(UNIX AND NOT APPLE)
    set_target_properties(OpenCV_qtUI PROPERTIES
        OUTPUT_NAME "OpenCV_qtUI.bin"
    )
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/QDEEP.OD.TINY.PERSON.V10N.CFG"
    "${CMAKE_BINARY_DIR}/QDEEP.OD.TINY.PERSON.V10N.CFG" COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/QDEEP.OD.TINY.PERSON.V10N.WEIGHTS"
    "${CMAKE_BINARY_DIR}/QDEEP.OD.TINY.PERSON.V10N.WEIGHTS" COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/config/model_catalog.json"
    "${CMAKE_BINARY_DIR}/model_catalog.json" COPYONLY
)

target_include_directories(OpenCV_qtUI PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/detectors"
    "${QDEEP_INCLUDE_DIR}"
    "${TENSORRT_INCLUDE_DIR}"
    "${TENSORRT_ONNX_PARSER_INCLUDE_DIR}"
    "${CUDA_INCLUDE_DIR}"
)
set_property(TARGET OpenCV_qtUI PROPERTY
    AUTOUIC_SEARCH_PATHS "${CMAKE_CURRENT_SOURCE_DIR}/ui"
)
target_link_libraries(OpenCV_qtUI PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    ${OpenCV_LIBS}
    "${QDEEP_LIBRARY}"
    "${TENSORRT_LIBRARY}"
    "${TENSORRT_ONNX_PARSER_LIBRARY}"
    "${CUDART_LIBRARY}"
)
if(UNIX AND NOT APPLE)
    target_link_libraries(OpenCV_qtUI PRIVATE
        "-Wl,--no-as-needed"
        "${QDEEP_LICENSE_LIBRARY}"
        "-Wl,--as-needed"
    )
    target_link_options(OpenCV_qtUI PRIVATE "LINKER:--disable-new-dtags")
endif()
set_target_properties(OpenCV_qtUI PROPERTIES
    BUILD_RPATH
        "$ORIGIN/../models/qdeep_l4t-t36-4_203_9_5_2/lib;$ORIGIN/../models/qdeep_l4t-t36-4_203_9_5_2/bin"
)

set_target_properties(OpenCV_qtUI PROPERTIES
    ${BUNDLE_ID_OPTION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    MACOSX_BUNDLE TRUE
    WIN32_EXECUTABLE TRUE
)


option(BUILD_DETECTOR_BENCHMARK "Build standalone detector benchmark" OFF)



if(BUILD_DETECTOR_BENCHMARK)
    find_path(RAPIDJSON_INCLUDE_DIR
        NAMES rapidjson/writer.h
    )

    if(NOT RAPIDJSON_INCLUDE_DIR)
        message(FATAL_ERROR "RapidJSON headers not found")
    endif()

    add_executable(detector_benchmark
        benchmarks/detector_benchmark.cpp
        benchmarks/benchmark_runner.cpp
        src/detectors/tensorRT_detector.cpp
        src/detectors/qdeep_detector.cpp
    )

    target_include_directories(detector_benchmark PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/detectors"
        "${QDEEP_INCLUDE_DIR}"

        "${TENSORRT_INCLUDE_DIR}"
        "${CUDA_INCLUDE_DIR}"
        "${RAPIDJSON_INCLUDE_DIR}"
    )

    target_link_libraries(detector_benchmark PRIVATE
        ${OpenCV_LIBS}
        "${TENSORRT_LIBRARY}"
        "${CUDART_LIBRARY}"
        "${QDEEP_LIBRARY}"
    )

    if(UNIX AND NOT APPLE)
        target_link_libraries(detector_benchmark PRIVATE
            "-Wl,--no-as-needed"
            "${QDEEP_LICENSE_LIBRARY}"
            "-Wl,--as-needed"
        )
        set_target_properties(detector_benchmark PROPERTIES
            BUILD_RPATH "${QDEEP_LIBRARY_DIR};${QDEEP_RUNTIME_DIR}"
        )
        target_link_options(detector_benchmark PRIVATE
            "LINKER:--disable-new-dtags"
        )
    endif()

endif()


include(GNUInstallDirs)
install(TARGETS OpenCV_qtUI
    BUNDLE DESTINATION .
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(OpenCV_qtUI)
endif()

if(UNIX AND NOT APPLE)
    file(WRITE
        "${CMAKE_BINARY_DIR}/OpenCV_qtUI"
        [=[#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
QDEEP_ROOT="$SCRIPT_DIR/../models/qdeep_l4t-t36-4_203_9_5_2"
export LD_LIBRARY_PATH="$QDEEP_ROOT/lib:$QDEEP_ROOT/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$SCRIPT_DIR/OpenCV_qtUI.bin" "$@"
]=]
    )
    add_custom_target(OpenCV_qtUI_launcher ALL
        COMMAND chmod +x "${CMAKE_BINARY_DIR}/OpenCV_qtUI"
        DEPENDS OpenCV_qtUI
        VERBATIM
    )
endif()
