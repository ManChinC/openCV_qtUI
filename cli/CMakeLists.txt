cmake_minimum_required(VERSION 3.18)
project(detect_cli LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 原始碼在上一層（與 Qt 專案共用）
set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

find_package(OpenCV 4.8 REQUIRED)

add_executable(detect_cli
    detect_cli.cpp
    ${SRC_DIR}/yolo_utils.cpp
    ${SRC_DIR}/dnn_detector.cpp
)
target_include_directories(detect_cli PRIVATE ${SRC_DIR})
target_link_libraries(detect_cli PRIVATE ${OpenCV_LIBS})


option(USE_TENSORRT "Build TensorRT backend" ON)
if(USE_TENSORRT)
    find_package(CUDAToolkit REQUIRED)
    find_library(NVINFER_LIB nvinfer REQUIRED)
    find_path(NVINFER_INCLUDE NvInfer.h REQUIRED)
    target_sources(detect_cli PRIVATE ${SRC_DIR}/trt_detector.cpp)
    target_include_directories(detect_cli PRIVATE ${NVINFER_INCLUDE})
    target_compile_definitions(detect_cli PRIVATE USE_TENSORRT)
    target_link_libraries(detect_cli PRIVATE CUDA::cudart ${NVINFER_LIB})
endif()
