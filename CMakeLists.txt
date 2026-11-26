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

set(PROJECT_SOURCES
        src/main.cpp
        src/mainwindow.cpp
        src/mainwindow.h
        src/detection.h
        src/object_detector.h
        src/detectors/qdeep_detector.h
        src/detectors/qdeep_detector.cpp
        src/detectors/yolo_onnx_detector.h
        src/detectors/yolo_onnx_detector.cpp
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

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/QDEEP.OD.TINY.PERSON.V10N.CFG"
    "${CMAKE_BINARY_DIR}/QDEEP.OD.TINY.PERSON.V10N.CFG" COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/QDEEP.OD.TINY.PERSON.V10N.WEIGHTS"
    "${CMAKE_BINARY_DIR}/QDEEP.OD.TINY.PERSON.V10N.WEIGHTS" COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/coco.names"
    "${CMAKE_BINARY_DIR}/coco.names" COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/models/yolov8n.onnx"
    "${CMAKE_BINARY_DIR}/yolov8n.onnx" COPYONLY
)

target_include_directories(OpenCV_qtUI PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/detectors"
    "${QDEEP_INCLUDE_DIR}"
)
set_property(TARGET OpenCV_qtUI PROPERTY
    AUTOUIC_SEARCH_PATHS "${CMAKE_CURRENT_SOURCE_DIR}/ui"
)
target_link_libraries(OpenCV_qtUI PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    ${OpenCV_LIBS}
    "${QDEEP_LIBRARY}"
)
set_target_properties(OpenCV_qtUI PROPERTIES
    BUILD_RPATH "${QDEEP_LIBRARY_DIR};${QDEEP_RUNTIME_DIR}"
)

# Qt for iOS sets MACOSX_BUNDLE_GUI_IDENTIFIER automatically since Qt 6.1.
# If you are developing for iOS or macOS you should consider setting an
# explicit, fixed bundle identifier manually though.
if(${QT_VERSION} VERSION_LESS 6.1.0)
  set(BUNDLE_ID_OPTION MACOSX_BUNDLE_GUI_IDENTIFIER com.example.OpenCV_qtUI)
endif()
set_target_properties(OpenCV_qtUI PROPERTIES
    ${BUNDLE_ID_OPTION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    MACOSX_BUNDLE TRUE
    WIN32_EXECUTABLE TRUE
)

include(GNUInstallDirs)
install(TARGETS OpenCV_qtUI
    BUNDLE DESTINATION .
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(OpenCV_qtUI)
endif()
