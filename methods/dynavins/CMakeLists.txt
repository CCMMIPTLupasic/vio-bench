# ROS-free build of the VINS-Fusion / DynaVINS estimator + camodocal camera models + the offline ASL runner.
# Configured by build.sh on a tree assembled from the pinned upstream sources (SRC = vins_estimator dir, CAM = camera_models).
cmake_minimum_required(VERSION 3.10)
project(vins_asl CXX)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -w")
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem program_options system)
file(GLOB CAM_SRC ${CAM}/src/camera_models/*.cc ${CAM}/src/gpl/*.cc)
file(GLOB_RECURSE EST_SRC ${SRC}/estimator/*.cpp ${SRC}/factor/*.cpp ${SRC}/initial/*.cpp ${SRC}/featureTracker/*.cpp ${SRC}/utility/utility.cpp)
add_executable(vins_asl ${CMAKE_CURRENT_SOURCE_DIR}/src/asl_main.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/visualization.cpp ${EST_SRC} ${CAM_SRC})
target_include_directories(vins_asl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim ${SRC} ${SRC}/utility ${CAM}/include
                           ${OpenCV_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR} ${CERES_INCLUDE_DIRS} ${Boost_INCLUDE_DIRS})
target_compile_definitions(vins_asl PRIVATE ${VINS_DEFS})
target_link_libraries(vins_asl ${OpenCV_LIBS} Ceres::ceres ${Boost_LIBRARIES} pthread)
