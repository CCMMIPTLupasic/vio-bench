// ROS-free shim for the VINS-Fusion / DynaVINS estimator core: logging macros and ros::Time only.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace ros {
struct Time {
  double sec = 0;
  Time() {}
  explicit Time(double s) : sec(s) {}
  double toSec() const { return sec; }
};
struct NodeHandle {  // only named by the unused readParam template in parameters.cpp
  template <class T> bool getParam(const std::string &, T &) { return false; }
  void shutdown() {}
};
}  // namespace ros

#define ROS_DEBUG(...) ((void)0)
#define ROS_DEBUG_STREAM(x) ((void)0)
#define ROS_INFO(...) (std::printf(__VA_ARGS__), std::printf("\n"))
#define ROS_INFO_STREAM(x) (std::cout << x << std::endl)
#define ROS_WARN(...) (std::fprintf(stderr, "[WARN] "), std::fprintf(stderr, __VA_ARGS__), std::fprintf(stderr, "\n"))
#define ROS_WARN_STREAM(x) (std::cerr << "[WARN] " << x << std::endl)
#define ROS_ERROR(...) (std::fprintf(stderr, "[ERROR] "), std::fprintf(stderr, __VA_ARGS__), std::fprintf(stderr, "\n"))
#define ROS_ERROR_STREAM(x) (std::cerr << "[ERROR] " << x << std::endl)
#define ROS_BREAK() std::abort()
#define ROS_ASSERT(c) ((void)0)
#define ROS_ASSERT_MSG(c, ...) ((void)0)
