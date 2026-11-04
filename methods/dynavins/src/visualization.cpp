// ROS-free visualization: the sliding-window pose (IMU/body frame) is appended to VINS_RESULT_PATH in TUM format
// (t x y z qx qy qz qw), as the upstream pubOdometry does; everything else is a no-op. DynaVINS keeps the raw images in
// imageBuf_0 for its weight visualisation and pops them in pubKeyframe upstream, so the stub pops them too.
#include "visualization.h"
#include <fstream>

void pubLatestOdometry(const Eigen::Vector3d &, const Eigen::Quaterniond &, const Eigen::Vector3d &, double) {}
void pubTrackImage(const cv::Mat &, const double) {}
void printStatistics(const Estimator &, double) {}
void pubInitialGuess(const Estimator &, const std_msgs::Header &) {}
void pubKeyPoses(const Estimator &, const std_msgs::Header &) {}
void pubCameraPose(const Estimator &, const std_msgs::Header &) {}
void pubPointCloud(const Estimator &, const std_msgs::Header &) {}
void pubTF(const Estimator &, const std_msgs::Header &) {}
void pubRelocalization(const Estimator &) {}
void pubCar(const Estimator &, const std_msgs::Header &) {}

void pubOdometry(const Estimator &estimator, const std_msgs::Header &header) {
  if (estimator.solver_flag != Estimator::SolverFlag::NON_LINEAR) return;
  Eigen::Quaterniond q(estimator.Rs[WINDOW_SIZE]);
  const Eigen::Vector3d &p = estimator.Ps[WINDOW_SIZE];
  std::ofstream f(VINS_RESULT_PATH, std::ios::app);
  f.setf(std::ios::fixed, std::ios::floatfield);
  f.precision(9);
  f << header.stamp.toSec() << " ";
  f.precision(6);
  f << p.x() << " " << p.y() << " " << p.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

void pubKeyframe(Estimator &estimator) {
#ifdef DYNAVINS
  auto &buf = estimator.imageBuf_0;
  while (!buf.empty() && buf.front().first < estimator.Headers[0]) buf.pop();
#else
  (void)estimator;
#endif
}
