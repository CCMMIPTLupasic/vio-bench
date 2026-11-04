// Replaces vins_estimator/utility/visualization.h at build time: same functions, no ROS messages.
#pragma once
#include <eigen3/Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <std_msgs/Header.h>
#include "../estimator/estimator.h"
#include "../estimator/parameters.h"

void pubLatestOdometry(const Eigen::Vector3d &P, const Eigen::Quaterniond &Q, const Eigen::Vector3d &V, double t);
void pubTrackImage(const cv::Mat &imgTrack, const double t);
void printStatistics(const Estimator &estimator, double t);
void pubOdometry(const Estimator &estimator, const std_msgs::Header &header);
void pubInitialGuess(const Estimator &estimator, const std_msgs::Header &header);
void pubKeyPoses(const Estimator &estimator, const std_msgs::Header &header);
void pubCameraPose(const Estimator &estimator, const std_msgs::Header &header);
void pubPointCloud(const Estimator &estimator, const std_msgs::Header &header);
void pubTF(const Estimator &estimator, const std_msgs::Header &header);
void pubKeyframe(Estimator &estimator);
void pubRelocalization(const Estimator &estimator);
void pubCar(const Estimator &estimator, const std_msgs::Header &header);
