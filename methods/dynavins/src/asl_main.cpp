// Offline runner for the VINS-Fusion / DynaVINS estimator on an ASL (EuRoC-layout) stereo sequence, no ROS:
// IMU samples are fed up to the first one after each image pair, then the pair is processed synchronously
// (multiple_thread: 0 in the config, so every frame is used and the run is reproducible).
//   vins_asl <config.yaml> <mav0 dir> [t_max_s] [stride]   (stride 2 = what multiple_thread 1 feeds the estimator)
// Output: <output_path>/vio.csv (TUM, IMU/body frame), written by pubOdometry.
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "estimator/estimator.h"
#include "estimator/parameters.h"

struct Frame { long long ns; std::string file; };

static std::vector<Frame> read_cam(const std::string &dir) {
  std::vector<Frame> v;
  std::ifstream f(dir + "/data.csv");
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto c = line.find(',');
    std::string ns = line.substr(0, c), name = c == std::string::npos ? ns + ".png" : line.substr(c + 1);
    while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
    while (!name.empty() && name.front() == ' ') name.erase(0, 1);
    v.push_back({std::stoll(ns), dir + "/data/" + name});
  }
  return v;
}

int main(int argc, char **argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s config.yaml mav0_dir [t_max_s]\n", argv[0]); return 1; }
  std::string mav = argv[2];
  double t_max = argc > 3 ? std::atof(argv[3]) : 1e18;
  int stride = argc > 4 ? std::atoi(argv[4]) : 1;
  readParameters(argv[1]);
  if (MULTIPLE_THREAD) { std::fprintf(stderr, "set multiple_thread: 0 for the offline runner\n"); return 1; }
  static Estimator estimator;                          // too large for the stack
  estimator.setParameter();
  auto c0 = read_cam(mav + "/cam0"), c1 = read_cam(mav + "/cam1");
  std::map<long long, std::string> right;
  for (auto &f : c1) right[f.ns] = f.file;
  std::vector<std::array<double, 7>> imu;
  {
    std::ifstream f(mav + "/imu0/data.csv");
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ss(line);
      std::array<double, 7> r; std::string tok; int k = 0;
      while (std::getline(ss, tok, ',') && k < 7) r[k++] = std::stod(tok);
      if (k == 7) { r[0] *= 1e-9; imu.push_back(r); }
    }
  }
  std::printf("cam0 %zu, cam1 %zu, imu %zu, stereo %d\n", c0.size(), c1.size(), imu.size(), STEREO);
  size_t j = 0, n = 0, skipped = 0;
  double t0 = c0.empty() ? 0 : c0[0].ns * 1e-9;
  auto T0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < c0.size(); i += stride) {
    auto &fr = c0[i];
    double t = fr.ns * 1e-9;
    if (t - t0 > t_max) break;
    cv::Mat r;
    if (STEREO) {
      auto it = right.lower_bound(fr.ns - 3000000);       // +-3 ms, as the ROS node's sync
      if (it == right.end() || std::llabs(it->first - fr.ns) > 3000000) { skipped++; continue; }
      r = cv::imread(it->second, cv::IMREAD_GRAYSCALE);
    }
    cv::Mat l = cv::imread(fr.file, cv::IMREAD_GRAYSCALE);
    if (l.empty() || (STEREO && r.empty())) { skipped++; continue; }
    while (j < imu.size() && imu[j][0] <= t + estimator.td + 0.01) {   // a bit past t: IMUAvailable needs a later sample
      estimator.inputIMU(imu[j][0], Eigen::Vector3d(imu[j][4], imu[j][5], imu[j][6]), Eigen::Vector3d(imu[j][1], imu[j][2], imu[j][3]));
      j++;
    }
    if (STEREO) estimator.inputImage(t, l, r); else estimator.inputImage(t, l);
    if (++n % 500 == 0) {
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
      std::printf("frame %zu / %zu  t %.1f s  %.1f ms/frame\n", n, c0.size(), t - t0, 1e3 * el / n);
      std::fflush(stdout);
    }
  }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
  std::printf("done: %zu frames, %zu skipped, %.1f s, %.1f ms/frame\n", n, skipped, el, 1e3 * el / std::max<size_t>(n, 1));
  return 0;
}
