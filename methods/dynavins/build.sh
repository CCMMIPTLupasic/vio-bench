#!/usr/bin/env bash
# Build vins_asl for DynaVINS and VINS-Fusion (pinned) without ROS: Ubuntu 22.04 (apt OpenCV 4.5, Ceres 2.0), local Docker
# or Kaggle.  bash methods/dynavins/build.sh <work dir>  ->  <work>/bin/{dynavins,vinsfusion}_asl
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:-/tmp/vins}; mkdir -p "$W/bin"
DYNAVINS_COMMIT=0b4f492aeeb1a3752507a9b9a50124e10bfcf091
VINSF_COMMIT=be55a937a57436548ddfb1bd324bc1e9a9e828e0
if [ "${SKIP_APT:-0}" != 1 ]; then
  export DEBIAN_FRONTEND=noninteractive
  ${SUDO:-} apt-get update -qq && ${SUDO:-} apt-get install -y -qq --no-install-recommends \
    build-essential cmake git ca-certificates libeigen3-dev libopencv-dev libceres-dev libgoogle-glog-dev \
    libboost-filesystem-dev libboost-program-options-dev libboost-system-dev >/dev/null
fi
# VINS needs ceres::LocalParameterization, removed in Ceres 2.2 (Ubuntu 24.04, the current Kaggle image): build 2.1.0
CERES_ARGS=""
if grep -qE "CERES_VERSION_MINOR (2|[3-9])" /usr/include/ceres/version.h 2>/dev/null; then
  if [ ! -f "$W/ceres/lib/cmake/Ceres/CeresConfig.cmake" ]; then
    git clone -q --depth 1 --branch 2.1.0 https://github.com/ceres-solver/ceres-solver "$W/ceres-src"
    cmake -S "$W/ceres-src" -B "$W/ceres-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$W/ceres" \
      -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_DOCUMENTATION=OFF -DSUITESPARSE=OFF \
      -DCXSPARSE=OFF -DLAPACK=OFF -DUSE_CUDA=OFF >/dev/null
    cmake --build "$W/ceres-build" -j "${JOBS:-$(nproc)}" --target install >/dev/null
  fi
  CERES_ARGS="-DCeres_DIR=$W/ceres/lib/cmake/Ceres"
fi
fetch() {  # repo commit dir
  [ -d "$3/.git" ] || git clone -q "$1" "$3"
  git -C "$3" fetch -q --depth 1 origin "$2" 2>/dev/null || true
  git -C "$3" checkout -q "$2"
}
fetch https://github.com/url-kaist/dynaVINS "$DYNAVINS_COMMIT" "$W/dynaVINS"
fetch https://github.com/HKUST-Aerial-Robotics/VINS-Fusion "$VINSF_COMMIT" "$W/VINS-Fusion"
CAM="$W/VINS-Fusion/camera_models"
# OpenCV 4: old C constants used by camodocal and the trackers
patch_cv() {
  grep -rlE "CV_LOAD_IMAGE|CV_GRAY2|CV_BGR2|CV_RGB2GRAY|CV_AA|CV_FONT_|CV_TERMCRIT|CV_CALIB_" "$@" 2>/dev/null | xargs -r sed -i -E \
    -e 's/CV_LOAD_IMAGE_GRAYSCALE/cv::IMREAD_GRAYSCALE/g' -e 's/CV_GRAY2BGR/cv::COLOR_GRAY2BGR/g' -e 's/CV_GRAY2RGB/cv::COLOR_GRAY2RGB/g' \
    -e 's/CV_BGR2GRAY/cv::COLOR_BGR2GRAY/g' -e 's/CV_RGB2GRAY/cv::COLOR_RGB2GRAY/g' -e 's/CV_AA/cv::LINE_AA/g' \
    -e 's/CV_FONT_HERSHEY_SIMPLEX/cv::FONT_HERSHEY_SIMPLEX/g' -e 's/CV_TERMCRIT_ITER/cv::TermCriteria::MAX_ITER/g' \
    -e 's/CV_TERMCRIT_EPS/cv::TermCriteria::EPS/g' -e 's/CV_CALIB_CB_/cv::CALIB_CB_/g' || true
}
patch_cv "$CAM" "$W/dynaVINS/vins_estimator" "$W/VINS-Fusion/vins_estimator/src"
for sys in dynavins vinsfusion; do
  if [ $sys = dynavins ]; then SRC="$W/dynaVINS/vins_estimator"; DEFS=DYNAVINS; else SRC="$W/VINS-Fusion/vins_estimator/src"; DEFS=VINSFUSION; fi
  cp "$HERE/src/visualization.h" "$SRC/utility/visualization.h"
  rm -f "$SRC/utility/visualization.cpp" "$SRC/utility/CameraPoseVisualization.cpp" "$SRC/utility/CameraPoseVisualization.h" \
        "$SRC/rosNodeTest.cpp" "$SRC/KITTIOdomTest.cpp" "$SRC/KITTIGPSTest.cpp"
  cmake -S "$HERE" -B "$W/build_$sys" -DSRC="$SRC" -DCAM="$CAM" -DVINS_DEFS=$DEFS $CERES_ARGS >/dev/null
  cmake --build "$W/build_$sys" -j "${JOBS:-$(nproc)}" 2>&1 | grep -E "error|Error" | head -40 || true
  cp "$W/build_$sys/vins_asl" "$W/bin/${sys}_asl"
done
ls -la "$W/bin"
