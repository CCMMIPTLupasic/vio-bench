"""Install the live estimator into a prepared native_joint gray RGB-D entry."""
from pathlib import Path
from collections import deque
import hashlib
import json
import time

import numpy as np

from .live_packets import LiveCallback, LivePackets
from .online_tracker import install
from .streaming import StreamTuning


class Session:
    short_input = None

    def __init__(self, slam, args, camera, config, *, iterations, backward=False,
                 triton=False, fused=False, lag=0, pace=False, start_time=-np.inf,
                 window=12, first_estimate=False, anchor_lag=0, right=None,
                 stereo_prefetch=1, stream_tuning=None, disparity_bias=None, short_scale=False,
                 observer_motion=None):
        if observer_motion and (disparity_bias or short_scale):
            raise ValueError("Observer motion and other KLT corrections share measurements")
        self.observer_motion = observer_motion
        if disparity_bias is not None and not right:
            raise ValueError("Disparity bias requires rectified stereo input")
        self.disparity_bias = disparity_bias
        from temporal_depth import sample_maps

        if (args.tracker != "cotracker3" or args.select != "superpoint" or
                args.mode != "rgbd" or args.output_frame != "imu" or
                args.image_channels != "gray" or args.stride != 1 or
                args.save_front_cache or slam.kf_stride != 2):
            raise ValueError("Expected live SuperPoint, CT3 and grayscale RGB-D with IMU output")
        cfg = json.loads(Path(config).read_text())
        path = Path(cfg["imu_csv"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["imu_sha256"]:
            raise ValueError("Invalid IMU checksum")
        imu = np.loadtxt(path, delimiter=",", comments="#")
        stamps = imu[:, 0]*1.e-9 + cfg["time_offset_s"]
        if not np.all(np.diff(stamps) > 0) or not np.isfinite(imu).all():
            raise ValueError("Expected finite, strictly ordered IMU measurements")
        if type(window) is not int or window < slam.cfg.slam.num_init or window > 12 or window % 2:
            raise ValueError("Expected an even CT3 window from initialization length to 12")
        if slam.n or slam.local_window:
            raise ValueError("Install the adapter before processing any frames")
        slam.S_slam = slam.S = slam.cfg.slam.S_slam = window
        self.encoder = install(slam, iterations=iterations, backward=backward,
                               triton=triton, fused=fused)
        self.parameters = dict(window=window, iterations=iterations, backward=backward,
                               points=int(slam.M), ba_iterations=int(slam.cfg.slam.ITER),
                               triton=triton, first_estimate=first_estimate)
        self.warm_s = 0.
        if pace:
            from .online_tracker import warmup
            start = time.perf_counter()
            warmup(slam, self.encoder)
            self.warm_s = time.perf_counter()-start
        self.directory = Path(args.out)
        fx, fy, cx, cy = camera
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        tuning = StreamTuning(**(stream_tuning or {}))
        if tuning.propagate_scale and not anchor_lag:
            raise ValueError("Scale propagation requires a lagged anchor")
        self.parameters["stream_tuning"] = vars(tuning)
        cpu = LivePackets(self.directory/"online.txt", np.asarray(cfg["T_imu_cam"]),
                          K, stamps, imu[:, 1:4], imu[:, 4:7], sample_maps, tuning=tuning)
        if short_scale:
            if not right:
                raise ValueError("Short scale requires stereo input and the revision model")
            self.short_input = (slam, K, np.asarray(cfg["T_imu_cam"]),
                                stamps, imu[:, 1:4])
            self.parameters["short_scale"] = True
        self.callback = LiveCallback(cpu, lag=lag, start_time=start_time,
                                     first_estimate=first_estimate, anchor_lag=anchor_lag)
        if tuning.propagate_scale:
            from .horizon_scale import HorizonScale
            cpu.anchor.scale = HorizonScale()
        slam.frontend_track_output = self.callback
        self.pace, self.times, self.clock = pace, [], None
        self.right, self.stereo = right, None
        if stereo_prefetch not in (1, 2):
            raise ValueError("Expected a stereo buffer of one or two pairs")
        self.stereo_prefetch = stereo_prefetch
        self.futures = deque()

    def set_source(self, rgbd):
        if self.right:
            from .stereo_input import StereoReader
            self.stereo = StereoReader(rgbd, self.right)
            if self.disparity_bias is not None:
                self.callback.consumer.stream.enable_disparity_bias(
                    self.stereo.fb, int(rgbd.shape[1]), self.disparity_bias)

        if self.observer_motion:
            fb = (self.stereo.fb if self.stereo is not None
                  else getattr(rgbd, "noise", {}).get("stereo_fb"))
            if fb is None:
                raise ValueError("Observer motion requires stereo_fb in the registered depth calibration")
            self.callback.consumer.stream.enable_motion(self.observer_motion, float(fb))
            self.parameters["observer_motion"] = self.observer_motion

    def depth(self, rgbd, stamp, name, image=None):
        if self.stereo is not None:
            return self.stereo.load(stamp, name, image)
        return rgbd.load(stamp, name)

    def start(self, stamps, loader, pool):
        # The prepared entry installs the revision model after Session creation.
        if self.short_input is not None:
            from .short_scale import ShortScale
            slam, *inputs = self.short_input
            model = getattr(slam, "joint_revision_model", None)
            if model is None or self.stereo is None:
                raise ValueError("Short scale requires stereo input and the revision model")
            self.short = model.short = ShortScale(*inputs, self.stereo.fb)
        if self.pace:
            from .preview_pose import Preview, ReplayClock
            consumer = self.callback.consumer
            course = consumer.stream.course
            consumer.preview = Preview(course.stamps, course.omega)
            self.clock = ReplayClock(stamps, self.directory, consumer.preview)
        self.first = (time.perf_counter(), stamps[0])
        self.stamps, self.loader, self.pool = stamps, loader, pool
        if self.stereo is not None:
            # Only the single FIFO worker may read a frame. In paced mode it
            # waits for each exposure, even when the compute thread is busy.
            for k in range(min(self.stereo_prefetch, len(stamps))):
                self.futures.append(pool.submit(self._load, k))

    def _load(self, k):
        stamp = self.stamps[k]
        arrival = (self.clock.receive(stamp) if self.clock else
                   self.first[0]+(stamp-self.first[1]))
        start = time.perf_counter()
        return [stamp, arrival, start], self.loader(k)

    def frame(self, k):
        if self.stereo is not None:
            timing, frame = self.futures.popleft().result()
            if timing[0] != self.stamps[k]:
                raise ValueError("Non-sequential stereo input")
            nxt = k+self.stereo_prefetch
            if nxt < len(self.stamps):
                self.futures.append(self.pool.submit(self._load, nxt))
        else:
            timing, frame = self._load(k)
        self.times.append(timing)
        return frame

    def prepare(self, k, frame):
        if self.short_input is not None:
            self.short.push(k, self.stamps[k], frame[0], frame[1])
        if k >= 2 and k % 2 == 0 and k-2 >= self.callback.next:
            self.callback.consumer.precompute(k, frame)

    def end(self, k, slam, image, rho, precision, T_rect_imu, SE3, last):
        import torch
        stats = self.callback.advance(k, slam, image, rho, precision, T_rect_imu, SE3, last)
        torch.cuda.synchronize()
        self.times[-1].append(time.perf_counter())
        if last:
            if self.clock:
                self.clock.close()
                stats["peak_fifo"] = self.clock.max_queue
            if self.stereo is not None:
                if self.stereo.calls < len(self.times):
                    raise ValueError("Incomplete stereo coverage")
                stats.update(stereo_calls=self.stereo.calls, sgbm_seconds=self.stereo.seconds,
                             stereo_prefetch=self.stereo_prefetch)
                if self.disparity_bias is not None:
                    stream = self.callback.consumer.stream
                    stats["disparity_bias"] = stream.disparity_bias.summary(stream.K)
            np.save(self.directory/"arrival.npy", self.times)
            if self.short_input is not None:
                stats["short_scale"] = dict(pairs=self.short.measured, usable=self.short.usable)
            if self.observer_motion:
                motion = self.callback.consumer.stream.motion
                stats["observer_motion"] = dict(mode=motion.mode, pairs=motion.pairs, usable=motion.usable)
            stats["parameters"] = self.parameters
            stats["gpu"] = torch.cuda.get_device_name()
            stats["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
            stats["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
            stats.update(paced=self.pace, warm_s=self.warm_s, images=self.encoder.requested,
                         encoded=self.encoder.encoded, lag=self.callback.lag,
                         anchor_lag=self.callback.anchor_lag)
            (self.directory/"online.json").write_text(json.dumps(stats))
