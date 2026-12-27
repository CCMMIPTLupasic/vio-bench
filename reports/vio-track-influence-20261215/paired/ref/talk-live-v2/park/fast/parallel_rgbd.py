"""CPU contract for recorded optical Z already registered to cam0 pixels.

No resampling, inferred depth, IMU, model imports or stereo baseline. The
manifest binds timestamps, calibration and actual image/depth bytes to a run.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    from .registered_depth import inverse_depth_prior
except ImportError:  # direct execution via leap_stereo.py
    from registered_depth import inverse_depth_prior

SCHEMA = 'vio-bench.rgbd.v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def within(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Expected a relative dataset path: {relative}')
    path = Path(root) / relative
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f'Path escapes dataset: {relative}')
    return path


def read_index(path):
    """Strict integer nanoseconds; stable ordering, no duplicate stamps/files."""
    rows = []
    with Path(path).open(newline='') as stream:
        for row in csv.reader(stream):
            if not row or row[0].lstrip().startswith('#'):
                continue
            if len(row) != 2:
                raise ValueError(f'Expected timestamp_ns,filename in {path}')
            stamp = int(row[0].strip())
            name = row[1].strip()
            if not name or Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError(f'Invalid relative filename in {path}')
            rows.append((stamp, name))
    if not rows or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f'Empty or non-increasing timestamp index: {path}')
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate filenames in {path}')
    return rows


def selected_rows(rows, stride=1, t_max=None, max_frames=None):
    if stride < 1 or (t_max is not None and (not np.isfinite(t_max) or t_max <= 0)):
        raise ValueError('Stride and time limit must be positive')
    if max_frames is not None and max_frames < 1:
        raise ValueError('Frame limit must be positive')
    rows = rows[::stride]
    if t_max is not None:
        end = rows[0][0] + int(t_max * 1e9)
        rows = [r for r in rows if r[0] < end]
    return rows[:max_frames] if max_frames is not None else rows


def validate_intrinsics(intrinsics):
    for key in ('fx', 'fy', 'cx', 'cy', 'width', 'height'):
        if key not in intrinsics or not np.isfinite(intrinsics[key]):
            raise ValueError(f'Missing/nonfinite image calibration: {key}')
    if any(intrinsics[k] <= 0 for k in ('fx', 'fy', 'width', 'height')):
        raise ValueError('Invalid focal length/image dimensions')
    if any(int(intrinsics[k]) != intrinsics[k] for k in ('width', 'height')):
        raise ValueError('Image dimensions must be integers')
    if intrinsics.get('camera_model', 'pinhole') != 'pinhole':
        raise ValueError('Prepare pinhole images and register depth to those exact pixels first')


class RGBDSequence:
    def __init__(self, asl, *, z_min=.3, z_max, sigma_abs_m=.03, sigma_rel=.02,
                 max_dt_ms=20., missing_policy='visual', edge_relative=.1,
                 max_precision=1e6, noise_model='linear', sigma_disp_px=.5):
        values = (z_min, z_max, sigma_abs_m, sigma_rel, max_dt_ms, edge_relative, max_precision)
        if (not np.isfinite(values).all() or not 0 < z_min < z_max <= 1000 or
                sigma_abs_m <= 0 or sigma_rel < 0 or max_dt_ms < 0 or
                edge_relative <= 0 or max_precision <= 0 or missing_policy not in ('visual', 'error')):
            raise ValueError('Invalid RGB-D range, time tolerance, missing policy or uncertainty')
        self.root = Path(asl)
        self.manifest_path = self.root / 'depth-manifest.json'
        self.manifest = json.loads(self.manifest_path.read_text())
        m = self.manifest
        if (m.get('schema') != SCHEMA or m.get('quantity') != 'optical_z' or
                m.get('units') != 'm' or m.get('registered_to') != 'cam0'):
            raise ValueError('RGB-D requires a vio-bench.rgbd.v1 optical-Z metre manifest registered to cam0; use tools/prepare_rgbd.py')
        for file in ('intrinsics.yaml', 'mav0/cam0/data.csv'):
            if m.get('calibration_and_index', {}).get(file) != sha256(self.root / file):
                raise ValueError(f'RGB-D calibration/index hash mismatch: {file}')
        self.intrinsics = yaml.safe_load((self.root / 'intrinsics.yaml').read_text())
        validate_intrinsics(self.intrinsics)
        self.shape = (int(self.intrinsics['height']), int(self.intrinsics['width']))
        self.rows = read_index(self.root / 'mav0/cam0/data.csv')
        frames = m.get('frames', [])
        if len(frames) != len(self.rows):
            raise ValueError('Depth manifest must describe every image, including unmatched images')
        self.frames = {}
        for row, frame in zip(self.rows, frames):
            if (frame.get('image_timestamp_ns'), frame.get('image')) != row:
                raise ValueError('RGB-D manifest/image order mismatch')
            if frame.get('path') is not None:
                within(self.root, frame['path'])
                stamp = frame.get('depth_timestamp_ns')
                raw_stamp = frame.get('source_depth_timestamp_ns')
                offset = m.get('depth_time_offset_ns', 0)
                if not all(type(v) is int for v in (stamp, raw_stamp, offset)) or stamp != raw_stamp + offset:
                    raise ValueError('Invalid depth timestamps/clock correction')
            self.frames[row[0]] = frame
        self.max_dt_ns = int(max_dt_ms * 1e6)
        self.missing_policy = missing_policy
        self.noise = dict(z_min=z_min, z_max=z_max, sigma_abs_m=sigma_abs_m,
                          sigma_rel=sigma_rel, edge_relative=edge_relative)
        if noise_model not in ('linear', 'disparity'):
            raise ValueError('Unknown depth noise model')
        if noise_model == 'disparity':
            # Derived stereo maps must declare their actual fB. Never guess it
            # from an unrelated RGB-D camera or silently reuse linear weights.
            source = m.get('source', {})
            fb = source.get('fb')
            expected = self.intrinsics['fx'] * self.intrinsics.get('baseline_m', 0)
            stereo = source.get('stereo_depth', {})
            zed_declared = (stereo.get('provider') == 'recorded_zed_sdk'
                            and stereo.get('calibration_sha256') == sha256(self.root/'intrinsics.yaml'))
            if (not (source.get('sgbm') or zed_declared) or fb is None
                    or not np.isfinite([fb, expected, sigma_disp_px]).all()
                    or fb <= 0 or expected <= 0 or sigma_disp_px <= 0
                    or not np.isclose(fb, expected, rtol=1e-6, atol=1e-8)):
                raise ValueError('Disparity noise requires declared SGBM or calibrated recorded ZED fB matching stereo calibration and positive sigma_disp_px')
            self.noise.update(noise_model=noise_model, sigma_disp_px=sigma_disp_px,
                              stereo_fb=float(fb))
        self.max_precision = max_precision
        self.identity = dict(manifest_sha256=sha256(self.manifest_path),
                             **self.noise, max_dt_ms=max_dt_ms,
                             missing_policy=missing_policy, max_precision=max_precision)

    def _record(self, timestamp_ns, image):
        record = self.frames.get(int(timestamp_ns))
        if record is None or record['image'] != image:
            raise ValueError('Image not present in RGB-D manifest')
        image_path = within(self.root / 'mav0/cam0/data', image)
        if sha256(image_path) != record.get('image_sha256'):
            raise ValueError(f'RGB image hash mismatch: {image}')
        return record

    def load(self, timestamp_ns, image):
        record = self._record(timestamp_ns, image)
        if record['path'] is None:
            if self.missing_policy == 'error':
                raise ValueError(f'No synchronized depth for image {image}')
            return np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        if abs(record['depth_timestamp_ns'] - timestamp_ns) > self.max_dt_ns:
            raise ValueError(f'Depth/image timestamp mismatch exceeds tolerance: {image}')
        path = within(self.root, record['path'])
        if sha256(path) != record.get('sha256'):
            raise ValueError(f'Depth hash mismatch: {path}')
        with np.load(path, allow_pickle=False) as archive:
            depth = archive['depth_m']
        if depth.shape != self.shape or depth.dtype != np.float32:
            raise ValueError(f'Expected camera-aligned float32 metric depth {self.shape}: {path}')
        rho, precision = inverse_depth_prior(depth, **self.noise, max_precision=self.max_precision)
        usable = np.isfinite(rho) & (rho > 0) & np.isfinite(precision) & (precision > 0)
        rho[~usable] = 0
        precision[~usable] = 0
        np.minimum(precision, self.max_precision, out=precision)
        return rho, precision

    def validate_pose_frame(self, output_frame, use_gyro=False, rows=None, max_imu_gap_ms=20.):
        transform = self.intrinsics.get('T_imu_rect')
        if transform is None:
            if output_frame != 'camera' or use_gyro:
                raise ValueError('RGB-D IMU-frame output/gyro requires verified T_imu_rect; use --output-frame camera without gyro')
        else:
            T = np.asarray(transform, dtype=float)
            if (T.shape != (4, 4) or not np.isfinite(T).all() or
                    not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7) or
                    not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-4) or
                    not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-4)):
                raise ValueError('T_imu_rect must be a finite rigid camera-to-IMU transform')
        if use_gyro:
            if not np.isfinite(max_imu_gap_ms) or max_imu_gap_ms <= 0:
                raise ValueError('Positive finite IMU gap limit required')
            imu = np.loadtxt(self.root / 'mav0/imu0/data.csv', delimiter=',', comments='#', ndmin=2)
            rows = self.rows if rows is None else rows
            if (imu.shape[0] < 2 or imu.shape[1] < 7 or not np.isfinite(imu).all() or
                    np.any(np.diff(imu[:, 0]) <= 0) or
                    imu[0, 0] > rows[0][0] or imu[-1, 0] < rows[-1][0]):
                raise ValueError('RGB-D gyro requires finite increasing IMU samples covering the selected image interval')
            left=max(0,np.searchsorted(imu[:,0],rows[0][0],side='right')-1)
            right=min(len(imu),np.searchsorted(imu[:,0],rows[-1][0],side='left')+1)
            if np.any(np.diff(imu[left:right,0]) > max_imu_gap_ms*1e6):
                raise ValueError('RGB-D gyro IMU gap exceeds the configured maximum')

    def sensor_usage(self, image_channels, use_gyro, tracker='cotracker3', detector='superpoint'):
        sensors = self.manifest.get('sensors', {})
        tracking = {'cotracker3': 'CT3', 'cached': 'cached 2D tracks', 'leap': 'LEAP tracker'}.get(tracker, tracker)
        detection = 'RGB to gray -> SP' if detector == 'superpoint' and image_channels == 'rgb' else detector
        return dict(
            camera=dict(model=sensors.get('camera', {}).get('model', 'не установлено'),
                        used=f'cam0 {image_channels} -> {tracking}; detector={detection}',
                        tracker=tracker, detector=detector, image_channels=image_channels),
            depth=dict(model=sensors.get('depth', {}).get('model', 'не установлено'),
                       used='registered metric optical Z -> patch initialization and inverse-depth BA prior'),
            imu=dict(model=sensors.get('imu', {}).get('model', 'не установлено'),
                     used='angular velocity -> relative rotation and prior' if use_gyro else 'not used',
                     accelerometer_used=False),
            model_names_status='caller-provided provenance; exact hardware not inferred from topic names')

    def validate_all(self, rows=None):
        rows = self.rows if rows is None else rows
        count = pixels = matched = 0
        offsets = []
        from concurrent.futures import ThreadPoolExecutor

        def check(row):
            timestamp, image = row
            decoded = cv2.imread(str(within(self.root / 'mav0/cam0/data', image)), cv2.IMREAD_UNCHANGED)
            if decoded is None or decoded.shape[:2] != self.shape or decoded.dtype != np.uint8:
                raise ValueError(f'Image format/shape differs from calibration: {image}')
            if decoded.ndim not in (2, 3) or (decoded.ndim == 3 and decoded.shape[2] != 3):
                raise ValueError(f'Expected grayscale or three-channel image: {image}')
            _, weights = self.load(timestamp, image)
            n = int(np.count_nonzero(weights))
            return timestamp, n

        with ThreadPoolExecutor(max_workers=4) as pool:
            checked = pool.map(check, rows)
            for timestamp, n in checked:
                count += n > 0
                pixels += n
                record = self.frames[timestamp]
                if record['path'] is not None:
                    matched += 1
                    offsets.append(abs(record['depth_timestamp_ns'] - timestamp) / 1e6)
        if not pixels:
            raise ValueError('RGB-D input has no usable metric depth anchors in the selected frames')
        return dict(frames=len(rows), matched_depth_frames=matched, frames_with_valid_priors=count,
                    valid_prior_pixels=pixels, valid_prior_fraction=pixels / (len(rows) * np.prod(self.shape)),
                    max_abs_dt_ms=max(offsets, default=0), shape=list(self.shape),
                    sensors=self.manifest.get('sensors', {}), depth=self.identity,
                    verification='CPU input/registration declaration and integrity only; no model or VO quality evaluation')
