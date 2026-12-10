"""Bounded image evidence, no model/torch/GPU imports or geometric predictions."""
from dataclasses import dataclass, fields
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass(frozen=True)
class Config:
    search_radius: int = 20
    patch_radius: int = 5
    image_basin_radius: float = 2.
    min_texture_std: float = 5.
    min_eigen_ratio: float = .02
    min_ncc: float = .85
    uniqueness_gap: float = .02
    uniqueness_exclusion: float = 3.
    max_fb_px: float = .75
    lk_levels: int = 2
    photo_weight: float = 50.
    correction_precision: float = .01
    history_precision: float = 0.
    history_min_samples: int = 2
    history_samples: int = 3
    history_frames: int = 128
    depth_huber_sigma: float = 3.
    image_cache_frames: int = 32
    chart_cache_entries: int = 1024
    max_observations: int = 4096

    def __post_init__(self):
        integers = {'search_radius': (4, 64), 'patch_radius': (2, 15),
                    'lk_levels': (0, 4), 'history_min_samples': (1, 32),
                    'history_samples': (1, 32), 'history_frames': (2, 4096),
                    'image_cache_frames': (2, 256), 'chart_cache_entries': (1, 65536),
                    'max_observations': (1, 65536)}
        for name, (lo, hi) in integers.items():
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError('Invalid integer option: ' + name)
        positive = ('image_basin_radius', 'min_texture_std', 'min_eigen_ratio',
                    'uniqueness_gap', 'uniqueness_exclusion', 'max_fb_px',
                    'photo_weight', 'depth_huber_sigma')
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid positive option: ' + name)
        for name in ('correction_precision', 'history_precision'):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError('Invalid precision: ' + name)
        if (not .0 < self.min_ncc < 1 or self.uniqueness_gap > 2
                or self.min_eigen_ratio > 1
                or self.image_basin_radius > self.search_radius
                or self.uniqueness_exclusion >= self.search_radius
                or self.history_min_samples > self.history_samples):
            raise ValueError('Inconsistent coordinate configuration')


def load_config(value):
    data = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else dict(value)
    if 'schema' in data and (type(data['schema']) is not int or data.pop('schema') != 1):
        raise ValueError('Unsupported coordinate schema')
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError('Unknown coordinate options: ' + ', '.join(sorted(unknown)))
    return Config(**data)


@dataclass
class Evidence:
    usable: bool
    reason: str
    raw: np.ndarray
    image_xy: np.ndarray
    candidates: np.ndarray
    costs: np.ndarray
    ncc: np.ndarray
    fb_px: float = float('nan')
    peak_gap: float = float('nan')


def patch(image, xy, radius):
    x, y = xy
    h, w = image.shape
    if not np.isfinite(xy).all() or x < radius or y < radius or x > w-1-radius or y > h-1-radius:
        return None
    return cv2.getRectSubPix(image, (2*radius+1, 2*radius+1), (float(x), float(y))).astype(float)


def ncc(a, b):
    if a is None or b is None:
        return -1.
    x = a-a.mean(); y = b-b.mean()
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.clip(np.sum(x*y)/norm, -1, 1)) if norm > 1e-8 else -1.


def image_evidence(source, target, anchor, raw, config=Config()):
    source = np.asarray(source); target = np.asarray(target)
    anchor = np.asarray(anchor, float); raw = np.asarray(raw, float)
    if (source.dtype != np.uint8 or target.dtype != np.uint8 or source.ndim != 2
            or target.shape != source.shape or anchor.shape != (2,) or raw.shape != (2,)):
        raise ValueError('Expected aligned grayscale uint8 frames and two XY coordinates')
    def reject(reason):
        return Evidence(False, reason, raw.copy(), np.full(2, np.nan),
                        np.empty((0, 2)), np.empty(0), np.empty(0))
    template = patch(source, anchor, config.patch_radius)
    search = patch(target, raw, config.search_radius+config.patch_radius)
    if template is None or search is None:
        return reject('border_or_nonfinite')
    if template.std() < config.min_texture_std:
        return reject('low_texture')
    gy, gx = np.gradient(template)
    G = np.stack([gx.ravel(), gy.ravel()], axis=1)
    eigen = np.linalg.eigvalsh(G.T@G)
    if eigen[0] < config.min_eigen_ratio*max(eigen[1], 1e-12):
        return reject('aperture_ambiguity')
    scores = cv2.matchTemplate(search.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    scores = np.clip(scores, -1, 1)
    yy, xx = np.indices(scores.shape)
    offsets = np.stack([xx-config.search_radius, yy-config.search_radius], axis=-1)
    allowed = np.sum(offsets**2, axis=-1) <= config.search_radius**2
    scores[~allowed] = -np.inf
    best = np.unravel_index(np.argmax(scores), scores.shape)
    if not np.isfinite(scores[best]) or scores[best] < config.min_ncc:
        return reject('no_appearance_match')
    support=allowed & (scores>=config.min_ncc)
    _,components=cv2.connectedComponents(support.astype(np.uint8),connectivity=8)
    basin=components==components[best]
    separated = allowed & ((np.sum((offsets-offsets[best])**2, axis=-1) > config.uniqueness_exclusion**2)
                           | (support & ~basin))
    second = np.max(scores[separated]) if separated.any() else -1.
    gap = float(scores[best]-second)
    if gap < config.uniqueness_gap:
        return reject('multiple_appearance_matches')
    optimum = raw+offsets[best]
    target_patch = patch(target, optimum, config.patch_radius)
    if target_patch is None or target_patch.std() < config.min_texture_std:
        return reject('low_target_texture')
    # Local affine brightness normalization for LK. ZNCC uses the original
    # pixels. The two are one image-evidence pipeline, not independent votes.
    normalized = np.clip((target.astype(float)-target_patch.mean())*
                         template.std()/target_patch.std()+template.mean(), 0, 255).astype(np.uint8)
    options = dict(winSize=(21, 21), maxLevel=config.lk_levels,
                   criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, .01),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-4)
    p = anchor.astype(np.float32).reshape(1, 1, 2)
    q, status, _ = cv2.calcOpticalFlowPyrLK(source, normalized, p.copy(), optimum.astype(np.float32).reshape(1, 1, 2), **options)
    if q is None or status is None or not status[0, 0] or not np.isfinite(q).all():
        return reject('lk_failed')
    image_xy = q[0, 0].astype(float)
    grid_xy=np.rint(image_xy-raw).astype(int)+config.search_radius
    if (np.any(grid_xy<0) or np.any(grid_xy>=scores.shape[0]) or not basin[grid_xy[1],grid_xy[0]]):
        return reject('lk_outside_connected_support')
    back, status, _ = cv2.calcOpticalFlowPyrLK(normalized, source, q.copy(), p.copy(), **options)
    if back is None or status is None or not status[0, 0] or not np.isfinite(back).all():
        return reject('reverse_lk_failed')
    fb = float(np.linalg.norm(back[0, 0]-anchor))
    if fb > config.max_fb_px:
        return reject('forward_backward')
    if (np.linalg.norm(image_xy-raw) > config.search_radius
            or np.linalg.norm(image_xy-optimum) > config.image_basin_radius
            or ncc(template, patch(target, image_xy, config.patch_radius)) < config.min_ncc):
        return reject('lk_outside_image_basin')
    candidates = raw+offsets[allowed]
    values = scores[allowed]
    keep = (np.linalg.norm(candidates-image_xy, axis=1) <= config.image_basin_radius) & (values >= config.min_ncc) & basin[allowed]
    candidates = np.concatenate([candidates[keep], image_xy[None]])
    values = np.r_[values[keep], ncc(template, patch(target, image_xy, config.patch_radius))]
    return Evidence(True, 'image_supported', raw.copy(), image_xy, candidates,
                    1-values, values, fb, gap)
