"""Explicit runtime adapters for the isolated GPU pilot; defaults remain inert."""
from contextlib import contextmanager
from pathlib import Path
import time
import types

import numpy as np
import torch

from runtime_tools import FrameFeatureCache, attention_with_sdpa


class _EncoderView(torch.nn.Module):
    def __init__(self, encoder, original_forward):
        super().__init__()
        self.encoder = encoder
        self.original_forward = original_forward
        self.eval()

    def forward(self, x):
        return self.original_forward(x)


class PredictorRuntime:
    def __init__(self, predictor, *, feature_cache=False, sdpa=False):
        self.frame_ids = None
        self.cache = FrameFeatureCache() if feature_cache else None
        self.sdpa_modules = 0
        if sdpa:
            for module in predictor.model.modules():
                if (type(module).__name__ == "Attention" and
                        all(hasattr(module, name) for name in ("to_q", "to_kv", "to_out", "heads", "scale"))):
                    module.forward = types.MethodType(attention_with_sdpa, module)
                    self.sdpa_modules += 1
            if not self.sdpa_modules:
                raise ValueError("No supported Attention modules found; refusing silent no-op")
        if self.cache is not None:
            encoder = predictor.model.fnet
            view = _EncoderView(encoder, encoder.forward)

            def encode(frames):
                if self.frame_ids is None or len(frames) != len(self.frame_ids):
                    raise ValueError("Explicit absolute frame ids required for every encoder batch")
                return self.cache.encode(view, frames, self.frame_ids,
                                         namespace="single-model-single-sequence-preprocessed-v1")

            encoder.forward = encode
            original_backward = predictor._compute_backward_tracks

            def backward(*args, **kwargs):
                if self.frame_ids is None:
                    raise ValueError("Missing frame ids for reversed pass")
                with self.use_ids(tuple(reversed(self.frame_ids))):
                    return original_backward(*args, **kwargs)

            predictor._compute_backward_tracks = backward

    @contextmanager
    def use_ids(self, ids):
        previous = self.frame_ids
        self.frame_ids = tuple(ids)
        try:
            yield
        finally:
            self.frame_ids = previous

    def set_window(self, start, real_frames, padded_frames):
        if not 0 < real_frames <= padded_frames:
            raise ValueError("Invalid real/padded window")
        ids = list(range(start, start + real_frames))
        self.frame_ids = tuple(ids + [ids[-1]] * (padded_frames - real_frames))

    def stats(self):
        return dict(feature_cache=self.cache is not None, sdpa_modules=self.sdpa_modules,
                    encoded_unique_frames=self.cache.encoded_frames if self.cache else None,
                    feature_cache_hits=self.cache.hits if self.cache else None,
                    feature_cache_bytes=self.cache.nbytes if self.cache else 0)


class RuntimeProbes:
    """Small derived probes only: query points, selected tracks and timings."""

    def __init__(self, out):
        self.out = Path(out)
        self.queries = []
        self.predictions = []
        self.frames = []

    def query(self, frame, xy, valid, scores):
        self.queries.append((int(frame), xy.copy(), valid.copy(), scores.copy()))

    def prediction(self, frame, queries, tracks, visibility):
        # Refreshes happen on odd n; sample the same four windows per variant.
        if int(frame) not in (33, 65, 97, 129):
            return
        self.predictions.append((int(frame), queries.detach().cpu().numpy().copy(),
                                 tracks.detach().cpu().numpy().copy(),
                                 visibility.detach().cpu().numpy().copy()))

    def start_frame(self):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        return start, end, time.perf_counter()

    def end_frame(self, token):
        start, end, host_start = token
        end.record()
        self.frames.append((start, end, time.perf_counter() - host_start))

    def save(self):
        # Caller performs one final CUDA barrier before reading all events.
        payload = dict(query_frame=np.array([r[0] for r in self.queries]),
                       query_xy=np.stack([r[1] for r in self.queries]),
                       query_valid=np.stack([r[2] for r in self.queries]),
                       query_scores=np.stack([r[3] for r in self.queries]),
                       frame_host_s=np.array([r[2] for r in self.frames]),
                       frame_stream_ms=np.array([r[0].elapsed_time(r[1]) for r in self.frames]))
        for frame, queries, tracks, visibility in self.predictions:
            for name, value in dict(queries=queries, tracks=tracks, visibility=visibility).items():
                payload[f"{name}_{frame}"] = value
        np.savez_compressed(self.out / "runtime_probes.npz", **payload)
