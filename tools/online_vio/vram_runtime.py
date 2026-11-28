"""Optional CoTracker3 encoder settings and cold/warm PyTorch CUDA counters."""
from functools import partial
from inspect import signature


# CLI labels use width x height. CoTracker uses (height, width) internally.
RESOLUTIONS = {'384x288': (288, 384), '320x240': (240, 320)}


def configure_resolution(predictor, resolution):
    shape = RESOLUTIONS[resolution]
    if not hasattr(predictor, 'interp_shape') or not hasattr(predictor.model, 'model_resolution'):
        raise ValueError('Unsupported CoTracker predictor resolution interface')
    predictor.interp_shape = shape
    predictor.model.model_resolution = shape


def configure_encoder(core, chunk_size, channels_last):
    if chunk_size:
        if 'fmaps_chunk_size' not in signature(core.forward).parameters:
            raise ValueError('This CT3 model does not expose fmaps_chunk_size')
        core.forward = partial(core.forward, fmaps_chunk_size=chunk_size)
    if channels_last:
        import torch
        torch.nn.utils.convert_conv2d_weight_memory_format(core.fnet, torch.channels_last)

        def layout(module, args):
            frames, = args
            return (frames.contiguous(memory_format=torch.channels_last),)

        core.fnet.register_forward_pre_hook(layout)


class PhasePeaks:
    def __init__(self, cuda):
        self.cuda = cuda
        self.cold = None

    def current(self):
        return dict(allocated_bytes=self.cuda.max_memory_allocated(),
                    reserved_bytes=self.cuda.max_memory_reserved())

    def start_warm(self):
        self.cold = self.current()
        self.cuda.reset_peak_memory_stats()

    def report(self):
        if self.cold is None:
            raise ValueError('No frames after the warmup boundary')
        return dict(cold=self.cold, warm=self.current())

    def max_allocated(self):
        return max(self.cold['allocated_bytes'] if self.cold else 0,
                   self.cuda.max_memory_allocated())

    def max_reserved(self):
        return max(self.cold['reserved_bytes'] if self.cold else 0,
                   self.cuda.max_memory_reserved())
