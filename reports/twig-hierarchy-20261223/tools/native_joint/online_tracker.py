"""Inference adapters for one serial, rolling-window CoTracker3 estimator.

No model files are modified. A new estimator owns its own feature cache.
"""
import torch
import torch.nn.functional as F


class EncoderCache:
    """Reuse only verified equal pixels, including a reversed window."""

    def __init__(self, encoder, stride):
        self.encoder = encoder
        self.stride = stride
        self.inputs = self.outputs = None
        self.requested = self.encoded = 0

    def __call__(self, frames):
        self.requested += len(frames)
        k = self.stride
        if self.inputs is not None and frames.shape == self.inputs.shape:
            if torch.equal(self.inputs.flip(0), frames):
                return self.outputs.flip(0)
            if 0 < k < len(frames) and torch.equal(self.inputs[k:], frames[:-k]):
                self.encoded += k
                out = torch.cat((self.outputs[k:], self.encoder(frames[-k:])))
                self.inputs, self.outputs = frames, out
                return out
        self.encoded += len(frames)
        self.inputs, self.outputs = frames, self.encoder(frames)
        return self.outputs


def spatial(radius):
    """Match the pinned predictor's [dx,dy] order and border replication."""
    k = 2*radius+1
    def corr(features, coords):
        b, t, c, h, w = features.shape
        n = coords.shape[1]
        r = torch.arange(-radius, radius+1, device=coords.device, dtype=coords.dtype)
        offsets = torch.stack(torch.meshgrid(r, r, indexing="ij"), -1).view(1, 1, k*k, 2)
        scale = coords.new_tensor([2/max(w-1, 1), 2/max(h-1, 1)])
        grid = (coords[:, :, None]+offsets) * scale - 1
        z = F.grid_sample(features.reshape(b*t, c, h, w), grid,
                          padding_mode="border", align_corners=True)
        return z.view(b, t, c, n, k, k).permute(0, 1, 3, 4, 5, 2)
    return corr


def sdpa(layer):
    def forward(x, context=None, attn_bias=None):
        def heads(tensor):
            return tensor.unflatten(-1, (layer.heads, -1)).transpose(1, 2)
        q = layer.to_q(x)
        k, v = layer.to_kv(x if context is None else context).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                             attn_mask=attn_bias, scale=layer.scale)
        return layer.to_out(out.transpose(1, 2).flatten(2))
    return forward


def install(slam, *, iterations, backward, triton=False, fused=False):
    """Call once after constructing the pinned offline CT3 network for inference."""
    net = slam.network.model
    if type(net).__name__ != "CoTrackerThreeOffline" or net.training:
        raise ValueError("Use the frozen offline CoTracker3 model")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Positive iteration count required")
    if isinstance(net.fnet.forward, EncoderCache):
        raise ValueError("Encoder cache is already installed")
    encoder = EncoderCache(net.fnet.forward, slam.kf_stride)
    net.fnet.forward = encoder
    slam.cfg.slam.backward_tracking = backward
    maps = {}
    if triton:
        from .corr_sampler import sample
        def corr(features, coords):
            if features.shape[0] != 1:
                raise ValueError("The live frontend processes one stream per model")
            key = id(features)
            if key not in maps:
                maps[key] = features[0].permute(0, 2, 3, 1).to(
                    dtype=torch.float16, memory_format=torch.contiguous_format)
            return sample(maps[key], coords, net.corr_radius)
        net.get_correlation_feat = corr
    else:
        net.get_correlation_feat = spatial(net.corr_radius)
    if fused:
        from cotracker.models.core.cotracker.blocks import Attention
        for layer in net.updateformer.modules():
            if isinstance(layer, Attention):
                layer.forward = sdpa(layer)
    predict = net.forward
    def forward(video, queries, iters=6, **kwargs):
        if torch.is_grad_enabled() or kwargs.get("is_train"):
            raise ValueError("Window caching is for inference only")
        try:
            return predict(video, queries, iters=iterations, **kwargs)
        finally:
            maps.clear()
    net.forward = forward
    return encoder


def warmup(slam, encoder):
    """Compile the sampler on synthetic inputs before opening a paced stream."""
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        h, w = slam.ht, slam.wd
        pattern = torch.arange(h*w, dtype=torch.float32, device="cuda").remainder_(251)
        video = pattern.view(1, 1, 1, h, w).expand(1, slam.S, 3, h, w)
        points = torch.arange(slam.M, device="cuda", dtype=torch.float32)
        coords = torch.stack([torch.zeros_like(points), (points*31) % w, (points*19) % h], -1)
        slam.network(video=video, queries=coords[None], backward_tracking=False)
        torch.cuda.synchronize()
    # Synthetic pixels and counters must never enter the measured stream.
    encoder.inputs = encoder.outputs = None
    encoder.requested = encoder.encoded = 0
