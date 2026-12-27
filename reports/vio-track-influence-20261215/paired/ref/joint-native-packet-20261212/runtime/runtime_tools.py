"""Optional inference building blocks; not installed in existing experiment runners.

CPU equivalence checks do not establish CUDA speed or trajectory equivalence.
The feature cache needs immutable per-frame images and a namespace identifying
the sequence, checkpoint and preprocessing. Recurrent/training encoders are not
supported. Wire absolute frame ids explicitly; never infer them from pixels.
"""
from collections import OrderedDict
from itertools import chain

import numpy as np
import torch
import torch.nn.functional as F


def _weight_signature(tensor):
    try:
        version = tensor._version
    except RuntimeError:  # weights created inside inference_mode lack counters
        version = None
    return id(tensor), version, tensor.dtype, tensor.device


class FrameFeatureCache:
    """Bounded cache for an eval encoder whose batch items are independent."""

    def __init__(self, capacity=16, max_bytes=128 * 1024**2):
        if capacity < 1 or max_bytes < 1:
            raise ValueError("Positive cache bounds required")
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.nbytes = 0
        self.context = None
        self.encoded_frames = self.hits = 0

    def clear(self):
        self.entries.clear()
        self.nbytes = 0
        self.context = None

    @torch.inference_mode()
    def encode(self, encoder, frames, frame_ids, *, namespace):
        if encoder.training:
            raise ValueError("Feature caching requires an eval, stateless encoder")
        if frames.ndim != 4 or len(frame_ids) != len(frames) or not len(frames):
            raise ValueError("Expected a nonempty TCHW batch and T frame ids")
        hash(namespace)
        ids = tuple(frame_ids)
        for fid in ids:
            hash(fid)
        device_type = frames.device.type
        autocast = torch.is_autocast_enabled(device_type)
        context = (id(encoder), namespace, tuple(frames.shape[1:]), frames.dtype,
                   frames.device, autocast,
                   torch.get_autocast_dtype(device_type) if autocast else None,
                   tuple(_weight_signature(t) for t in chain(encoder.parameters(), encoder.buffers())))
        if context != self.context:
            self.clear()
            self.context = context
        values = {}
        misses = []
        for i, fid in enumerate(ids):
            if fid in values:
                self.hits += 1
            elif fid in self.entries:
                values[fid] = self.entries[fid]
                self.entries.move_to_end(fid)
                self.hits += 1
            else:
                values[fid] = None
                misses.append((fid, i))
        if misses:
            index = torch.tensor([i for _, i in misses], device=frames.device)
            features = encoder(frames.index_select(0, index))
            if not isinstance(features, torch.Tensor) or len(features) != len(misses):
                raise ValueError("Encoder must return one feature tensor per frame")
            self.encoded_frames += len(misses)
            for (fid, _), feature in zip(misses, features):
                # Views would retain an entire batch and defeat the byte bound.
                value = feature.detach().clone()
                values[fid] = value
                size = value.numel() * value.element_size()
                if size <= self.max_bytes:
                    while self.entries and (len(self.entries) >= self.capacity or
                                            self.nbytes + size > self.max_bytes):
                        _, old = self.entries.popitem(last=False)
                        self.nbytes -= old.numel() * old.element_size()
                    self.entries[fid] = value
                    self.nbytes += size
        return torch.stack([values[fid] for fid in ids])


def attention_with_sdpa(module, x, context=None, attn_bias=None):
    """CoTracker Attention equivalent; retain original math for biased masks.

    Fully masked rows and mixed mask/activation dtypes have backend-dependent
    corner cases. Keeping their original path avoids changing those semantics.
    Fused CUDA selection and its numerical tolerance still need GPU validation.
    """
    if module.training:
        raise ValueError("This optional adapter is for inference only")
    context = x if context is None else context
    batch, n, channels = x.shape
    heads = module.heads
    q = module.to_q(x).reshape(batch, n, heads, channels // heads).transpose(1, 2)
    k, v = module.to_kv(context).chunk(2, dim=-1)
    k = k.reshape(batch, len(context[0]), heads, channels // heads).transpose(1, 2)
    v = v.reshape_as(k.transpose(1, 2)).transpose(1, 2)
    if attn_bias is None:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.,
                                             is_causal=False, scale=module.scale)
    else:
        probability = ((q @ k.transpose(-2, -1)) * module.scale + attn_bias).softmax(-1)
        out = probability @ v
    return module.to_out(out.transpose(1, 2).reshape(batch, n, channels))


@torch.inference_mode()
def superpoint_corners_only(frontend, image):
    """Same legacy fp32 detector/NMS, without unused descriptor computation.

    image is a torch float32 HxW tensor already on the network device in [0,1].
    Reuses the actual frontend's NMS/order/border policy, retaining its NumPy
    postprocessing. No coordinate rounding or top-k change is introduced.
    """
    net = frontend.net
    if net.training or image.ndim != 2 or image.dtype != torch.float32:
        raise ValueError("Expected an eval SuperPoint and float32 HxW image")
    h, w = image.shape
    if frontend.cell != 8 or h % frontend.cell or w % frontend.cell:
        raise ValueError("Image dimensions must be multiples of the detector cell")
    if torch.is_autocast_enabled(image.device.type):
        raise ValueError("Keep legacy fp32 precision for detector equivalence")
    x = image[None, None]
    for level in range(1, 5):
        x = net.relu(getattr(net, f"conv{level}a")(x))
        x = net.relu(getattr(net, f"conv{level}b")(x))
        if level != 4:
            x = net.pool(x)
    semi = net.convPb(net.relu(net.convPa(x))).cpu().numpy().squeeze(0)
    dense = np.exp(semi)
    dense /= np.sum(dense, axis=0) + .00001
    heat = dense[:-1].transpose(1, 2, 0).reshape(h // 8, w // 8, 8, 8)
    heat = heat.transpose(0, 2, 1, 3).reshape(h, w)
    ys, xs = np.where(heat >= frontend.conf_thresh)
    if not len(ys):
        return np.zeros((3, 0))
    pts = np.zeros((3, len(ys)))
    pts[0], pts[1], pts[2] = xs, ys, heat[ys, xs]
    pts, _ = frontend.nms_fast(pts, h, w, dist_thresh=frontend.nms_dist)
    pts = pts[:, np.argsort(pts[2])[::-1]]
    border = frontend.border_remove
    keep = ((pts[0] >= border) & (pts[0] < w - border) &
            (pts[1] >= border) & (pts[1] < h - border))
    return pts[:, keep]
