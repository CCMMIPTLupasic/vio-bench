"""Optional CUDA interpolation for the frozen CoTracker3 inference model.

Only the spatial axes of a feature map are interpolated. The time index is
fixed for every sample. Write out [track,time,dx,dy,channel] to let the
following batched matrix multiply consume a view rather than a transpose.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _sample(features, xy, output, points, height, width,
            frames: tl.constexpr, channels: tl.constexpr, side: tl.constexpr,
            block: tl.constexpr):
    # One row in xy corresponds to one query in one frame.
    i = tl.program_id(0) * block + tl.arange(0, block)
    offsets = side * side
    q = i // offsets
    active = q < frames * points
    frame = q // points
    point = q % points
    x = tl.load(xy + q * 2, mask=active, other=0.) + (i // side % side - side // 2)
    y = tl.load(xy + q * 2 + 1, mask=active, other=0.) + (i % side - side // 2)
    # border padding, pixel centres, no interpolation between frames
    x = tl.minimum(tl.maximum(0., x), width - 1.)
    y = tl.minimum(tl.maximum(0., y), height - 1.)
    u = tl.floor(x).to(tl.int32)
    v = tl.floor(y).to(tl.int32)
    a = (x - u)[:, None]
    b = (y - v)[:, None]
    c = tl.arange(0, channels)[None, :]
    origin = (frame * height + v) * width + u
    du = (u < width - 1).to(tl.int32)
    dv = (v < height - 1).to(tl.int32) * width
    address = features + origin[:, None] * channels + c
    fx = du[:, None] * channels
    fy = dv[:, None] * channels
    p00 = tl.load(address, active[:, None], 0.).to(tl.float32)
    p01 = tl.load(address + fx, active[:, None], 0.).to(tl.float32)
    p10 = tl.load(address + fy, active[:, None], 0.).to(tl.float32)
    p11 = tl.load(address + fy + fx, active[:, None], 0.).to(tl.float32)
    value = (p00 * (1.-a) + p01 * a) * (1.-b) + (p10 * (1.-a) + p11 * a) * b
    dst = (point * frames + frame) * offsets + i % offsets
    tl.store(output + dst[:, None] * channels + c, value, active[:, None])


def sample(nhwc, coords, radius):
    t, h, w, c = nhwc.shape
    n = coords.shape[1]
    if (not nhwc.is_contiguous() or c != 128 or coords.shape != (t, n, 2)
            or coords.dtype != torch.float32 or nhwc.dtype != torch.float16
            or not nhwc.is_cuda or coords.device != nhwc.device or not n):
        raise ValueError("Expected CT3 features [T,H,W,128] and coordinates [T,N,2]")
    k = radius * 2 + 1
    result = nhwc.new_empty((1, n, t, k, k, c))
    _sample[(triton.cdiv(n*t*k*k, 8),)](
        nhwc, coords.contiguous(), result, n, h, w, t, c, k, 8, num_warps=4)
    return result.transpose(1, 2)
