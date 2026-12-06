"""Experimental temporal-only Mamba-2 student; not enabled in any VO runner.

The CPU reference implements a restricted Mamba-2 configuration for correctness
tests, not performance measurements. CUDA uses the official mamba_ssm module.
New mixers are untrained. Teacher attention weights cannot initialize them.
State is reset for every window/refinement: old tokens are recomputed by CT3.
"""
import copy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TemporalSpec:
    d_state: int = 16
    d_conv: int = 4
    expand: int = 1
    headdim: int = 32
    ngroups: int = 1
    chunk_size: int = 16
    bidirectional: bool = True


def ssd_recurrence(x, log_decay, b, c, initial_state=None):
    """Discrete SSD, X already multiplied by dt; returns outputs and final state.

    x: B,T,H,P; log_decay: B,T,H; b/c: B,T,G,N (G divides H).
    Equivalent to the official ssd_minimal_discrete, with grouped B/C support.
    This function is for small CPU contract checks and supports autograd.
    """
    if x.ndim != 4 or not x.shape[1]:
        raise ValueError("Expected nonempty B,T,H,P input")
    batch, length, heads, width = x.shape
    if log_decay.shape != (batch, length, heads) or b.ndim != 4 or c.shape != b.shape:
        raise ValueError("Inconsistent SSD coefficient shapes")
    if b.shape[:2] != (batch, length) or heads % b.shape[2]:
        raise ValueError("B/C groups must divide the number of heads")
    if x.device.type != "cpu":
        raise ValueError("Reference recurrence is CPU-only; use native CUDA kernels")
    b = b.repeat_interleave(heads // b.shape[2], dim=2)
    c = c.repeat_interleave(heads // c.shape[2], dim=2)
    shape = (batch, heads, width, b.shape[-1])
    state = x.new_zeros(shape) if initial_state is None else initial_state
    if state.shape != shape:
        raise ValueError("Invalid initial state shape")
    outputs = []
    for t in range(length):
        state = (log_decay[:, t].exp()[:, :, None, None] * state +
                 x[:, t, :, :, None] * b[:, t, :, None, :])
        outputs.append((state * c[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1), state


class Mamba2Reference(nn.Module):
    """CPU reference: d_ssm=d_inner, no gated-MLP branch, no varlen/sharding.

    Parameter names/shapes follow Mamba-2 v2.2.4 for future native parity checks.
    Default gating is norm(y * silu(z)), matching norm_before_gate=False.
    """

    def __init__(self, d_model, spec):
        super().__init__()
        self.d_model, self.spec = d_model, spec
        self.d_inner = d_model * spec.expand
        if self.d_inner % spec.headdim:
            raise ValueError("Inner width must be divisible by headdim")
        self.nheads = self.d_inner // spec.headdim
        if spec.ngroups < 1 or self.nheads % spec.ngroups or spec.d_conv < 1:
            raise ValueError("Invalid group/conv specification")
        conv_dim = self.d_inner + 2 * spec.ngroups * spec.d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner +
                                 2 * spec.ngroups * spec.d_state + self.nheads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, spec.d_conv, groups=conv_dim,
                                padding=spec.d_conv - 1, bias=True)
        dt = torch.exp(torch.rand(self.nheads) * math.log(.1 / .001) + math.log(.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = nn.Module()
        self.norm.register_parameter("weight", nn.Parameter(torch.ones(self.d_inner)))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        if u.device.type != "cpu" or u.ndim != 3 or u.shape[-1] != self.d_model:
            raise ValueError("Reference expects CPU B,T,d_model")
        spec = self.spec
        batch, length, _ = u.shape
        z, xbc, dt = torch.split(self.in_proj(u),
                                 [self.d_inner, self.d_inner + 2 * spec.ngroups * spec.d_state,
                                  self.nheads], dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :length].transpose(1, 2))
        x, b, c = torch.split(xbc, [self.d_inner, spec.ngroups * spec.d_state,
                                   spec.ngroups * spec.d_state], dim=-1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        raw_x = x.reshape(batch, length, self.nheads, spec.headdim).to(dtype)
        dt = F.softplus(dt.to(dtype) + self.dt_bias.to(dtype))
        decay = -self.A_log.to(dtype).exp()[None, None] * dt
        y, _ = ssd_recurrence(raw_x * dt[..., None], decay,
                              b.reshape(batch, length, spec.ngroups, spec.d_state).to(dtype),
                              c.reshape(batch, length, spec.ngroups, spec.d_state).to(dtype))
        y = y + raw_x * self.D.to(dtype)[None, None, :, None]
        gated = y.reshape(batch, length, self.d_inner) * F.silu(z.to(dtype))
        grouped = gated.reshape(batch, length, spec.ngroups, self.d_inner // spec.ngroups)
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-5)
        normalized = normalized.reshape_as(gated) * self.norm.weight.to(dtype)
        return self.out_proj(normalized.to(x.dtype))


def native_mixer(d_model, spec):
    # Lazy import: merely importing this prototype must not require CUDA.
    from mamba_ssm import Mamba2
    return Mamba2(d_model=d_model, d_state=spec.d_state, d_conv=spec.d_conv,
                  expand=spec.expand, headdim=spec.headdim, ngroups=spec.ngroups,
                  chunk_size=spec.chunk_size, norm_before_gate=False)


class WindowMamba2(nn.Module):
    """Replacement for temporal Attention only; explicit untrained mixer.

    Two independent directions preserve access to both sides of the observed
    window. This does not create persistent streaming state or pretrained weights.
    """

    def __init__(self, d_model, spec, backend="reference", attention_heads=8):
        super().__init__()
        if backend not in ("reference", "native"):
            raise ValueError("Unknown Mamba backend")
        factory = Mamba2Reference if backend == "reference" else native_mixer
        self.forward_mixer = factory(d_model, spec)
        self.reverse_mixer = factory(d_model, spec) if spec.bidirectional else None
        self.num_heads = attention_heads  # original AttnBlock mask contract
        self.spec, self.backend = spec, backend

    def forward(self, x, context=None, attn_bias=None):
        if context is not None or attn_bias is not None:
            raise ValueError("Prototype supports unmasked temporal self-mixing only")
        y = self.forward_mixer(x)
        if self.reverse_mixer is not None:
            y = .5 * (y + self.reverse_mixer(x.flip(1)).flip(1))
        return y


def make_temporal_student(teacher, spec=TemporalSpec(), backend="reference"):
    """Clone pretrained teacher, freeze it, replace only time_blocks[i].attn.

    Caller loads the teacher checkpoint first. New weights require distillation;
    no partial checkpoint load is presented as a trained student.
    """
    student = copy.deepcopy(teacher)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    former = getattr(student, "updateformer", student)
    if not hasattr(former, "time_blocks"):
        raise ValueError("Expected CoTracker EfficientUpdateFormer")
    replaced = []
    for index, block in enumerate(former.time_blocks):
        attention = block.attn
        if type(attention).__name__ != "Attention":
            raise ValueError("Load an unmodified teacher before replacing temporal blocks")
        parameter = next(attention.parameters())
        mixer = WindowMamba2(attention.to_q.in_features, spec, backend, attention.heads)
        block.attn = mixer.to(device=parameter.device, dtype=parameter.dtype)
        replaced.append(index)
    student.eval()
    return student, dict(replaced_layers=replaced, backend=backend, spec=asdict(spec),
                          trained=False, state_policy="reset each window and refinement",
                          trainable_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),
                          total_parameters=sum(p.numel() for p in student.parameters()))
