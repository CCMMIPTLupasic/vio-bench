from types import SimpleNamespace

import pytest
import torch

from .spatial import attach_spatial, normalized_factors, triggered


def test_mass_and_nearest_neighbor():
    pair = torch.tensor([2, 2, 2, 4, 4, 4, 5])
    slot = torch.tensor([0, 2, 1, 1, 2, 0, 3])
    xy = torch.tensor(
        [[0, 0], [1, 0], [180, 0], [1, 0], [2, 0], [3, 0], [0, 0]], dtype=torch.float64
    )
    w = torch.tensor([1, 0.4, 0.8, 0, 1, 0, 0], dtype=xy.dtype)
    f = normalized_factors(xy, pair, slot, 4, w)
    assert f[1] < f[0] < 1 < f[2]
    torch.testing.assert_close(f[3:], torch.ones_like(f[3:]))
    for key in pair.unique():
        sel = pair == key
        torch.testing.assert_close(w[sel].sum(), (f[sel] * w[sel]).sum())
    for i in [3, 7]:
        g = normalized_factors(xy[:i], pair[:i], slot[:i], 6, w[:i])
        torch.testing.assert_close(g, f[:i])


def test_scalar_reference():
    gen = torch.Generator().manual_seed(19)
    pair = torch.arange(40) % 4
    slot = torch.arange(40) // 4
    mass = torch.rand(40, generator=gen)
    xy = torch.rand(40, 2, generator=gen) * 140.0
    f = normalized_factors(xy, pair, slot, 10, mass)
    raw = []
    for i in range(len(mass)):
        other = (pair == pair[i]) & (slot != slot[i])
        k = 0.78 * torch.exp(-((xy[other] - xy[i]) ** 2).sum(1) / 3200)
        raw.append(1 / (1 + (k * mass[other]).sum()))
    raw = torch.stack(raw)
    for k in pair.unique():
        ids = pair == k
        want = raw[ids] * mass[ids].sum() / (mass[ids] * raw[ids]).sum()
        torch.testing.assert_close(f[ids], want)
    p = torch.randperm(40, generator=gen)
    torch.testing.assert_close(
        normalized_factors(xy[p], pair[p], slot[p], 10, mass[p]), f[p]
    )


def test_invalid_and_empty():
    i = torch.zeros(2, dtype=torch.long)
    x = torch.zeros(2, 2)
    w = torch.ones(2)
    for j in [i, i - 1, i + 5]:
        with pytest.raises(ValueError):
            normalized_factors(x, i, j, 3, w)
    assert not normalized_factors(x[:0], i[:0], i[:0], 1, w[:0]).numel()
    with pytest.raises(ValueError):
        normalized_factors(x, i, i, 1, w, sigma=0)


def test_trigger_strict_q_and_inclusive_fraction():
    a = torch.zeros(14, dtype=torch.long)
    b = a + 2
    v = torch.ones(14, dtype=torch.bool)
    mass = torch.ones(14)
    q = mass * 0.85
    q[:4] = 0
    a[0] = 2
    b[1] = 1
    v[2] = False
    mass[3] = 0
    assert not triggered(a, b, v, mass, q)
    q[4] = 0.8499
    assert triggered(a, b, v, mass, q)
    mass[3] = 1
    q[3] = 1
    assert not triggered(a, b, v, mass, q)
    assert not triggered(a, b, ~torch.ones_like(v), mass, q)


def test_frozen_until_refresh_and_restore():
    s = SimpleNamespace(P=1, M=3, N=20, patches_=torch.zeros(3, 3, 1, 1))
    s.patches_[2, 0] = 200
    a = torch.zeros(3, dtype=torch.long)
    m = SimpleNamespace(
        slam=s,
        kk=torch.arange(3),
        ii=a,
        jj=a + 1,
        raw=torch.ones(3, 2),
        buffer=SimpleNamespace(version=1),
        summary={},
    )

    def original():
        m.membership = torch.ones(3)
        return "ok"

    m.select = original
    restore = attach_spatial(m, guarded=False)
    with pytest.raises(ValueError):
        attach_spatial(m)
    assert m.select() == "ok"
    first = m.membership.clone()
    assert first[2] > 1
    s.patches_.zero_()
    m.select()
    torch.testing.assert_close(m.membership, first)
    m.buffer.version += 1
    m.select()
    torch.testing.assert_close(m.membership, torch.ones(3))
    assert m.summary["spatial"]["updates"] == 2
    restore()
    assert m.select is original
