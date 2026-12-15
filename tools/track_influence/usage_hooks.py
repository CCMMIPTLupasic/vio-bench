"""Ablation hooks for the 13 December Balanced GPU overlay.

Install immediately before run_online.main(), in an isolated worker with
the lab sparse_frontend module. No change to standard TWIG unless installed.
See USAGE.md for assumptions and the artifacts for the exact runner.
"""

import dataclasses

import torch


def gradient(result):
    res, _, target, _, w = result
    return (target[0].transpose(-1, -2) @ (res[0] * w[0])).squeeze(-1)


def inspect(model, plain, current):
    # Non-self factors only. Measure force before Schur and the joint step.
    mask = model.pixel_support & (model.ii != model.jj) & (model.membership > 0)
    if not mask.any():
        return
    C = model.o.covariance_px2
    trace = (C[:, 0, 0] + C[:, 1, 1] - 2).clamp_min(0)
    mult = model.o.valid_revision_count >= 2
    g0, g1 = gradient(plain), gradient(current)
    stats = model.summary.setdefault("spread_probe", {})
    stats["sampled_steps"] = stats.get("sampled_steps", 0) + 1
    for name, pick in [
        ("all", mask),
        ("latest", mask & (model.jj == model.jj[mask].max())),
        ("depth", mask & model.depth_support),
    ]:
        summary = stats.setdefault(name, {})
        counts = {
            "n": pick,
            "multi": mult & pick,
            "trace_gt_0p1": (trace > 0.1) & pick,
            "trace_gt_1": (trace > 1) & pick,
        }
        for label, vec in counts.items():
            summary[label] = summary.get(label, 0) + int(vec.sum())
        for part, ids in [("trans", slice(0, 3)), ("rot", slice(3, 6))]:
            x, y = g0[pick, ids], g1[pick, ids]
            v = x.norm(dim=-1)
            change = (y - x).norm(dim=-1)
            for label, total in [
                ("l1", v.sum()),
                ("change", change.sum()),
                ("over10", ((change > 0.1 * v) & (v > 1e-8)).sum()),
                ("small", ((y.norm(dim=-1) < 0.9 * v) & (v > 1e-8)).sum()),
                ("large", ((y.norm(dim=-1) > 1.1 * v) & (v > 1e-8)).sum()),
            ]:
                key = part + "_" + label
                summary[key] = summary.get(key, 0.0) + float(total)


def fresh_cov(kk, ii, jj, counts, C, valid, shuffle=False):
    """Match within track; no extrapolated coordinate or new track."""
    if not kk.numel():
        return C, 0, 0
    now = jj.max()
    newest = (jj == now) & (counts == 1) & valid
    history = (jj == now - 2) & (counts == 2) & valid
    # Canonical observations are unique by (kk,jj). No row for missing history.
    ids = torch.where(newest)[0]
    prev = torch.where(history)[0]
    if not len(prev) or not len(ids):
        return C, len(ids), 0
    keys, order = kk[prev].sort()
    idx = torch.searchsorted(keys, kk[ids]).clamp_max(len(keys) - 1)
    good = keys[idx] == kk[ids]
    a = ids[good]
    b = prev[order[idx[good]]]
    if shuffle and len(a):
        s = ii[a].argsort(stable=True)
        a, b = a[s], b[s]
        _, sizes = torch.unique_consecutive(ii[a], return_counts=True)
        ends = sizes.cumsum(0)
        dest = torch.arange(len(a), device=ids.device) + 1
        dest[ends - 1] = ends - sizes
        b = b[dest]
    updated = C.clone()
    noise = 0.5 * (C[b, 0, 0] + C[b, 1, 1])
    updated[a] = torch.eye(2, device=C.device, dtype=C.dtype) * noise[:, None, None]
    return updated, len(ids), len(a)


def install(mode):
    from tools.native_joint import sparse_frontend

    assert mode in ("probe", "shuffle", "amplified", "pooled", "fresh", "placebofresh")
    original = sparse_frontend.install

    def configure(slam):
        original(slam)
        model = slam.joint_revision_model
        assert model.packet_motion and model.sigma == 1.0
        model.summary["ablation"] = mode
        select = model.select
        rows = model.rows

        def select_new(*a, **kw):
            result = select(*a, **kw)
            C = model.o.covariance_px2
            I = torch.eye(2, dtype=C.dtype, device=C.device)
            valid = (model.raw > 0).all(-1) & (model.ii != model.jj)
            multi = (model.o.valid_revision_count >= 2) & valid
            if mode == "shuffle":
                # Deterministic cyclic permutation within identical source/target/count strata.
                idx = torch.where(multi)[0]
                if idx.numel():
                    if (
                        model.jj[idx].max() >= 100000
                        or model.o.valid_revision_count[idx].max() >= 100
                    ):
                        raise ValueError(
                            "Shuffle grouping exceeds experiment key limits"
                        )
                    key = (
                        model.ii[idx] * 100000 + model.jj[idx]
                    ) * 100 + model.o.valid_revision_count[idx]
                    sort = key.argsort(stable=True)
                    ids = idx[sort]
                    _, counts = torch.unique_consecutive(key[sort], return_counts=True)
                    end = counts.cumsum(0)
                    dest = torch.arange(len(ids), device=ids.device) + 1
                    dest[end - 1] = end - counts
                    D = C.clone()
                    D[ids] = C[ids[dest]]
                    model.o = dataclasses.replace(model.o, covariance_px2=D)
            if mode == "amplified":
                model.o = dataclasses.replace(model.o, covariance_px2=I + 16 * (C - I))
            if mode == "pooled" and model.kk.numel():
                # Per-track mean soft reliability across pixels with actual revisions.
                # Apply outside Student-t to pixel and depth, including first estimates.
                tr = (0.5 * (C[:, 0, 0] + C[:, 1, 1]) - 1).clamp_min(0)
                count = C.new_zeros(int(model.kk.max()) + 1)
                total = torch.zeros_like(count)
                count.scatter_add_(0, model.kk, multi.to(C.dtype))
                total.scatter_add_(0, model.kk, multi.to(C.dtype) / (1 + tr))
                trust = (1 + total) / (1 + count)
                model.membership = model.membership * torch.where(
                    valid, trust[model.kk], 1.0
                )
                model.summary["pooled_rows_below_095"] = int(
                    (valid & (trust[model.kk] < 0.95)).sum()
                )
            if mode in ("fresh", "placebofresh"):
                D, eligible, used = fresh_cov(
                    model.kk,
                    model.ii,
                    model.jj,
                    model.o.valid_revision_count,
                    C,
                    valid,
                    mode == "placebofresh",
                )
                model.o = dataclasses.replace(model.o, covariance_px2=D)
                stats = model.summary.setdefault("borrow", {"eligible": 0, "used": 0})
                stats["eligible"] += eligible
                stats["used"] += used
            return result

        model.select = select_new
        number = 0

        def probe(*a, **kw):
            nonlocal number
            number += 1
            if number % 20 != 1:
                return rows(*a, **kw)
            saved = model.o
            C = saved.covariance_px2
            model.o = dataclasses.replace(
                saved,
                covariance_px2=torch.eye(2, device=C.device, dtype=C.dtype).expand_as(
                    C
                ),
            )
            model.data_version = -1
            try:
                plain = rows(*a, **kw)
            finally:
                model.o = saved
                model.data_version = -1
            current = rows(*a, **kw)
            inspect(model, plain, current)
            return current

        if mode == "probe":
            model.rows = probe
        print("INSTALLED", mode, type(model).__module__, flush=True)

    sparse_frontend.install = configure
