import pytest
import torch

from demo.volume_rendering import accumulate_along_rays, render_weight_from_density

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make_packed_samples(counts, device, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    counts_t = torch.tensor(counts, dtype=torch.long)
    n_rays = len(counts)
    m = int(counts_t.sum())
    ray_indices = torch.repeat_interleave(torch.arange(n_rays), counts_t)
    prefix = counts_t.cumsum(0)

    # Contiguous intervals along each ray with random positive lengths
    lengths = torch.rand(m, 1, generator=g, dtype=dtype) * 0.5 + 0.05
    gaps = torch.rand(m, 1, generator=g, dtype=dtype) * 0.2
    t_starts = torch.zeros(m, 1, dtype=dtype)
    t_ends = torch.zeros(m, 1, dtype=dtype)
    offset = 0
    for c in counts:
        t = 0.3
        for k in range(offset, offset + c):
            t_starts[k] = t + gaps[k]
            t_ends[k] = t_starts[k] + lengths[k]
            t = float(t_ends[k])
        offset += c
    sigmas = torch.rand(m, 1, generator=g, dtype=dtype) * 5.0
    values = torch.rand(m, 3, generator=g, dtype=dtype)
    return (
        t_starts.to(device),
        t_ends.to(device),
        sigmas.to(device),
        values.to(device),
        ray_indices.to(device),
        prefix.to(device),
        n_rays,
    )


def naive_weights(t_starts, t_ends, sigmas, ray_indices, n_rays):
    weights = torch.zeros_like(sigmas)
    for r in range(n_rays):
        idx = (ray_indices == r).nonzero().flatten()
        trans = 1.0
        for i in idx:
            delta = max(float(t_ends[i] - t_starts[i]), 0.0)
            sd = float(sigmas[i]) * delta
            alpha = 1.0 - torch.exp(torch.tensor(-sd, dtype=sigmas.dtype)).item()
            weights[i] = trans * alpha
            trans = trans * torch.exp(torch.tensor(-sd, dtype=sigmas.dtype)).item()
    return weights


def naive_accumulate(weights, ray_indices, values, n_rays):
    c = 1 if values is None else values.shape[-1]
    out = torch.zeros(n_rays, c, dtype=weights.dtype, device=weights.device)
    for r in range(n_rays):
        idx = (ray_indices == r).nonzero().flatten()
        for i in idx:
            out[r] += weights[i] * (1.0 if values is None else values[i])
    return out


COUNTS = [
    [0, 1, 5, 0, 3, 17, 1, 0],  # empty, single and many-sample rays
    [4],  # one ray
    [0, 0, 0],  # no samples at all
    [2, 2, 2, 2],
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("use_prefix", [True, False])
def test_render_weight_matches_naive(device, counts, use_prefix):
    t0, t1, sig, vals, ri, prefix, n = make_packed_samples(counts, device)
    w = render_weight_from_density(
        t0, t1, sig, ri, n, prefix_sum_ray_samples=prefix if use_prefix else None
    )
    assert w.shape == (len(ri), 1)
    ref = naive_weights(t0, t1, sig, ri, n)
    torch.testing.assert_close(w, ref, rtol=1e-10, atol=1e-12)

    acc_w = accumulate_along_rays(w, ri, None, n)
    acc_c = accumulate_along_rays(w, ri, vals, n)
    assert acc_w.shape == (n, 1) and acc_c.shape == (n, 3)
    torch.testing.assert_close(acc_w, naive_accumulate(ref, ri, None, n))
    torch.testing.assert_close(acc_c, naive_accumulate(ref, ri, vals, n))
    # Rays without samples accumulate to zero; weights never exceed one per ray
    assert (acc_w <= 1.0 + 1e-12).all()
    for r, c in enumerate(counts):
        if c == 0:
            assert acc_w[r].item() == 0.0 and (acc_c[r] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_empty_input(device):
    empty_f = torch.empty(0, 1, device=device)
    empty_i = torch.empty(0, dtype=torch.long, device=device)
    w = render_weight_from_density(empty_f, empty_f, empty_f, empty_i, 4)
    assert w.shape == (0, 1) and w.device.type == torch.device(device).type
    assert w.dtype == torch.float32
    out = accumulate_along_rays(w, empty_i, torch.empty(0, 3, device=device), 4)
    assert out.shape == (4, 3) and (out == 0).all()
    out = accumulate_along_rays(w, empty_i, None, 4)
    assert out.shape == (4, 1) and (out == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_transmittance_closed_form(device):
    # Constant density through one ray of n equal segments: sum of weights = 1 - exp(-sigma * L)
    n, sigma, delta = 10, 2.0, 0.1
    t0 = (torch.arange(n, dtype=torch.float64) * delta).view(-1, 1).to(device)
    t1 = t0 + delta
    sig = torch.full((n, 1), sigma, dtype=torch.float64, device=device)
    ri = torch.zeros(n, dtype=torch.long, device=device)
    w = render_weight_from_density(t0, t1, sig, ri, 1)
    torch.testing.assert_close(
        w.sum(), torch.tensor(1 - torch.exp(torch.tensor(-sigma * n * delta)).item(), dtype=torch.float64, device=device)
    )


def test_float32_large_batch_precision():
    # The global cumsum must stay accurate for many (dense) samples in float32.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, per_ray = 5000, 64
    g = torch.Generator().manual_seed(1)
    ri = torch.arange(n).repeat_interleave(per_ray)
    prefix = torch.arange(1, n + 1) * per_ray
    t0 = torch.zeros(n * per_ray, 1, dtype=torch.float64)
    t1 = torch.rand(n * per_ray, 1, generator=g, dtype=torch.float64) * 0.5 + 0.05
    sig = torch.rand(n * per_ray, 1, generator=g, dtype=torch.float64) * 20
    ref = render_weight_from_density(t0, t1, sig, ri, n, prefix)
    w32 = render_weight_from_density(
        t0.float().to(device), t1.float().to(device), sig.float().to(device),
        ri.to(device), n, prefix.to(device),
    )
    torch.testing.assert_close(w32.double().cpu(), ref, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck(device):
    t0, t1, sig, vals, ri, prefix, n = make_packed_samples([0, 1, 4, 0, 3, 2], device)
    t0, t1, sig, vals = (x.clone().requires_grad_(True) for x in (t0, t1, sig, vals))

    def render(t0, t1, sig, vals):
        w = render_weight_from_density(t0, t1, sig, ri, n, prefix)
        return w, accumulate_along_rays(w, ri, vals, n), accumulate_along_rays(w, ri, None, n)

    assert torch.autograd.gradcheck(render, (t0, t1, sig, vals), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Same without the precomputed prefix sum
    def render_no_prefix(t0, t1, sig, vals):
        w = render_weight_from_density(t0, t1, sig, ri, n)
        return accumulate_along_rays(w, ri, vals, n)

    assert torch.autograd.gradcheck(render_no_prefix, (t0, t1, sig, vals), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Accumulation alone w.r.t. weights and values
    w = torch.rand(len(ri), 1, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda w, v: accumulate_along_rays(w, ri, v, n), (w, vals), eps=1e-6, atol=1e-5, rtol=1e-4
    )
