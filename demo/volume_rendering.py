"""Pure-PyTorch volume rendering utilities.

A drop-in, fully vectorized GPU replacement for the two ``nerfacc==0.2.1``
functions used by the demos:

- ``render_weight_from_density``
- ``accumulate_along_rays``

Samples are *packed*: ``ray_indices`` (M,) tells which ray each of the M samples
belongs to, and the samples of one ray are stored contiguously, which is exactly
what ``SparseDenseGrid.ray_sample`` produces (together with its inclusive
``ray_prefix_sum``). No Python loop over rays is used; everything is O(M).
"""

from typing import Optional

import torch


def _as_column(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, 1)


def render_weight_from_density(
    t_starts: torch.Tensor,
    t_ends: torch.Tensor,
    sigmas: torch.Tensor,
    ray_indices: torch.Tensor,
    n_rays: int,
    prefix_sum_ray_samples: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Volume rendering weights ``w_i = T_i * (1 - exp(-sigma_i * delta_i))``
    with transmittance ``T_i = exp(-sum_{j<i} sigma_j * delta_j)`` per ray.

    Args:
        t_starts: (M, 1) start of each sample interval along its ray.
        t_ends: (M, 1) end of each sample interval along its ray.
        sigmas: (M, 1) density per sample.
        ray_indices: (M,) ray index per sample. Samples of a ray must be
            contiguous (grouped by ray, ascending), as returned by
            ``SparseDenseGrid.ray_sample``.
        n_rays: total number of rays.
        prefix_sum_ray_samples: (n_rays,) *inclusive* prefix sum of samples per
            ray (ray i owns samples ``[prefix[i-1], prefix[i])``). Derived from
            ``ray_indices`` when omitted.

    Returns:
        weights: (M, 1)
    """
    t_starts = _as_column(t_starts)
    t_ends = _as_column(t_ends)
    sigmas = _as_column(sigmas)

    if ray_indices.numel() == 0:
        return sigmas.new_zeros((0, 1))
    ray_indices = ray_indices.long()

    deltas = (t_ends - t_starts).clamp_min(0.0)
    sigma_delta = sigmas * deltas
    alphas = 1.0 - torch.exp(-sigma_delta)

    if prefix_sum_ray_samples is None:
        prefix_sum_ray_samples = torch.bincount(ray_indices, minlength=n_rays).cumsum(0)
    prefix_sum_ray_samples = prefix_sum_ray_samples.long().reshape(-1)
    assert prefix_sum_ray_samples.shape[0] == n_rays, (
        f"prefix_sum_ray_samples has {prefix_sum_ray_samples.shape[0]} entries, "
        f"expected n_rays={n_rays}"
    )
    # First sample index of every ray (== exclusive prefix sum).
    ray_starts = torch.cat([prefix_sum_ray_samples.new_zeros(1), prefix_sum_ray_samples[:-1]])

    # Per-ray exclusive cumsum from a global one. Accumulate in float64: a global
    # float32 cumsum over millions of samples loses the precision needed for the
    # difference of two large partial sums.
    cs = sigma_delta.double().cumsum(0)
    excl_global = cs - sigma_delta.double()
    base = excl_global[ray_starts[ray_indices]]
    excl_cumsum = (excl_global - base).to(sigma_delta.dtype)

    trans = torch.exp(-excl_cumsum)
    return trans * alphas


def accumulate_along_rays(
    weights: torch.Tensor,
    ray_indices: torch.Tensor,
    values: Optional[torch.Tensor],
    n_rays: int,
) -> torch.Tensor:
    """Sum ``weights * values`` of the samples of each ray.

    Args:
        weights: (M, 1) rendering weights.
        ray_indices: (M,) ray index per sample.
        values: (M, C) per-sample values, or None to accumulate the weights.
        n_rays: total number of rays.

    Returns:
        (n_rays, C) accumulated values, or (n_rays, 1) accumulated weights.
    """
    weights = _as_column(weights)
    if values is None:
        num_channels = 1
    else:
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        num_channels = values.shape[-1]

    if ray_indices.numel() == 0:
        dtype = weights.dtype if values is None else torch.promote_types(weights.dtype, values.dtype)
        return weights.new_zeros((n_rays, num_channels), dtype=dtype)

    src = weights if values is None else weights * values
    out = src.new_zeros((n_rays, num_channels))
    return out.index_add_(0, ray_indices.long(), src)
