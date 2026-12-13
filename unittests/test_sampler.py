"""Ray near/far estimation and sampling on the sparse-dense grid."""
import pytest
import torch

from ash import UnBoundedSparseDenseGrid

device = torch.device("cuda:0")
GRID_DIM = 8


def _make_grid(grid_coords, cell_size=1.0):
    """Unbounded grid with the given occupied grids. With cell_size 1 world
    units are cells; a grid covers [8 * c, 8 * c + 8) along each axis."""
    grid = UnBoundedSparseDenseGrid(
        3, 1000, 1, GRID_DIM, cell_size=cell_size, device=device
    )
    coords = torch.tensor(grid_coords, dtype=torch.float32, device=device)
    # Points in the middle of the grids, in world units
    grid.spatial_init_((coords + 0.5) * GRID_DIM * cell_size, dilation=0)
    assert grid.engine.size() == len(grid_coords)
    return grid


def _dense_coords(n=4):
    return [[x, y, z] for x in range(n) for y in range(n) for z in range(n)]


def _rays(origins, directions):
    return (
        torch.tensor(origins, dtype=torch.float32, device=device),
        torch.tensor(directions, dtype=torch.float32, device=device),
    )


class TestRayFindNearFar:
    def test_origin_outside_bbox(self):
        # Used to break out of the march immediately when starting outside
        grid = _make_grid(_dense_coords())
        o, d = _rays([[-10.0, 16, 16]], [[1.0, 0, 0]])
        near, far = grid.ray_find_near_far(o, d, t_min=0.0, t_max=100.0, t_step=1.0)
        assert near.item() == pytest.approx(10.0, abs=1e-4)
        assert far.item() == pytest.approx(42.0, abs=1e-4)

    def test_origin_inside_bbox(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays([[16.0, 16, 16]], [[0.0, 0, 1]])
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.item() == pytest.approx(0.0, abs=1e-4)
        assert far.item() == pytest.approx(16.0, abs=1e-4)

    def test_t_range_clips(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays([[-10.0, 16, 16]], [[1.0, 0, 0]])
        near, far = grid.ray_find_near_far(o, d, t_min=15.0, t_max=30.0, t_step=1.0)
        assert near.item() == pytest.approx(15.0, abs=1e-4)
        assert far.item() == pytest.approx(30.0, abs=1e-4)

        # The valid range ends before the box
        near, far = grid.ray_find_near_far(o, d, t_min=0.0, t_max=5.0, t_step=1.0)
        assert near.item() == -1 and far.item() == -1

    def test_near_is_first_hit_far_is_last_hit(self):
        # Occupied: grid x in {0, 3} along the ray y=z=4. Used to shrink near on
        # every hit, drifting to the last hit.
        grid = _make_grid([[0, 0, 0], [3, 0, 0], [3, 3, 3]])
        o, d = _rays([[-10.0, 4, 4]], [[1.0, 0, 0]])
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.item() == pytest.approx(10.0, abs=1e-4)
        assert far.item() == pytest.approx(42.0, abs=1e-4)

    def test_only_first_grid_occupied(self):
        grid = _make_grid([[0, 0, 0], [3, 3, 3]])
        o, d = _rays([[-10.0, 4, 4]], [[1.0, 0, 0]])
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.item() == pytest.approx(10.0, abs=1e-4)
        assert far.item() == pytest.approx(18.0, abs=1e-4)

    def test_missing_rays(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays(
            [
                [-10.0, 100, 16],  # passes beside the box
                [-10.0, 16, 16],  # points away
                [-10.0, 16, 16],  # parallel to a face, outside of its slab
                [16.0, 16, 100],  # outside, parallel
            ],
            [[1.0, 0, 0], [-1.0, 0, 0], [0.0, 1, 0], [0.0, 1, 0]],
        )
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert (near == -1).all() and (far == -1).all()

    def test_ray_inside_bbox_but_empty_space(self):
        grid = _make_grid([[0, 0, 0], [3, 3, 3]])
        # y in grid 3, z in grid 0: grids (*, 3, 0) are all empty
        o, d = _rays([[-10.0, 28, 4]], [[1.0, 0, 0]])
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.item() == -1 and far.item() == -1

    def test_many_rays_and_world_scale(self):
        n = 5000  # more rays than a single block
        scale = 0.5
        grid = _make_grid(_dense_coords(), cell_size=scale)
        y = torch.rand(n, device=device) * 31 + 0.5
        o = torch.stack([torch.full_like(y, -10), y, torch.full_like(y, 16)], -1) * scale
        d = torch.zeros(n, 3, device=device)
        d[:, 0] = 1.0
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.shape == (n,) and far.shape == (n,)
        assert torch.allclose(near, torch.full_like(near, 10 * scale), atol=1e-4)
        assert torch.allclose(far, torch.full_like(far, 42 * scale), atol=1e-4)

    def test_no_rays(self):
        grid = _make_grid(_dense_coords())
        o, d = torch.empty(0, 3, device=device), torch.empty(0, 3, device=device)
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        assert near.shape == (0,) and far.shape == (0,)


class TestRaySample:
    def _sample(self, grid, o, d, max_samples=32):
        near, far = grid.ray_find_near_far(o, d, 0.0, 100.0, 1.0)
        out = grid.ray_sample(o, d, near, far, max_samples)
        return near, far, out

    def test_dense_samples(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays([[-10.0, 16, 16], [-10.0, 100, 16], [16.0, 16, 16]], [[1.0, 0, 0]] * 2 + [[0.0, 0, 1]])
        near, far, (ray_indices, t_nears, t_fars, prefix) = self._sample(grid, o, d)

        # (near, far, step) = (10, 42, 1), miss, (0, 16, 0.7)
        counts = torch.diff(prefix, prepend=prefix.new_zeros(1))
        assert counts[0] == 32 and counts[1] == 0
        assert counts[2].item() == pytest.approx(16 / 0.7, abs=1.01)
        assert prefix[-1] == len(ray_indices) == len(t_nears) == len(t_fars)
        assert set(ray_indices.tolist()) == {0, 2}

        for r in (0, 2):
            sel = ray_indices == r
            tn, tf = t_nears[sel], t_fars[sel]
            assert tn[0].item() == pytest.approx(near[r].item(), abs=1e-4)
            # Contiguous intervals covering the range
            assert torch.allclose(tn[1:], tf[:-1], atol=1e-4)
            assert (tf > tn).all()
            assert tf[-1].item() >= far[r].item() - 1e-3

    def test_gap_does_not_inflate_intervals(self):
        # Occupied grids x=0 and x=3, empty in between: the first sample after
        # the gap used to start in the middle of the empty space.
        grid = _make_grid([[0, 0, 0], [3, 0, 0], [3, 3, 3]])
        o, d = _rays([[-10.0, 4, 4]], [[1.0, 0, 0]])
        near, far, (ray_indices, t_nears, t_fars, prefix) = self._sample(grid, o, d)
        assert near.item() == pytest.approx(10.0) and far.item() == pytest.approx(42.0)

        assert len(t_nears) == 16
        assert ((t_fars - t_nears) <= 1.0 + 1e-4).all()
        # 8 samples in x in [0, 8), 8 in [24, 32)
        assert t_nears[0].item() == pytest.approx(10.0, abs=1e-4)
        assert t_fars[7].item() == pytest.approx(18.0, abs=1e-4)
        assert t_nears[8].item() >= 34.0 - 1e-3
        assert t_fars[-1].item() == pytest.approx(42.0, abs=1e-4)
        # Sample positions lie in occupied space
        x = -10.0 + 0.5 * (t_nears + t_fars)
        assert (((x >= 0) & (x < 8)) | ((x >= 24) & (x < 32))).all()

    def test_rays_missing_the_grid(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays([[-10.0, 100, 16]] * 3, [[1.0, 0, 0]] * 3)
        _, _, (ray_indices, t_nears, t_fars, prefix) = self._sample(grid, o, d)
        assert len(ray_indices) == len(t_nears) == len(t_fars) == 0
        assert prefix.shape == (3,) and (prefix == 0).all()

    def test_negative_near_gets_no_samples(self):
        grid = _make_grid(_dense_coords())
        o, d = _rays([[-10.0, 16, 16]] * 2, [[1.0, 0, 0]] * 2)
        nears = torch.tensor([-1.0, 10.0], device=device)
        fars = torch.tensor([42.0, 42.0], device=device)
        ray_indices, t_nears, t_fars, prefix = grid.ray_sample(o, d, nears, fars, 32)
        assert prefix.tolist() == [0, 32]
        assert (ray_indices == 1).all()

    def test_no_rays(self):
        grid = _make_grid(_dense_coords())
        o, d = torch.empty(0, 3, device=device), torch.empty(0, 3, device=device)
        e = torch.empty(0, device=device)
        ray_indices, t_nears, t_fars, prefix = grid.ray_sample(o, d, e, e, 32)
        assert len(ray_indices) == len(t_nears) == len(t_fars) == len(prefix) == 0

    def test_many_rays(self):
        n = 5000
        grid = _make_grid(_dense_coords())
        y = torch.rand(n, device=device) * 31 + 0.5
        o = torch.stack([torch.full_like(y, -10), y, torch.full_like(y, 16)], -1)
        d = torch.zeros(n, 3, device=device)
        d[:, 0] = 1.0
        _, _, (ray_indices, t_nears, t_fars, prefix) = self._sample(grid, o, d)
        assert prefix.shape == (n,)
        assert len(ray_indices) == 32 * n
        assert torch.equal(prefix, 32 * torch.arange(1, n + 1, device=device))
        assert torch.equal(ray_indices, torch.arange(n, device=device).repeat_interleave(32))

    def test_world_scale(self):
        scale = 0.25
        grid = _make_grid(_dense_coords(), cell_size=scale)
        o, d = _rays([[-10.0 * scale, 16 * scale, 16 * scale]], [[1.0, 0, 0]])
        near, far, (ray_indices, t_nears, t_fars, prefix) = self._sample(grid, o, d)
        assert near.item() == pytest.approx(10 * scale, abs=1e-4)
        assert far.item() == pytest.approx(42 * scale, abs=1e-4)
        assert len(t_nears) == 32
        assert t_nears[0].item() == pytest.approx(10 * scale, abs=1e-4)
