"""Spatial initialization, neighbor tables, filtering and surface extraction
of the sparse-dense grids."""
import numpy as np
import pytest
import torch

import ash
from ash import BoundedSparseDenseGrid, SparseDenseGrid, UnBoundedSparseDenseGrid

device = torch.device("cuda:0")


def _grid_coord_set(grid):
    coords, _ = grid.engine.items()
    return {tuple(c) for c in coords.tolist()}


def _dense_block_points(grid_dim, n):
    """Points (in cell units) in the center of the grids [0, n)^3."""
    r = torch.arange(n, dtype=torch.float32, device=device)
    coords = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
    return (coords + 0.5) * grid_dim


class TestSpatialInit:
    def test_alias(self):
        assert ash.UnboundedSparseDenseGrid is ash.UnBoundedSparseDenseGrid

    @pytest.mark.parametrize("bidirectional", [False, True])
    def test_dilation_on_few_points(self, bidirectional):
        # The dedup hash set used to be sized by the number of input points,
        # overflowing as soon as the dilation produced more neighbors.
        grid = SparseDenseGrid(3, 2000, 1, 4, device=device)
        grid_coords = torch.tensor(
            [[0, 0, 0], [10, 10, 10], [20, 0, -5]], dtype=torch.int, device=device
        )
        points = (grid_coords + 0.5) * 4
        out_coords, cells, indices, cell_indices = grid.spatial_init_(
            points, dilation=1, bidirectional=bidirectional
        )

        offsets = range(-1, 2) if bidirectional else range(0, 2)
        expected = {
            (x + i, y + j, z + k)
            for x, y, z in grid_coords.tolist()
            for i in offsets
            for j in offsets
            for k in offsets
        }
        assert len(expected) == 3 * (27 if bidirectional else 8)
        assert grid.engine.size() == len(expected)
        assert _grid_coord_set(grid) == expected
        assert {tuple(c) for c in out_coords.view(-1, 3).tolist()} == expected
        assert out_coords.shape == (len(expected), 1, 3)
        assert indices.shape == (len(expected), 1)
        assert cells.shape == (1, 64, 3) and cell_indices.shape == (1, 64)

    @pytest.mark.parametrize("bidirectional", [False, True])
    def test_many_points_dilation(self, bidirectional):
        # A 640x480 depth frame unprojects to ~300k points that fall into a few
        # hundred sparse grids. The dilated temporary must scale with the number of
        # unique grids, not with the number of points (300k x 125 = 37M slots).
        grid_dim = 8
        grid = SparseDenseGrid(3, 20000, 1, grid_dim, device=device)
        g = torch.Generator(device="cpu").manual_seed(0)
        points = torch.rand(300_000, 3, generator=g) * torch.tensor([6.0, 5.0, 3.0]) * grid_dim
        points = points.to(device)

        out_coords, _, indices, _ = grid.spatial_init_(
            points, dilation=2, bidirectional=bidirectional
        )

        base = torch.unique(torch.floor(points / grid_dim).int(), dim=0).cpu().tolist()
        offsets = range(-2, 3) if bidirectional else range(0, 3)
        expected = {
            (x + i, y + j, z + k)
            for x, y, z in base
            for i in offsets
            for j in offsets
            for k in offsets
        }
        assert grid.engine.size() == len(expected)
        assert _grid_coord_set(grid) == expected
        assert out_coords.shape == (len(expected), 1, 3)
        assert indices.shape == (len(expected), 1)

    def test_single_point_dilation(self):
        grid = SparseDenseGrid(3, 200, 1, 4, device=device)
        grid.spatial_init_(torch.full((1, 3), 2.0, device=device), 2, True)
        assert grid.engine.size() == 5**3

    def test_empty_points(self):
        grid = SparseDenseGrid(3, 100, 1, 4, device=device)
        coords, cells, indices, cell_indices = grid.spatial_init_(
            torch.empty(0, 3, device=device), dilation=1
        )
        assert coords.shape == (0, 1, 3) and indices.shape == (0, 1)
        assert cells.shape == (1, 64, 3) and cell_indices.shape == (1, 64)
        assert grid.engine.size() == 0

    def test_overflow_is_reported(self):
        grid = SparseDenseGrid(3, 10, 1, 4, device=device)
        with pytest.warns(UserWarning, match="dropped"), pytest.raises(
            RuntimeError, match="capacity"
        ):
            grid.spatial_init_(torch.full((1, 3), 2.0, device=device), 1, True)

    def test_lut_invalidated_by_incremental_init(self):
        grid = SparseDenseGrid(3, 100, 3, 2, device=device)
        # Only the origin grid: any interpolation needs missing neighbors
        grid.spatial_init_(torch.full((1, 3), 0.5, device=device), dilation=0)

        x = torch.tensor([[1.5, 0.5, 0.5], [0.5, 0.5, 0.5]], device=device)
        _, masks = grid(x, interpolation="linear")  # builds the LUT
        # The first query reaches into the missing +x block, so it is invalid
        assert masks.tolist() == [False, True]
        assert grid.lut_grid_nb2grid_idx is not None

        # Allocate the positive neighbors of the origin grid
        grid.spatial_init_(torch.full((1, 3), 0.5, device=device), dilation=1)
        assert grid.engine.size() == 8
        assert grid.grid_coords is None and grid.lut_grid_nb2grid_idx is None

        # Linear field: embedding = cell coordinate
        gc, cc, gi, ci = grid.items()
        with torch.no_grad():
            grid.embeddings[gi, ci] = (gc * grid.grid_dim + cc).float()
        out, masks = grid(x, interpolation="linear")
        assert masks.all()
        # Used to be zeros: a stale LUT marked the new neighbors as missing
        assert torch.allclose(out, x, atol=1e-5)
        assert grid.lut_grid_nb2grid_idx is not None

    def test_unbounded_bbox_follows_active_grids(self):
        grid = UnBoundedSparseDenseGrid(3, 100, 1, 4, cell_size=0.5, device=device)
        with pytest.raises(RuntimeError, match="empty grid"):
            grid.compute_bbox_()

        grid.spatial_init_(torch.zeros(1, 3, device=device), dilation=0)
        bbox_min, bbox_max = grid.get_bbox()
        assert torch.allclose(bbox_min, torch.zeros(3, device=device))
        assert torch.allclose(bbox_max, torch.full((3,), 2.0, device=device))

        grid.spatial_init_(torch.full((1, 3), 5.0, device=device), dilation=0)
        bbox_min, bbox_max = grid.get_bbox()
        assert torch.allclose(bbox_max, torch.full((3,), 6.0, device=device))


class TestBounded:
    def _grid(self, sparse_grid_dim=4, capacity=1000):
        return BoundedSparseDenseGrid(
            3,
            capacity,
            1,
            grid_dim=4,
            sparse_grid_dim=sparse_grid_dim,
            device=device,
        )

    def test_dense_init(self):
        grid = self._grid()
        grid.dense_init_()
        assert grid.engine.size() == 64
        coords = _grid_coord_set(grid)
        assert coords == {
            (x, y, z) for x in range(4) for y in range(4) for z in range(4)
        }

    def test_dense_init_needs_capacity(self):
        grid = self._grid(capacity=63)
        with pytest.raises(ValueError, match="num_embeddings"):
            grid.dense_init_()

    def test_dense_init_invalidates_lut(self):
        grid = self._grid()
        grid.spatial_init_(torch.zeros(1, 3, device=device), dilation=0)
        grid.construct_grid_neighbor_lut_(1, False)
        grid.dense_init_()
        assert grid.lut_grid_nb2grid_idx is None

    def test_spatial_init_out_of_bound(self):
        grid = self._grid()
        points = torch.tensor(
            [
                [0.0, 0.0, 0.0],  # center
                [5.0, 5.0, 5.0],  # far outside
                [-3.0, 0.0, 0.0],  # outside along one axis
                [1.2, 0.0, 0.0],  # just outside
            ],
            device=device,
        )
        grid.spatial_init_(points, dilation=1, bidirectional=True)
        coords = _grid_coord_set(grid)
        assert all(0 <= c < 4 for xyz in coords for c in xyz)
        # The center falls into grid 1 (cell 7.5 / 4), its dilation gives 0..2
        assert coords == {
            (x, y, z) for x in range(3) for y in range(3) for z in range(3)
        }

    def test_spatial_init_all_out_of_bound(self):
        grid = self._grid()
        coords, _, indices, _ = grid.spatial_init_(
            torch.full((5, 3), 10.0, device=device), dilation=1, bidirectional=True
        )
        assert len(coords) == 0 and len(indices) == 0
        assert grid.engine.size() == 0

    def test_default_device(self):
        grid = BoundedSparseDenseGrid(3, 10, 1, grid_dim=2, sparse_grid_dim=2)
        assert grid.device.type == "cuda"


class TestFilter:
    def _dense_grid(self, n=3, grid_dim=4, dim=2):
        grid = SparseDenseGrid(3, n**3, dim, grid_dim, device=device)
        grid.spatial_init_(_dense_block_points(grid_dim, n), dilation=0)
        assert grid.engine.size() == n**3
        return grid

    def test_gaussian_filter_preserves_constants_inside(self):
        grid = self._dense_grid()
        with torch.no_grad():
            grid.embeddings.fill_(1.0)
        grid.gaussian_filter_(3, 1.0)

        gc, cc, gi, ci = grid.items()
        coords = (gc * grid.grid_dim + cc).view(-1, 3)
        values = grid.embeddings[gi, ci].view(-1, grid.embedding_dim)
        interior = ((coords >= 1) & (coords <= 3 * 4 - 2)).all(dim=-1)
        assert interior.sum() == 10**3
        assert torch.allclose(values[interior], torch.ones_like(values[interior]), atol=1e-5)
        # Border cells miss neighbors outside of the grids and get less mass
        assert (values[~interior] < 1 - 1e-3).all()

    def test_gaussian_filter_impulse_response(self):
        import scipy.stats as st

        grid = self._dense_grid()
        center = torch.tensor([[1.0, 1.0, 1.0]], device=device) * 4 + 1  # cell (5,5,5)
        grid_idx, cell_idx, _, masks = grid.query(center)
        assert masks.all()
        with torch.no_grad():
            grid.embeddings.zero_()
            grid.embeddings[grid_idx, cell_idx] = 1.0
        grid.gaussian_filter_(3, 1.0)

        k1 = np.diff(st.norm.cdf(np.linspace(-1, 1, 4)))
        k1 = k1 / k1.sum()
        kernel = np.einsum("i,j,k->ijk", k1, k1, k1)

        gc, cc, gidx, cidx = grid.items()
        coords = (gc * grid.grid_dim + cc).view(-1, 3)
        values = grid.embeddings[gidx, cidx].view(-1, grid.embedding_dim)[:, 0]
        total = values.sum().item()
        assert abs(total - 1.0) < 1e-5

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    target = torch.tensor([5 + dx, 5 + dy, 5 + dz], device=device)
                    sel = (coords == target).all(dim=-1)
                    assert sel.sum() == 1
                    assert values[sel].item() == pytest.approx(
                        kernel[dx + 1, dy + 1, dz + 1], abs=1e-6
                    )

    def test_convolution_masks_and_shape(self):
        grid = self._dense_grid(n=2, dim=3)
        weights = torch.zeros(3, 3, 3, 3, device=device)
        weights[1, 1, 1] = 1.0  # identity
        inputs = torch.rand_like(grid.embeddings)
        out = grid.convolution(inputs, weights)
        assert out.shape == inputs.shape
        assert torch.allclose(out, inputs)

    def test_convolution_float64(self):
        grid = self._dense_grid(n=2, dim=1)
        grid.embeddings.data = grid.embeddings.data.double()
        weights = torch.zeros(3, 3, 3, 1, device=device, dtype=torch.float64)
        weights[1, 1, 1] = 2.0
        inputs = torch.rand_like(grid.embeddings)
        assert torch.allclose(grid.convolution(inputs, weights), 2 * inputs)


class TestSurface:
    radius = 1.0
    cell_size = 0.05

    def _sphere(self, dtype=torch.float32, center=(0.0, 0.0, 0.0)):
        grid = UnBoundedSparseDenseGrid(
            3, 3000, 1, 8, cell_size=self.cell_size, device=device
        )
        center = torch.tensor(center, device=device)
        lin = torch.linspace(-1.5, 1.5, 61, device=device)
        points = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).view(-1, 3)
        grid.spatial_init_(points + center, dilation=1)

        gc, cc, gi, ci = grid.items()
        world = grid.cell_to_world(gc, cc).view(len(gc), -1, 3)
        sdf = (world - center).norm(dim=-1) - self.radius
        tsdfs = torch.zeros(grid.num_embeddings, grid.num_cells_per_grid, 1, device=device)
        weights = torch.zeros_like(tsdfs)
        tsdfs[gi.view(-1), :, 0] = sdf
        weights[gi.view(-1)] = 1.0
        return grid, tsdfs.to(dtype), weights.to(dtype), center

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_marching_cubes_on_sphere(self, dtype):
        grid, tsdfs, weights, center = self._sphere(dtype, center=(0.13, -0.07, 0.21))
        mesh = grid.marching_cubes(tsdfs, weights)
        assert mesh is not None

        vertices = torch.from_numpy(mesh.vertex.positions.numpy()).to(device)
        triangles = torch.from_numpy(mesh.triangle.indices.numpy()).long().to(device)
        assert len(vertices) > 1000 and len(triangles) > 2000
        assert triangles.min() >= 0 and triangles.max() < len(vertices)

        radii = (vertices - center).norm(dim=-1)
        assert (radii - self.radius).abs().max() < 2e-3
        assert torch.isfinite(vertices).all()

        # Closed surface: area close to the analytic sphere
        tri = vertices[triangles]
        area = 0.5 * torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1).sum()
        assert area.item() == pytest.approx(4 * np.pi * self.radius**2, rel=0.02)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_isosurface_vertices_on_sphere(self, dtype):
        grid, tsdfs, weights, center = self._sphere(dtype)
        pcd = grid.marching_cubes(tsdfs, weights, vertices_only=True)
        assert pcd is not None
        points = torch.from_numpy(pcd.point.positions.numpy()).to(device)
        assert len(points) > 1000
        assert ((points - center).norm(dim=-1) - self.radius).abs().max() < 2e-3

    def test_marching_cubes_without_surface(self):
        grid, tsdfs, weights, _ = self._sphere()
        assert grid.marching_cubes(tsdfs + 10.0, weights) is None
        assert grid.marching_cubes(tsdfs, torch.zeros_like(weights)) is None

    def test_marching_cubes_callbacks_default(self):
        grid, tsdfs, weights, center = self._sphere()
        mesh = grid.marching_cubes(
            tsdfs, weights, normal_fn=lambda p: torch.nn.functional.normalize(p - center)
        )
        assert "normals" in mesh.vertex

    def test_marching_cubes_empty_grid(self):
        grid = UnBoundedSparseDenseGrid(3, 10, 1, 4, cell_size=0.1, device=device)
        tsdfs = torch.zeros(10, 64, 1, device=device)
        assert grid.marching_cubes(tsdfs, tsdfs + 1) is None
        assert grid.marching_cubes(tsdfs, tsdfs + 1, vertices_only=True) is None


class TestBoundaryMask:
    """Interpolating queries whose corners reach into unallocated blocks
    return zero features, and must not be reported as valid."""

    def _grid(self):
        grid = SparseDenseGrid(3, 10, 1, 4, device=device)
        # A single allocated block [0, 4)^3 in cell units.
        grid.spatial_init_(torch.full((1, 3), 2.0, device=device), dilation=0)
        assert grid.engine.size() == 1
        with torch.no_grad():
            grid.embeddings.fill_(1.0)
        return grid

    @pytest.mark.parametrize("interpolation", ["linear", "smooth_step"])
    def test_interior_and_boundary(self, interpolation):
        grid = self._grid()
        x = torch.tensor(
            [
                [1.5, 1.5, 1.5],  # interior: all 8 corners in the block
                [3.5, 1.5, 1.5],  # +x corner in unallocated block
                [1.5, 3.5, 1.5],  # +y corner in unallocated block
                [1.5, 1.5, 3.5],  # +z corner in unallocated block
                [3.5, 3.5, 3.5],  # all +x/+y/+z corners outside
                [10.5, 1.5, 1.5],  # block itself unallocated
            ],
            device=device,
        )
        features, masks = grid(x, interpolation=interpolation)
        assert masks.tolist() == [True, False, False, False, False, False]
        assert features[0].item() == pytest.approx(1.0)
        assert (features[1:] == 0).all()

    def test_nearest_keeps_block_mask(self):
        grid = self._grid()
        x = torch.tensor(
            [[1.5, 1.5, 1.5], [3.5, 3.5, 3.5], [10.5, 1.5, 1.5]], device=device
        )
        features, masks = grid(x, interpolation="nearest")
        assert masks.tolist() == [True, True, False]
        assert features[:2].eq(1.0).all()

    def test_empty_query(self):
        grid = self._grid()
        for interpolation in ["linear", "smooth_step"]:
            features, masks = grid(
                torch.empty(0, 3, device=device), interpolation=interpolation
            )
            assert len(features) == 0 and len(masks) == 0
