import numpy as np
import pytest
import torch
import torch.nn as nn
from ash import (
    SparseDenseGrid,
    SparseDenseGridQuery,
    SparseDenseGridQueryBackward,
    SirenNet,
)

np.random.seed(15213)
torch.manual_seed(15213)


# TODO: now only 3 dim keys is supported for sparse-dense grids
# TBD: better defined and general interpolation
class TestSparseDenseGrid:
    capacity = 1000
    device = torch.device("cuda:0")

    def _init_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        assert grid.embeddings.shape == (
            self.capacity,
            grid_dim**in_dim,
            embedding_dim,
        )

    def _linearize_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        indices = torch.randint(grid.num_cells_per_grid, (100,), device=self.device)
        coords = grid._delinearize_cell_indices(indices)
        indices_linearized = grid._linearize_cell_coords(coords)
        coords_delinearized = grid._delinearize_cell_indices(indices_linearized)

        assert torch.all(indices == indices_linearized)
        assert torch.all(coords == coords_delinearized)

    def _neighbor_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        indices = torch.randint(
            grid.num_cells_per_grid, (100, in_dim), device=self.device
        )
        coords = grid._delinearize_cell_indices(indices)

        nb_indices0 = grid.lut_cell_nb2cell_idx[indices, 0]
        nb_coords0 = grid._delinearize_cell_indices(nb_indices0)

        assert torch.all(nb_indices0 == indices)
        assert torch.all(nb_coords0 == coords)

        nb_indices_last = grid.lut_cell_nb2cell_idx[indices, -1]
        nb_coords_last = grid._delinearize_cell_indices(nb_indices_last)
        offset_last = torch.ones_like(nb_coords_last[0])
        nb_coords_last_expected = (coords + offset_last) % grid_dim
        assert torch.all(nb_coords_last == nb_coords_last_expected)

    def _item_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        keys = (
            torch.arange(-1, 1, 1, dtype=torch.long, device=self.device)
            .view(-1, 1)
            .tile((1, in_dim))
        )
        grid.spatial_init_(keys, dilation=0)

        grid_coords, cell_coords, grid_indices, cell_indices = grid.items()

        n = len(keys)
        m = grid_dim**in_dim

        coords = grid_coords * grid_dim + cell_coords
        assert coords.shape == (n, m, in_dim)

        features = grid.embeddings[grid_indices, cell_indices]
        assert features.shape == (n, m, embedding_dim)

    def _query_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )
        nn.init.uniform_(grid.embeddings, -1, 1)

        grid_coords = grid_dim * (
            torch.arange(-1, 2, 1, dtype=torch.int, device=self.device)
            .view(-1, 1)
            .tile((1, in_dim))
        )
        grid.spatial_init_(grid_coords, dilation=0)

        grid_coords, cell_coords, grid_indices, cell_indices = grid.items()
        coords = grid_coords * grid_dim + cell_coords
        coords = coords.view(-1, in_dim)

        grid_indices, cell_indices, offsets, masks = grid.query(coords)
        assert grid_indices.shape == (len(grid_coords) * grid_dim**in_dim,)
        assert cell_indices.shape == (len(grid_coords) * grid_dim**in_dim,)
        assert torch.allclose(offsets, torch.zeros_like(offsets))
        assert masks.all()

        features, masks = grid(coords, interpolation="nearest")
        features.sum().backward(retain_graph=True)
        assert grid.embeddings.grad is not None
        assert masks.all()
        assert torch.allclose(features, grid.embeddings[grid_indices, cell_indices])

    def _forward_block(self, in_dim, embedding_dim, grid_dim, bound=3):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=self.capacity,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        grid_coord_range = torch.arange(
            -bound, bound + 1, 1, dtype=torch.int, device=self.device
        )

        # Create a dense grid to test correctness
        grid_coords = grid_dim * torch.stack(
            torch.meshgrid(
                grid_coord_range, grid_coord_range, grid_coord_range, indexing="ij"
            ),
            dim=-1,
        ).view(-1, 3)

        grid.spatial_init_(grid_coords, dilation=0)
        grid_coords, cell_coords, grid_indices, cell_indices = grid.items()
        coords = grid_coords * grid_dim + cell_coords
        coords = coords.view(-1, in_dim).float()

        with torch.no_grad():
            grid.embeddings[grid_indices, cell_indices, :3] = coords.view(
                grid_indices.shape[0], cell_indices.shape[1], 3
            )

        # Map query to [min, max - 1) to check purely in-bound queries
        num_queries = 1000
        query_cell_coords = torch.rand(num_queries, in_dim, device=self.device)
        # min: -grid_dim * bound
        # max: grid_dim * bound - 1
        query_cell_coords = (
            2 * grid_dim * bound - 1
        ) * query_cell_coords - grid_dim * bound

        embeddings, masks = grid(query_cell_coords, interpolation="linear")
        assert torch.allclose(embeddings[..., :3], query_cell_coords)
        assert masks.all()

    def _backward_block(self, in_dim, embedding_dim, grid_dim):
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=8,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        grid_coord_range = torch.arange(0, 2, 1, dtype=torch.int, device=self.device)
        grid_coords = grid_dim * torch.stack(
            torch.meshgrid(
                grid_coord_range, grid_coord_range, grid_coord_range, indexing="ij"
            ),
            dim=-1,
        ).view(-1, 3)
        grid.spatial_init_(grid_coords, dilation=0)
        torch.nn.init.uniform_(grid.embeddings, -1, 1)

        grid_coords, cell_coords, grid_indices, cell_indices = grid.items()

        # Must make sure that after perturbation, the query is still in the same cell
        # Otherwise things could go wrong
        eps = 1e-3
        num_queries = 1000

        query_cell_coords = torch.randint(
            high=grid_dim * 2 - 1, size=(num_queries, in_dim), device=self.device
        )
        query_cell_offsets = (
            torch.rand(num_queries, in_dim, device=self.device)
        ).clamp(2 * eps, 1 - 2 * eps)
        query_positions = query_cell_coords + query_cell_offsets
        query_positions.requires_grad_(True)

        net = SirenNet(
            embedding_dim + 3, dim_hidden=128, dim_out=1, num_layers=2, w0=30.0
        ).cuda()

        grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)

        def grad_x_fn(x_input):
            x_input.requires_grad_(True)
            x = grid.transform_world_to_cell(x_input)
            grid_indices, cell_indices, offsets, masks = grid.query(x)
            assert masks.all()

            output = SparseDenseGridQuery.apply(
                grid.embeddings,
                offsets,
                grid_indices,
                cell_indices,
                masks,
                grid.lut_grid_nb2grid_idx,
                grid.lut_cell_nb2cell_idx,
                grid.lut_cell_nb2grid_nb,
                grid.grid_dim,
                "linear",
            )
            output = net(torch.cat((output, x_input), dim=-1))
            return output

        torch.autograd.gradcheck(
            grad_x_fn,
            (query_positions,),
            eps=eps,
            atol=1e-2,
            rtol=1e-2,
        )

        def grad_embedding_fn(embeddings):
            x_input = query_positions
            x = grid.transform_world_to_cell(x_input)
            grid_indices, cell_indices, offsets, masks = grid.query(x)
            assert masks.all()

            grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)

            output = SparseDenseGridQuery.apply(
                embeddings,
                offsets,
                grid_indices,
                cell_indices,
                masks,
                grid.lut_grid_nb2grid_idx,
                grid.lut_cell_nb2cell_idx,
                grid.lut_cell_nb2grid_nb,
                grid.grid_dim,
            )
            output = net(torch.cat((output, x_input), dim=-1))
            return output

        torch.autograd.gradcheck(
            grad_embedding_fn,
            (grid.embeddings,),
            eps=eps,
            atol=1e-2,
            rtol=1e-2,
        )

    def _backward_backward_block(
        self, in_dim, embedding_dim, grid_dim, interpolation, num_queries=40
    ):
        """Check all the derivatives of the interpolation in double precision:
        - gradcheck/gradgradcheck of the forward query w.r.t. embeddings and offsets
        - gradcheck of the backward query (both outputs) w.r.t. z, embeddings
          and offsets. Its derivatives are what an eikonal loss needs."""
        grid = SparseDenseGrid(
            in_dim=in_dim,
            num_embeddings=8,
            embedding_dim=embedding_dim,
            grid_dim=grid_dim,
            device=self.device,
        )

        grid_coord_range = torch.arange(0, 2, 1, dtype=torch.int, device=self.device)
        grid_coords = grid_dim * torch.stack(
            torch.meshgrid(
                grid_coord_range, grid_coord_range, grid_coord_range, indexing="ij"
            ),
            dim=-1,
        ).view(-1, 3)
        grid.spatial_init_(grid_coords, dilation=0)
        grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)

        # Queries stay in cells with all their 8 neighbors available
        query_cell_coords = torch.randint(
            high=grid_dim * 2 - 1,
            size=(num_queries, in_dim),
            device=self.device,
            dtype=torch.float64,
        )
        query_positions = query_cell_coords + torch.rand(
            num_queries, in_dim, device=self.device, dtype=torch.float64
        )
        grid_indices, cell_indices, offsets, masks = grid.query(query_positions)
        assert masks.all()
        assert offsets.dtype == torch.float64

        embeddings = (
            torch.empty_like(grid.embeddings, dtype=torch.float64)
            .uniform_(-1, 1)
            .requires_grad_(True)
        )
        offsets = offsets.detach().requires_grad_(True)
        z = torch.rand(
            num_queries, embedding_dim, device=self.device, dtype=torch.float64
        ).requires_grad_(True)

        luts = (
            grid.lut_grid_nb2grid_idx,
            grid.lut_cell_nb2cell_idx,
            grid.lut_cell_nb2grid_nb,
        )

        def query_fn(embeddings, offsets):
            return SparseDenseGridQuery.apply(
                embeddings,
                offsets,
                grid_indices,
                cell_indices,
                masks,
                *luts,
                grid.grid_dim,
                interpolation,
            )

        def query_backward_fn(z, embeddings, offsets):
            return SparseDenseGridQueryBackward.apply(
                z,
                embeddings,
                offsets,
                grid_indices,
                cell_indices,
                masks,
                *luts,
                grid.grid_dim,
                interpolation,
            )

        def query_backward_offsets_fn(z, embeddings, offsets):
            return query_backward_fn(z, embeddings, offsets)[1]

        def query_backward_embeddings_fn(z, embeddings, offsets):
            return query_backward_fn(z, embeddings, offsets)[0]

        tol = dict(eps=1e-6, atol=1e-5, rtol=1e-4)
        # First order
        assert torch.autograd.gradcheck(query_fn, (embeddings, offsets), **tol)
        # Second order through autograd (uses SparseDenseGridQueryBackward)
        assert torch.autograd.gradgradcheck(query_fn, (embeddings, offsets), **tol)

        # Both outputs of the backward function, w.r.t. every input
        assert torch.autograd.gradcheck(
            query_backward_fn, (z, embeddings, offsets), **tol
        )
        # Each output on its own: only one upstream gradient is given
        assert torch.autograd.gradcheck(
            query_backward_offsets_fn, (z, embeddings, offsets), **tol
        )
        assert torch.autograd.gradcheck(
            query_backward_embeddings_fn, (z, embeddings, offsets), **tol
        )

    def _double_precision_block(self):
        """The kernels used to read float32 offsets even for float64 embeddings."""
        grid = SparseDenseGrid(3, 8, 2, 2, device=self.device)
        r = torch.arange(0, 2, dtype=torch.int, device=self.device)
        coords = 2 * torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
        grid.spatial_init_(coords, dilation=0)
        grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)
        emb32 = torch.rand_like(grid.embeddings)

        x = torch.rand(100, 3, device=self.device) * 2 + 0.01
        out = {}
        for dtype in (torch.float32, torch.float64):
            gi, ci, offsets, masks = grid.query(x.to(dtype))
            out[dtype] = SparseDenseGridQuery.apply(
                emb32.to(dtype),
                offsets,
                gi,
                ci,
                masks,
                grid.lut_grid_nb2grid_idx,
                grid.lut_cell_nb2cell_idx,
                grid.lut_cell_nb2grid_nb,
                grid.grid_dim,
                "linear",
            )
            assert out[dtype].dtype == dtype
        assert torch.allclose(out[torch.float32].double(), out[torch.float64], atol=1e-5)

    def test_init(self):
        self._init_block(in_dim=3, embedding_dim=1, grid_dim=4)
        self._init_block(in_dim=3, embedding_dim=5, grid_dim=8)
        self._init_block(in_dim=3, embedding_dim=2, grid_dim=16)

    def test_linearize(self):
        self._linearize_block(in_dim=3, embedding_dim=1, grid_dim=3)
        self._linearize_block(in_dim=3, embedding_dim=1, grid_dim=4)
        self._linearize_block(in_dim=3, embedding_dim=1, grid_dim=8)
        self._linearize_block(in_dim=3, embedding_dim=1, grid_dim=16)

    def test_neighbor(self):
        self._neighbor_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._neighbor_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._neighbor_block(in_dim=3, embedding_dim=8, grid_dim=4)
        self._neighbor_block(in_dim=3, embedding_dim=16, grid_dim=8)

    def test_items(self):
        self._item_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._item_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._item_block(in_dim=3, embedding_dim=8, grid_dim=4)
        self._item_block(in_dim=3, embedding_dim=16, grid_dim=8)

    def test_query(self):
        self._query_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._query_block(in_dim=3, embedding_dim=1, grid_dim=8)
        self._query_block(in_dim=3, embedding_dim=5, grid_dim=8)
        self._query_block(in_dim=3, embedding_dim=16, grid_dim=8)

    def test_forward(self):
        self._forward_block(in_dim=3, embedding_dim=3, grid_dim=1)
        self._forward_block(in_dim=3, embedding_dim=3, grid_dim=4)
        self._forward_block(in_dim=3, embedding_dim=3, grid_dim=8)

    @pytest.mark.filterwarnings("ignore:Input #0 requires gradient")
    def test_backward(self):
        self._backward_block(in_dim=3, embedding_dim=2, grid_dim=1)
        self._backward_block(in_dim=3, embedding_dim=1, grid_dim=2)
        self._backward_block(in_dim=3, embedding_dim=4, grid_dim=4)
        self._backward_block(in_dim=3, embedding_dim=8, grid_dim=8)

    def test_backward_backward(self):
        for interpolation in ["linear", "smooth_step"]:
            self._backward_backward_block(3, 2, 2, interpolation)
            self._backward_backward_block(3, 1, 4, interpolation)
            self._backward_backward_block(3, 3, 1, interpolation)

    def test_double_precision(self):
        self._double_precision_block()

    def test_backward_backward_only_offsets(self):
        """Typical eikonal setup: loss on d f / d x only. grad_embeddings of the
        backward function is unused (None), the double backward must still
        reach the embeddings and z."""
        grid = SparseDenseGrid(3, 8, 2, 2, device=self.device)
        r = torch.arange(0, 2, dtype=torch.int, device=self.device)
        coords = 2 * torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
        grid.spatial_init_(coords, dilation=0)
        nn.init.uniform_(grid.embeddings, -1, 1)

        x = (torch.rand(64, 3, device=self.device) * 2).requires_grad_(True)
        y, masks = grid(x, interpolation="smooth_step")
        assert masks.all()
        (grad_x,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        loss = ((grad_x.norm(dim=-1) - 1) ** 2).mean()
        loss.backward()
        assert grid.embeddings.grad is not None
        assert torch.isfinite(grid.embeddings.grad).all()
        assert grid.embeddings.grad.abs().sum() > 0

    def test_empty_query(self):
        grid = SparseDenseGrid(3, 8, 2, 2, device=self.device)
        grid.spatial_init_(torch.zeros(1, 3, device=self.device), dilation=1)
        x = torch.empty(0, 3, device=self.device, requires_grad=True)
        with pytest.warns(UserWarning, match="empty keys"):
            y, masks = grid(x, interpolation="smooth_step")
        assert y.shape == (0, 2) and masks.shape == (0,)
        y.sum().backward()
