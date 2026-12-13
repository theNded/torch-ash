import warnings
from pathlib import Path
from typing import Union

import torch
import torch.nn.functional as F
from torch.utils.dlpack import from_dlpack, to_dlpack

from ash import HashSet, UnBoundedSparseDenseGrid, BoundedSparseDenseGrid, DotDict
import numpy as np
from tqdm import tqdm

import open3d as o3d
import open3d.core as o3c

# Runnable both as `python demo/rgbd_fusion.py` and `python -m demo.rgbd_fusion`
try:
    from .data_provider import ImageDataset
except ImportError:
    from data_provider import ImageDataset


def to_o3d(tensor):
    return o3c.Tensor.from_dlpack(to_dlpack(tensor))


def from_o3d(tensor):
    return from_dlpack(tensor.to_dlpack())


def to_o3d_im(tensor):
    return o3d.t.geometry.Image(to_o3d(tensor))


class TSDFFusion:
    """Use ASH's hashgrid to generate differentiable sparse-dense grid from RGB + scaled monocular depth prior"""

    device = torch.device("cuda:0")

    def __init__(
        self,
        grid: Union[UnBoundedSparseDenseGrid, BoundedSparseDenseGrid],
        dilation: int,
    ):
        self.grid = grid
        self.voxel_size = self.grid.cell_size

        self.dilation = dilation
        self.trunc = self.dilation * self.voxel_size * self.grid.grid_dim

    @torch.no_grad()
    def fuse_dataset(self, dataset):
        pbar = tqdm(range(dataset.num_images))
        for i in pbar:
            pbar.set_description(f"Fuse frame {i}")
            datum = DotDict(dataset.get_image(i))
            # one scalar scale per image (an (1,) array when the dataset generates rays)
            datum.depth_scale = float(np.asarray(datum.depth_scale).reshape(-1)[0])
            for k, v in datum.items():
                if isinstance(v, np.ndarray):
                    datum[k] = torch.from_numpy(v.astype(np.float32)).to(self.device)
            self.fuse_frame(datum)

    @torch.no_grad()
    def unproject_depth_to_points(self, depth, intrinsic, extrinsic, depth_max):
        """Exact pure-PyTorch unprojection, no Open3D (CUDA) dependency.
        Args:
            depth: (H, W) depth in the (already scaled) metric units of the grid.
            intrinsic: (3, 3), extrinsic: (4, 4) world-to-camera.
            depth_max: depths >= depth_max (and <= 0) are discarded.
        Returns:
            (N, 3) points in the world coordinate system, or None if empty.
        """
        depth = depth.to(self.device, torch.float32)
        h, w = depth.shape
        intrinsic = intrinsic.to(self.device, torch.float32)
        pose = torch.linalg.inv(extrinsic.to(self.device, torch.float32))

        v, u = torch.meshgrid(
            torch.arange(h, device=self.device, dtype=torch.float32),
            torch.arange(w, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        valid = (depth > 0) & (depth < depth_max)
        z = depth[valid]
        if len(z) == 0:
            warnings.warn("No points after unprojection")
            return None

        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]
        x = (u[valid] - cx) * z / fx
        y = (v[valid] - cy) * z / fy
        points_cam = torch.stack((x, y, z), dim=-1)

        return points_cam @ pose[:3, :3].t() + pose[:3, 3]

    @torch.no_grad()
    def project_points_to_rgbd(
        self, points, intrinsic, extrinsic, color, depth, depth_max
    ):
        h, w, _ = color.shape
        xyz = points @ extrinsic[:3, :3].t() + extrinsic[:3, 3:].t()
        uvd = xyz @ intrinsic.t()

        # In bound validity
        d = uvd[:, 2]
        u = (uvd[:, 0] / uvd[:, 2]).round().long()
        v = (uvd[:, 1] / uvd[:, 2]).round().long()

        mask_projection = (d > 0) * (u >= 0) * (v >= 0) * (u < w) * (v < h)

        u_valid = u[mask_projection]
        v_valid = v[mask_projection]

        depth_readings = torch.zeros_like(d)
        depth_readings[mask_projection] = depth[v_valid, u_valid]

        color_readings = torch.zeros((len(d), 3), device=self.device)
        color_readings[mask_projection] = color[v_valid, u_valid, :]

        sdf = depth_readings - d
        rgb = color_readings

        mask_depth = (
            (depth_readings > 0) * (depth_readings < depth_max) * (sdf >= -self.trunc)
        )
        sdf = sdf.clamp(max=self.trunc)

        weight = (mask_depth * mask_projection).float()

        return sdf, rgb, weight

    @torch.no_grad()
    def prune_by_weight_(self, grid_mean_weight_thr=1):
        grid_coords, cell_coords, grid_indices, cell_indices = self.grid.items()

        batch_size = min(1000, len(grid_coords))

        for i in range(0, len(grid_coords), batch_size):
            grid_coords_batch = grid_coords[i : i + batch_size]
            grid_indices_batch = grid_indices[i : i + batch_size]

            weight = self.grid.embeddings[grid_indices_batch, cell_indices, 4]
            mask = weight.mean(dim=1) < grid_mean_weight_thr

            if mask.sum() > 0:
                self.grid.engine.erase(grid_coords_batch[mask].squeeze(1))
                self.grid.embeddings[grid_indices_batch[mask]] = 0
        self._refresh_grid_()

    def _refresh_grid_(self):
        """Rebuild everything derived from the set of active grids after erasing."""
        self.grid._invalidate_cache_()
        if self.grid.engine.size() > 0:
            if isinstance(self.grid, UnBoundedSparseDenseGrid):
                self.grid.get_bbox(force_recompute=True)
            self.grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)

    def color_fn(self, x):
        with torch.no_grad():
            embeddings, _ = self.grid(x, interpolation="linear")
        return embeddings[..., 1:4].contiguous()

    def grad_fn(self, x):
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            embeddings, _ = self.grid(x, interpolation="linear")
            grad_x = torch.autograd.grad(
                outputs=embeddings[..., 0],
                inputs=x,
                grad_outputs=torch.ones_like(embeddings[..., 0], requires_grad=False),
            )[0]
        return grad_x.detach()

    def normal_fn(self, x):
        return F.normalize(self.grad_fn(x), dim=-1).contiguous()

    def marching_cubes(self, with_attributes=True):
        """Extract the (colored) mesh. Returns a legacy Open3D mesh or None."""
        sdf = self.grid.embeddings[..., 0].detach().contiguous()
        weight = self.grid.embeddings[..., 4].detach().contiguous()
        mesh = self.grid.marching_cubes(
            sdf,
            weight,
            vertices_only=False,
            color_fn=self.color_fn if with_attributes else None,
            normal_fn=self.normal_fn if with_attributes else None,
            iso_value=0.0,
            weight_thr=1,
        )
        return None if mesh is None else mesh.to_legacy()

    def _make_dummy_grid(self):
        """An empty single-channel grid of the same type and layout as self.grid."""
        # Extra capacity: the dilated mesh vertices may touch grids that were not
        # allocated in the fused grid.
        num_embeddings = 2 * self.grid.num_embeddings
        if isinstance(self.grid, BoundedSparseDenseGrid):
            return BoundedSparseDenseGrid(
                in_dim=3,
                num_embeddings=num_embeddings,
                embedding_dim=1,  # dummy
                grid_dim=self.grid.grid_dim,
                sparse_grid_dim=self.grid.sparse_grid_dim,
                bbox_min=self.grid.bbox_min.clone(),
                bbox_max=self.grid.bbox_max.clone(),
                device=self.grid.device,
            )
        return UnBoundedSparseDenseGrid(
            in_dim=3,
            num_embeddings=num_embeddings,
            embedding_dim=1,  # dummy
            grid_dim=self.grid.grid_dim,
            cell_size=self.grid.cell_size,
            device=self.grid.device,
        )

    @torch.no_grad()
    def prune_by_mesh_connected_components_(self, ratio_to_largest_component=0.5):
        torch.cuda.empty_cache()

        mesh = self.marching_cubes(with_attributes=False)
        if mesh is None or len(mesh.triangles) == 0:
            warnings.warn("No surface extracted, skip pruning by mesh components")
            return

        # Remove small connected components in mesh
        (
            triangle_clusters,
            cluster_n_triangles,
            cluster_area,
        ) = mesh.cluster_connected_triangles()

        triangle_clusters = np.array(triangle_clusters)
        cluster_n_triangles = np.array(cluster_n_triangles)
        largest_cluster_n_triangles = cluster_n_triangles.max()

        keep_cluster = cluster_n_triangles > (
            ratio_to_largest_component * largest_cluster_n_triangles
        )
        keep_cluster[cluster_n_triangles.argmax()] = True
        triangles_to_remove = ~keep_cluster[triangle_clusters]
        mesh.remove_triangles_by_mask(triangles_to_remove)
        mesh.remove_unreferenced_vertices()

        # Only keep sparse grids around surfaces
        xyz = torch.from_numpy(np.asarray(mesh.vertices).astype(np.float32)).to(
            self.device
        )

        dummy_grid = self._make_dummy_grid()
        # Use a small dilation around
        dummy_grid.spatial_init_(xyz, dilation=1, bidirectional=True)

        # Find the portion that need to be removed
        grid_coords_unpruned, _, _, _ = self.grid.items()
        grid_coords_kept, _, _, _ = dummy_grid.items()
        grid_coords_unpruned = grid_coords_unpruned.view(-1, 3)
        grid_coords_kept = grid_coords_kept.view(-1, 3)

        hashset = HashSet(
            key_dim=3,
            capacity=max(int(len(grid_coords_kept) * 1.2), 1),
            device=self.device,
        )
        hashset.insert(grid_coords_kept)
        masks = hashset.find(grid_coords_unpruned)
        grid_coords_to_prune = grid_coords_unpruned[~masks]

        if len(grid_coords_to_prune) > 0:
            # Do not leave stale embeddings in slots that may be reused
            grid_indices_to_prune, found = self.grid.engine.find(grid_coords_to_prune)
            self.grid.embeddings[grid_indices_to_prune[found].view(-1)] = 0
            self.grid.engine.erase(grid_coords_to_prune)
        self._refresh_grid_()
        print("after pruning:", self.grid.engine.size())

    @torch.no_grad()
    def fuse_frame(self, datum):
        torch.cuda.empty_cache()
        # Raw depth readings -> metric (or normalized) depth, applied exactly once
        datum.depth = datum.depth * datum.depth_scale

        points = self.unproject_depth_to_points(
            datum.depth, datum.intrinsic, datum.extrinsic, datum.depth_max
        )
        if points is None:
            return

        # Insertion
        (
            grid_coords,
            cell_coords,
            grid_indices,
            cell_indices,
        ) = self.grid.spatial_init_(points, dilation=self.dilation, bidirectional=True)
        if len(grid_indices) == 0:
            return

        cell_positions = self.grid.cell_to_world(grid_coords, cell_coords)

        # Observation
        sdf, rgb, w = self.project_points_to_rgbd(
            cell_positions,
            datum.intrinsic,
            datum.extrinsic,
            datum.rgb,
            datum.depth,
            datum.depth_max,
        )

        # Fusion
        embedding = self.grid.embeddings[grid_indices, cell_indices]

        w_sum = embedding[..., 4:5]
        sdf_mean = embedding[..., 0:1]
        rgb_mean = embedding[..., 1:4]

        w = w.view(w_sum.shape)
        sdf = sdf.view(sdf_mean.shape)
        rgb = rgb.view(rgb_mean.shape)

        w_updated = w_sum + w
        sdf_updated = (sdf_mean * w_sum + sdf * w) / (w_updated + 1e-6)
        rgb_updated = (rgb_mean * w_sum + rgb * w) / (w_updated + 1e-6)

        embedding[..., 4:5] = w_updated
        embedding[..., 0:1] = sdf_updated
        embedding[..., 1:4] = rgb_updated
        self.grid.embeddings[grid_indices, cell_indices] = embedding


def main():
    import argparse

    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--num_grids", type=int, default=80000,
                        help="capacity of sparse grids")
    parser.add_argument("--voxel_size", type=float, default=-1)
    parser.add_argument("--resolution", type=int, default=256,
                        help="effective resolution of the bounded grid (voxel_size <= 0)")

    parser.add_argument("--depth_type", type=str, default="sensor", choices=["sensor", "learned"])
    parser.add_argument("--depth_max", type=float, default=5.0, help="max depth value to truncate in meters")
    parser.add_argument("--output_dir", type=str, default="outputs/fusion",
                        help="where mesh_raw.ply, mesh_filtered.ply and grid.pt are written")
    parser.add_argument("--vis", action="store_true", default=False,
                        help="open the interactive Open3D viewer (needs a display)")
    args = parser.parse_args()
    # fmt: on

    device = torch.device("cuda:0")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.voxel_size > 0:
        print(
            f"Using metric voxel size {args.voxel_size}m with UnboundedSparseDenseGrid."
        )
        normalize_scene = False
        grid = UnBoundedSparseDenseGrid(
            in_dim=3,
            num_embeddings=args.num_grids,
            embedding_dim=5,  # 5 dims corresponds to SDF(1) + RGB(3) + weight(1)
            grid_dim=8,
            cell_size=args.voxel_size,
            device=device,
        )

    else:
        grid_dim = 8
        sparse_grid_dim = max(1, args.resolution // grid_dim)
        print(
            f"Using resolution {sparse_grid_dim * grid_dim} "
            f"({sparse_grid_dim}^3 sparse grids of {grid_dim}^3 cells) "
            "with BoundedSparseDenseGrid."
        )
        normalize_scene = True
        grid = BoundedSparseDenseGrid(
            in_dim=3,
            num_embeddings=args.num_grids,
            embedding_dim=5,
            grid_dim=grid_dim,
            sparse_grid_dim=sparse_grid_dim,
            bbox_min=-1 * torch.ones(3, device=device),
            bbox_max=torch.ones(3, device=device),
            device=device,
        )

    # Load data
    dataset = ImageDataset(
        args.path,
        depth_type=args.depth_type,
        depth_max=args.depth_max,
        normalize_scene=normalize_scene,
        generate_rays=False,
    )

    dilation = 1 if args.depth_type == "sensor" else 2
    fuser = TSDFFusion(grid, dilation)
    fuser.fuse_dataset(dataset)
    print(f"hash map size after fusion: {fuser.grid.engine.size()}")

    mesh = fuser.marching_cubes()
    if mesh is None:
        raise RuntimeError("No surface extracted from the fused grid.")
    o3d.io.write_triangle_mesh(str(output_dir / "mesh_raw.ply"), mesh)

    fuser.prune_by_mesh_connected_components_(ratio_to_largest_component=0.5)

    # 7x7x7 gaussian filter
    fuser.grid.gaussian_filter_(size=7, sigma=0.1)

    mesh_filtered = fuser.marching_cubes()
    if mesh_filtered is None:
        raise RuntimeError("No surface extracted after pruning and filtering.")
    o3d.io.write_triangle_mesh(str(output_dir / "mesh_filtered.ply"), mesh_filtered)
    torch.save(fuser.grid.state_dict(), output_dir / "grid.pt")
    print(f"Saved mesh_raw.ply, mesh_filtered.ply and grid.pt to {output_dir}")

    if args.vis:
        bbox_min, bbox_max = fuser.grid.get_bbox()
        bbox_lineset = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
            o3d.geometry.AxisAlignedBoundingBox(
                min_bound=bbox_min.cpu().numpy(), max_bound=bbox_max.cpu().numpy()
            )
        )
        o3d.visualization.draw([mesh, mesh_filtered, bbox_lineset])


if __name__ == "__main__":
    main()
