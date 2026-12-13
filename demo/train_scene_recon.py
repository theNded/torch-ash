import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")  # headless: must precede the pyplot import
import matplotlib.pyplot as plt  # noqa: E402

import open3d as o3d
from torch.utils.tensorboard import SummaryWriter

from ash import UnBoundedSparseDenseGrid

# Runnable both as `python demo/train_scene_recon.py` and `python -m demo.train_scene_recon`
try:
    from .data_provider import ImageDataset, Dataloader
    from .rgbd_fusion import TSDFFusion
    from .depth_loss import ScaleAndShiftInvariantLoss
    from .volume_rendering import accumulate_along_rays, render_weight_from_density
except ImportError:
    from data_provider import ImageDataset, Dataloader
    from rgbd_fusion import TSDFFusion
    from depth_loss import ScaleAndShiftInvariantLoss
    from volume_rendering import accumulate_along_rays, render_weight_from_density


class SDFToDensity(nn.Module):
    def __init__(self, min_beta=0.01, init_beta=1):
        super(SDFToDensity, self).__init__()
        self.min_beta = min_beta
        self.beta = nn.Parameter(torch.Tensor([init_beta]))

    def forward(self, sdf):
        beta = self.min_beta + torch.abs(self.beta)

        alpha = 1 / beta
        # https://github.com/lioryariv/volsdf/blob/main/code/model/density.py
        return alpha * (0.5 + 0.5 * sdf.sign() * torch.expm1(-sdf.abs() / beta))


class PlainVoxels(nn.Module):
    def __init__(self, voxel_size, device, num_grids=80000):
        super().__init__()
        print(f"voxel_size={voxel_size}, num_grids={num_grids}")
        self.grid = UnBoundedSparseDenseGrid(
            in_dim=3,
            num_embeddings=num_grids,
            embedding_dim=5,
            grid_dim=8,
            cell_size=voxel_size,
            device=device,
        )

        self.sdf_to_sigma = SDFToDensity(
            min_beta=voxel_size, init_beta=voxel_size * 2
        ).to(device)

    def param_groups(self):
        """Optimizer parameter groups (nn.Module.parameters() stays the standard one)."""
        return [
            {"params": self.grid.parameters()},
            {"params": self.sdf_to_sigma.parameters(), "lr": 1e-4},
        ]

    def fuse_dataset(self, dataset, dilation):
        fuser = TSDFFusion(self.grid, dilation=dilation)
        fuser.fuse_dataset(dataset)
        fuser.prune_by_mesh_connected_components_(ratio_to_largest_component=0.5)

        print(f"hash map size after pruning: {self.grid.engine.size()}")

    def forward(
        self, rays_o, rays_d, rays_d_norm, near, far, perturb: bool = False
    ):
        """Volume-render packed samples along rays.
        Args:
            perturb: stratified jitter, i.e. evaluate each sample at a uniformly random
                position inside its interval [t_near, t_far] instead of the midpoint.
        """
        (rays_near, rays_far) = self.grid.ray_find_near_far(
            rays_o=rays_o,
            rays_d=rays_d,
            t_min=near,
            t_max=far,
            t_step=0.01,  # no use
        )

        (ray_indices, t_nears, t_fars, prefix_sum_ray_samples,) = self.grid.ray_sample(
            rays_o=rays_o,
            rays_d=rays_d,
            rays_near=rays_near,
            rays_far=rays_far,
            max_samples_per_ray=64,
        )
        n_rays = len(rays_o)
        rays_near = rays_near.view(-1, 1) / rays_d_norm
        rays_far = rays_far.view(-1, 1) / rays_d_norm

        if len(ray_indices) == 0:  # no ray hits any occupied space
            zeros = lambda c: rays_o.new_zeros((n_rays, c))  # noqa: E731
            return {
                "rgb": zeros(3),
                "depth": zeros(1),
                "normal": zeros(3),
                "weights": zeros(1),
                "sdf_grads": rays_o.new_zeros((0, 3)),
                "masks": rays_o.new_zeros((0, 1), dtype=torch.bool),
                "near": rays_near,
                "far": rays_far,
            }

        t_nears = t_nears.view(-1, 1)
        t_fars = t_fars.view(-1, 1)
        if perturb:
            u = torch.rand_like(t_nears)
            t_mid = t_nears + u * (t_fars - t_nears)
        else:
            t_mid = 0.5 * (t_nears + t_fars)
        x = rays_o[ray_indices] + t_mid * rays_d[ray_indices]

        x.requires_grad_(True)
        embeddings, masks = self.grid(x, interpolation="linear")

        # Used for filtering out empty voxels
        masks = masks.view(-1, 1)
        sdfs = embeddings[..., 0:1].contiguous().view(-1, 1)
        rgbs = embeddings[..., 1:4].contiguous().view(-1, 3)
        sdf_grads = torch.autograd.grad(
            outputs=sdfs,
            inputs=x,
            grad_outputs=torch.ones_like(sdfs, requires_grad=False),
            create_graph=self.training,  # second order only needed for training losses
        )[0]

        normals = F.normalize(sdf_grads, dim=-1)
        sigmas = self.sdf_to_sigma(sdfs) * masks.float()

        weights = render_weight_from_density(
            t_starts=t_nears,
            t_ends=t_fars,
            sigmas=sigmas,
            ray_indices=ray_indices,
            n_rays=n_rays,
            prefix_sum_ray_samples=prefix_sum_ray_samples,
        )

        # TODO: could use concatenated rendering in one pass and dispatch
        rendered_rgb = accumulate_along_rays(weights, ray_indices, rgbs, n_rays)
        rendered_depth = accumulate_along_rays(weights, ray_indices, t_mid, n_rays)
        rendered_depth = rendered_depth / rays_d_norm
        rendered_normals = accumulate_along_rays(weights, ray_indices, normals, n_rays)
        accumulated_weights = accumulate_along_rays(weights, ray_indices, None, n_rays)

        return {
            "rgb": rendered_rgb,
            "depth": rendered_depth,
            "normal": rendered_normals,
            "weights": accumulated_weights,
            "sdf_grads": sdf_grads,
            "masks": masks,
            "near": rays_near,
            "far": rays_far,
        }

    def marching_cubes(self):
        sdf = self.grid.embeddings[..., 0].detach().contiguous()
        weight = self.grid.embeddings[..., 4].detach().contiguous()
        mesh = self.grid.marching_cubes(
            sdf,
            weight,
            vertices_only=False,
            color_fn=self.color_fn,
            normal_fn=self.normal_fn,
            iso_value=0.0,
            weight_thr=1,
        )
        return mesh

    def occupancy_lineset(self, color=[0, 0, 1], scale=1.0):
        xyz000, _, _, _ = self.grid.items()
        xyz000 = xyz000.view(-1, 3)

        block_len = self.grid.cell_size * self.grid.grid_dim

        xyz000 = xyz000.cpu().numpy() * block_len
        xyz001 = xyz000 + np.array([[block_len * scale, 0, 0]])
        xyz010 = xyz000 + np.array([[0, block_len * scale, 0]])
        xyz100 = xyz000 + np.array([[0, 0, block_len * scale]])
        xyz = np.concatenate((xyz000, xyz001, xyz010, xyz100), axis=0).astype(
            np.float32
        )

        lineset = o3d.t.geometry.LineSet()
        lineset.point["positions"] = o3d.core.Tensor(xyz)

        n = len(xyz000)
        lineset000 = np.arange(0, n)
        lineset001 = np.arange(n, 2 * n)
        lineset010 = np.arange(2 * n, 3 * n)
        lineset100 = np.arange(3 * n, 4 * n)

        indices001 = np.stack((lineset000, lineset001), axis=1)
        indices010 = np.stack((lineset000, lineset010), axis=1)
        indices100 = np.stack((lineset000, lineset100), axis=1)
        indices = np.concatenate((indices001, indices010, indices100), axis=0)

        lineset.line["indices"] = o3d.core.Tensor(indices.astype(np.int32))
        colors = np.tile(color, (3 * n, 1))
        lineset.line["colors"] = o3d.core.Tensor(colors.astype(np.float32))
        return lineset

    @torch.no_grad()
    def color_fn(self, x):
        embeddings, masks = self.grid(x, interpolation="linear")
        return embeddings[..., 1:4].contiguous()

    @torch.no_grad()
    def weight_fn(self, x):
        embeddings, masks = self.grid(x, interpolation="linear")
        return embeddings[..., 4:5].contiguous()

    def grad_fn(self, x, create_graph=True):
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            embeddings, masks = self.grid(x, interpolation="linear")

            grad_x = torch.autograd.grad(
                outputs=embeddings[..., 0],
                inputs=x,
                grad_outputs=torch.ones_like(embeddings[..., 0], requires_grad=False),
                create_graph=create_graph,
            )[0]
        return grad_x * masks.float().view(-1, 1)

    def normal_fn(self, x):
        return F.normalize(self.grad_fn(x, create_graph=False), dim=-1).contiguous()


def depth_loss_masked(depth_loss_fn, depth_pred, depth_gt):
    """Scale-and-shift invariant depth loss on the valid (depth_gt > 0) pixels.
    Batches of a multiple of 1024 rays are grouped into 32x32 'images',
    anything else is treated as a single 1 x N image (the loss then reduces to
    the data term, as the gradient term needs a 2D neighborhood)."""
    n = depth_gt.numel()
    shape = (-1, 32, 32) if n % 1024 == 0 else (1, 1, n)
    mask = (depth_gt > 0).reshape(shape)
    return depth_loss_fn(depth_pred.reshape(shape), depth_gt.reshape(shape), mask)


@torch.no_grad()
def eval_image(model, dataset, dataloader, view_idx, eval_batch_size, near, far):
    """Render a full training view in chunks of eval_batch_size rays."""
    pixel_count = dataset.H * dataset.W
    start = view_idx * pixel_count
    keys = ["rgb", "weights", "depth", "normal", "near", "far"]
    chunks = {k: [] for k in keys}
    gt_normals = []
    model.eval()
    for s in range(start, start + pixel_count, eval_batch_size):
        indices = np.arange(s, min(s + eval_batch_size, start + pixel_count))
        datum = dataloader[indices]
        with torch.enable_grad():  # normals come from autograd of the SDF
            result = model(
                datum["rays_o"], datum["rays_d"], datum["rays_d_norm"], near=near, far=far
            )
        for k in keys:
            chunks[k].append(result[k].detach().cpu().numpy())
        if datum["normal"] is not None:  # world-space, like the rendered normals
            gt_normals.append(datum["normal"].cpu().numpy())
    model.train()
    out = {
        k: np.concatenate(v, axis=0).reshape(dataset.H, dataset.W, -1)
        for k, v in chunks.items()
    }
    if gt_normals:
        out["gt_normal"] = np.concatenate(gt_normals, axis=0).reshape(
            dataset.H, dataset.W, -1
        )
    return out


def psnr(pred, gt, mask=None):
    """PSNR of images in [0, 1], optionally on the pixels where mask is True."""
    if mask is not None:
        if not mask.any():
            return float("nan")
        pred, gt = pred[mask], gt[mask]
    mse = float(np.mean((pred - gt) ** 2))
    return float(-10.0 * np.log10(max(mse, 1e-10)))


if __name__ == "__main__":
    import argparse

    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--voxel_size", type=float, default=0.015)
    parser.add_argument("--num_grids", type=int, default=80000, help="capacity of sparse grids")
    parser.add_argument("--depth_type", type=str, default="sensor", choices=["sensor", "learned"])
    parser.add_argument("--depth_max", type=float, default=5.0, help="max depth value to truncate in meters")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--train_batch_size", type=int, default=65536)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--eval_every", type=int, default=500, help="steps between mesh extraction and eval renders")
    parser.add_argument("--eval_view", type=int, default=0, help="the view rendered at every eval step, so eval images show progression")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="meshes, eval images, grid.pt and tensorboard logs (default logs/<timestamp>)")
    args = parser.parse_args()
    # fmt: on

    output_dir = Path(
        args.output_dir or "logs/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(output_dir))
    device = torch.device("cuda:0")
    near, far = 0.3, 5.0

    # Load data
    dataset = ImageDataset(
        args.path,
        depth_type=args.depth_type,
        depth_max=args.depth_max,
        normalize_scene=False,
        generate_rays=True,
    )
    has_normals = dataset.normal_ims is not None
    if not has_normals:
        print("No normal supervision found (omni_normal/), skip the normal losses.")

    model = PlainVoxels(
        voxel_size=args.voxel_size, device=device, num_grids=args.num_grids
    )
    dilation = 2
    model.fuse_dataset(dataset, dilation)
    model.grid.gaussian_filter_(7, 1)

    train_batch_size = args.train_batch_size
    eval_batch_size = args.eval_batch_size

    eval_dataloader = Dataloader(
        dataset, batch_size=eval_batch_size, shuffle=False, device=device
    )
    train_dataloader = Dataloader(
        dataset, batch_size=train_batch_size, shuffle=True, device=device
    )

    optim = torch.optim.RMSprop(model.param_groups(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, 0.9)

    # Training
    depth_loss_fn = ScaleAndShiftInvariantLoss()
    pbar = tqdm(range(args.steps + 1))
    assert (
        0 <= args.eval_view < dataset.num_images
    ), f"--eval_view {args.eval_view} out of range [0, {dataset.num_images})"
    view_idx = args.eval_view

    # Save the (Gaussian-filtered) initial surface before any optimization
    mesh_init = model.marching_cubes()
    if mesh_init is not None:
        o3d.io.write_triangle_mesh(
            str(output_dir / "mesh_init.ply"), mesh_init.to_legacy()
        )

    for step in pbar:
        optim.zero_grad()
        datum = next(iter(train_dataloader))
        rays_o = datum["rays_o"]
        rays_d = datum["rays_d"]
        ray_norms = datum["rays_d_norm"]
        result = model(rays_o, rays_d, ray_norms, near=near, far=far, perturb=True)

        rgb_gt = datum["rgb"]
        normal_gt = datum["normal"]
        # raw depth readings -> scene units (depth_scale: pixel value * scale = depth)
        depth_gt = datum["depth"] * datum["depth_scale"]

        rgb_loss = F.mse_loss(result["rgb"], rgb_gt)

        losses = {"rgb": rgb_loss}
        loss = rgb_loss
        if normal_gt is not None:
            normal_loss_l1 = F.l1_loss(result["normal"], normal_gt)
            normal_loss_cos = (1 - (result["normal"] * normal_gt).sum(dim=-1)).mean()
            losses["normal_l1"] = normal_loss_l1
            losses["normal_cos"] = normal_loss_cos
            loss = loss + 0.05 * normal_loss_l1 + 0.05 * normal_loss_cos

        depth_loss = depth_loss_masked(depth_loss_fn, result["depth"], depth_gt)
        losses["depth"] = depth_loss
        loss = loss + 0.1 * depth_loss

        # Only valid samples: invalid ones (outside the interpolable region) have
        # zero gradients and would distort the loss.
        valid = result["masks"].squeeze(-1)
        if valid.any():
            eikonal_loss_ray = (
                (torch.norm(result["sdf_grads"][valid], dim=-1) - 1).abs().mean()
            )
        else:
            eikonal_loss_ray = result["sdf_grads"].sum() * 0.0

        uniform_samples = model.grid.uniform_sample(train_batch_size)
        uniform_sdf_grads = model.grad_fn(uniform_samples)
        eikonal_loss_uniform = (torch.norm(uniform_sdf_grads, dim=-1) - 1).abs().mean()
        losses["eikonal_ray"] = eikonal_loss_ray
        losses["eikonal_uniform"] = eikonal_loss_uniform
        loss = loss + 0.1 * eikonal_loss_ray + 0.1 * eikonal_loss_uniform

        loss.backward()
        pbar.set_description(
            f"loss: {loss.item():.4f}, "
            + ", ".join(f"{k}: {v.item():.4f}" for k, v in losses.items())
        )
        optim.step()
        writer.add_scalar("loss/total", loss.item(), step)
        for k, v in losses.items():
            writer.add_scalar(f"loss/{k}", v.item(), step)

        if step > 0 and step % 500 == 0:
            scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            mesh = model.marching_cubes()
            if mesh is not None:
                o3d.io.write_triangle_mesh(
                    str(output_dir / f"mesh_{step}.ply"), mesh.to_legacy()
                )

            im = eval_image(
                model, dataset, eval_dataloader, view_idx, eval_batch_size, near, far
            )
            # eval used autograd for normals: do not leak anything into training
            optim.zero_grad(set_to_none=True)

            im_rgbs = np.clip(im["rgb"], 0, 1)
            gt_rgb = np.clip(dataset.rgb_ims[view_idx], 0, 1)
            eval_psnr = psnr(im_rgbs, gt_rgb)
            valid_psnr = psnr(im_rgbs, gt_rgb, im["weights"][..., 0] > 0.5)
            print(
                f"[eval step {step}] view {view_idx}: "
                f"PSNR {eval_psnr:.2f} dB (full), {valid_psnr:.2f} dB (weights > 0.5)"
            )
            writer.add_scalar("eval/psnr", eval_psnr, step)
            writer.add_scalar("eval/psnr_valid", valid_psnr, step)
            im_normals = np.clip((im["normal"] + 1.0) * 0.5, 0, 1)

            fig, axes = plt.subplots(2, 4, figsize=(16, 6))
            axes[0, 0].imshow(im_rgbs)
            axes[0, 0].set_title(f"rgb (PSNR {eval_psnr:.2f})")
            axes[0, 1].imshow(gt_rgb)
            axes[0, 1].set_title("gt rgb")
            axes[0, 2].imshow(im["weights"][..., 0])
            axes[0, 2].set_title("weights")
            axes[0, 3].imshow(im["near"][..., 0])
            axes[0, 3].set_title("near")
            axes[1, 0].imshow(im["depth"][..., 0])
            axes[1, 0].set_title("depth")
            axes[1, 1].imshow(im_normals)
            axes[1, 1].set_title("normal (world)")
            if has_normals:
                axes[1, 2].imshow(np.clip((im["gt_normal"] + 1.0) * 0.5, 0, 1))
                axes[1, 2].set_title("gt normal (world)")
            else:
                axes[1, 2].imshow(dataset.depth_ims[view_idx])
                axes[1, 2].set_title("gt depth")
            axes[1, 3].imshow(im["far"][..., 0])
            axes[1, 3].set_title("far")
            for a in axes.flat:
                a.set_axis_off()
            fig.tight_layout()
            fig.savefig(output_dir / f"eval_{step:04d}.png", dpi=100)
            writer.add_figure("eval", fig, step)
            plt.close(fig)

    torch.save(model.grid.state_dict(), output_dir / "grid.pt")
    torch.save(model.sdf_to_sigma.state_dict(), output_dir / "sdf_to_sigma.pt")
    writer.close()
    print(f"Results written to {output_dir}")
