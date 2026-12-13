"""Headless mesh preview renderer.

Renders shaded, vertex-colored multi-view PNG previews of one or more triangle
meshes (.ply, anything Open3D reads), either from an orbit around each mesh or
from the cameras of a dataset (``poses.txt`` + ``intrinsic.txt``).

Two interchangeable backends, no display needed:

- ``open3d``: Open3D's ``OffscreenRenderer`` (Filament). Works headless on
  machines with a working Vulkan/EGL/OSMesa driver.
- ``torch``: a self-contained, exact z-buffered triangle rasterizer written in
  PyTorch (GPU if available, else CPU) with Phong shading and supersampling
  anti-aliasing. 100k-500k triangles take about a second per view on a GPU.

``--backend torch`` is the default: on headless Vulkan nodes Open3D's offscreen
renderer was seen to render several views solid black (single-sided culling /
Filament headless quirk), while the torch rasterizer is reliable. ``--backend auto``
probes Open3D in a subprocess (a broken GL stack can abort the process) and falls
back to the torch rasterizer.

Examples:
    python demo/render_mesh.py outputs/fusion/mesh_filtered.ply
    python demo/render_mesh.py a.ply b.ply --num_views 12 --width 1024 --height 768
    python demo/render_mesh.py mesh.ply --dataset /path/to/samples --num_views 6 \\
        --normalize_scene --with_gt
"""

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

BACKGROUND = (0.96, 0.96, 0.95)
NEAR = 1e-3


###
# Cameras
###
def look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV-convention (x right, y down, z forward) world-to-camera matrix."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:  # looking along up: pick any perpendicular
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack((x, y, z), axis=0)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return w2c


def intrinsic_from_fov(fov_deg: float, width: int, height: int) -> np.ndarray:
    f = 0.5 * height / math.tan(math.radians(fov_deg) / 2)
    return np.array(
        [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]]
    )


UP_AXES = {
    "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1],
    "-x": [-1, 0, 0], "-y": [0, -1, 0], "-z": [0, 0, -1],
}  # fmt: skip


def orbit_cameras(
    vertices: np.ndarray,
    num_views: int,
    width: int,
    height: int,
    fov: float,
    elevation: float,
    up: str,
    azimuth_offset: float = 30.0,
):
    """Cameras on a circle around the mesh, all looking at its bounding box center."""
    bmin, bmax = vertices.min(0), vertices.max(0)
    center = (bmin + bmax) / 2
    radius = 0.5 * np.linalg.norm(bmax - bmin)
    # distance such that the bounding sphere fits the (narrower) field of view
    fov_min = fov if width >= height else 2 * math.degrees(
        math.atan(math.tan(math.radians(fov) / 2) * width / height)
    )
    dist = 0.8 * radius / math.sin(math.radians(fov_min) / 2)

    up_vec = np.array(UP_AXES[up], dtype=np.float64)
    # Orthonormal basis (a, b) of the plane orthogonal to up
    a = np.cross(up_vec, [0.123, 0.456, 0.789])
    a /= np.linalg.norm(a)
    if up in ("z", "-z"):
        a = np.array([1.0, 0.0, 0.0])
    b = np.cross(up_vec, a)

    K = intrinsic_from_fov(fov, width, height)
    cams = []
    el = math.radians(elevation)
    for i in range(num_views):
        az = math.radians(azimuth_offset) + 2 * math.pi * i / num_views
        direction = math.cos(el) * (math.cos(az) * a + math.sin(az) * b) + math.sin(el) * up_vec
        eye = center + dist * direction
        cams.append((K, look_at_w2c(eye, center, up_vec), f"orbit{i:02d}"))
    return cams


def dataset_cameras(
    dataset: Path,
    num_views: int,
    width: Optional[int],
    height: Optional[int],
    normalize_scene: bool,
):
    """Cameras (and ground-truth image paths) from poses.txt + intrinsic.txt.

    Poses are camera-to-world, exactly as `demo/data_provider.py` reads them.
    `normalize_scene` applies the same centering and scaling as
    `ImageDataset(normalize_scene=True)` (needed for meshes of bounded fusion).
    """
    poses = np.loadtxt(dataset / "poses.txt").reshape(-1, 4, 4)
    K = np.loadtxt(dataset / "intrinsic.txt").reshape(3, 3)

    gt_files: List[Path] = []
    for folder in ("image", "color"):
        for ext in ("jpg", "png"):
            gt_files = sorted((dataset / folder).glob(f"*.{ext}"))
            if gt_files:
                break
        if gt_files:
            break

    # Native image size defines the intrinsic's resolution
    if gt_files:
        native_h, native_w = cv2.imread(str(gt_files[0])).shape[:2]
    else:
        native_w, native_h = int(round(K[0, 2] * 2 + 1)), int(round(K[1, 2] * 2 + 1))
    width = width or native_w
    height = height or int(round(width * native_h / native_w))
    K = K.copy()
    K[0] *= width / native_w
    K[1] *= height / native_h

    if normalize_scene:
        t = poses[:, :3, 3]
        center = (t.min(0) + t.max(0)) / 2
        scale = 2.0 / ((t.max(0) - t.min(0)).max() + 3.0)
        poses = poses.copy()
        poses[:, :3, 3] = (poses[:, :3, 3] - center) * scale

    n = len(poses)
    indices = np.unique(np.linspace(0, n - 1, min(num_views, n)).round().astype(int))
    cams = []
    for i in indices:
        gt = gt_files[i] if i < len(gt_files) else None
        cams.append((K, np.linalg.inv(poses[i]), f"cam{i:04d}", gt))
    return cams, width, height


###
# Mesh IO
###
def load_mesh(path: Path):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"{path} has no triangles")
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors, dtype=np.float32)
    else:
        colors = np.full_like(vertices, 0.75)
    return mesh, vertices, faces, np.clip(colors, 0, 1)


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted vertex normals."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)  # length = 2 * area
    normals = torch.zeros_like(vertices)
    for k in range(3):
        normals.index_add_(0, faces[:, k], fn)
    return torch.nn.functional.normalize(normals, dim=-1)


###
# Torch backend: exact z-buffered rasterizer
###
@torch.no_grad()
def rasterize_torch(
    vertices: torch.Tensor,  # (V, 3) world
    faces: torch.Tensor,  # (F, 3) long
    K: np.ndarray,
    w2c: np.ndarray,
    height: int,
    width: int,
    max_candidates: int = 1 << 25,
):
    """Visibility pass. Pixel (r, c) is sampled at continuous image coordinates (c, r),
    i.e. pixel centers are at integer coordinates (the OpenCV/Open3D convention).

    Returns:
        face_id: (H, W) long, -1 for background
        bary: (H, W, 3) barycentric coordinates in the winning face
        cam_xyz: (V, 3) camera-space vertices
    """
    device = vertices.device
    Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
    w2ct = torch.as_tensor(w2c, dtype=torch.float32, device=device)
    cam = vertices @ w2ct[:3, :3].T + w2ct[:3, 3]
    z = cam[:, 2].clamp_min(NEAR)
    px = Kt[0, 0] * cam[:, 0] / z + Kt[0, 2]
    py = Kt[1, 1] * cam[:, 1] / z + Kt[1, 2]

    # Cull faces with any vertex behind the near plane (no clipping), degenerate or outside.
    in_front = (cam[:, 2] > NEAR)[faces].all(dim=1)
    fx, fy, fz = px[faces], py[faces], z[faces]  # (F, 3)
    area = (fx[:, 1] - fx[:, 0]) * (fy[:, 2] - fy[:, 0]) - (fx[:, 2] - fx[:, 0]) * (
        fy[:, 1] - fy[:, 0]
    )
    x_min = fx.min(1).values.ceil().clamp_min(0)
    x_max = fx.max(1).values.floor().clamp_max(width - 1)
    y_min = fy.min(1).values.ceil().clamp_min(0)
    y_max = fy.max(1).values.floor().clamp_max(height - 1)
    bw, bh = x_max - x_min + 1, y_max - y_min + 1
    keep = in_front & (area.abs() > 1e-12) & (bw > 0) & (bh > 0)
    ids = keep.nonzero().squeeze(1)

    zbuf = torch.full((height * width,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device)
    if len(ids) > 0:
        size = torch.maximum(bw[ids], bh[ids]).long()
        k = 4
        lower = 0
        while lower < int(size.max()):
            sel = ids[(size > lower) & (size <= k)]
            lower, k_cur, k = k, k, k * 2
            if len(sel) == 0:
                continue
            offs = torch.arange(k_cur, device=device)
            oy, ox = torch.meshgrid(offs, offs, indexing="ij")
            oy, ox = oy.reshape(1, -1), ox.reshape(1, -1)
            chunk = max(1, max_candidates // (k_cur * k_cur))
            for s in range(0, len(sel), chunk):
                f = sel[s : s + chunk]
                u = x_min[f, None] + ox  # (n, k*k)
                v = y_min[f, None] + oy
                ok = (u <= x_max[f, None]) & (v <= y_max[f, None])

                x0, x1, x2 = (fx[f, i, None] for i in range(3))
                y0, y1, y2 = (fy[f, i, None] for i in range(3))
                a = area[f, None]
                w0 = ((x1 - u) * (y2 - v) - (x2 - u) * (y1 - v)) / a
                w1 = ((x2 - u) * (y0 - v) - (x0 - u) * (y2 - v)) / a
                w2 = 1.0 - w0 - w1
                eps = -1e-6
                ok &= (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
                # perspective-correct depth: 1/z is affine in screen space
                inv_z = w0 / fz[f, 0, None] + w1 / fz[f, 1, None] + w2 / fz[f, 2, None]
                depth = 1.0 / inv_z.clamp_min(1e-12)
                ok &= torch.isfinite(depth)
                if not ok.any():
                    continue
                pix = (v.long() * width + u.long())[ok]
                # float32 bits of positive floats are monotonic: nearest = smallest key
                key = (depth[ok].contiguous().view(torch.int32).long() << 32) | f[:, None].expand_as(ok)[ok]
                zbuf.scatter_reduce_(0, pix, key, reduce="amin", include_self=True)

    hit = zbuf != torch.iinfo(torch.int64).max
    face_id = torch.where(hit, zbuf & 0xFFFFFFFF, torch.full_like(zbuf, -1)).view(height, width)

    # Barycentrics of the winner, recomputed at pixel centers
    bary = torch.zeros(height, width, 3, device=device)
    h_idx = face_id >= 0
    if h_idx.any():
        rr, cc = h_idx.nonzero(as_tuple=True)
        f = face_id[rr, cc]
        u, v = cc.float(), rr.float()
        x0, x1, x2 = (fx[f, i] for i in range(3))
        y0, y1, y2 = (fy[f, i] for i in range(3))
        a = area[f]
        w0 = ((x1 - u) * (y2 - v) - (x2 - u) * (y1 - v)) / a
        w1 = ((x2 - u) * (y0 - v) - (x0 - u) * (y2 - v)) / a
        w2 = 1.0 - w0 - w1
        # perspective-correct attribute weights
        p0, p1, p2 = w0 / fz[f, 0], w1 / fz[f, 1], w2 / fz[f, 2]
        s = (p0 + p1 + p2).clamp_min(1e-20)
        bary[rr, cc] = torch.stack((p0 / s, p1 / s, p2 / s), dim=-1)
    return face_id, bary, cam


@torch.no_grad()
def render_torch(vertices, faces, colors, normals, K, w2c, height, width, ssaa=2, device=None):
    """Phong-shaded render with supersampling anti-aliasing. Returns (H, W, 3) uint8."""
    Ks = np.array(K, dtype=np.float64).copy()
    Ks[:2] *= ssaa  # pixel centers sit on integers: scale about the origin pixel
    Ks[0, 2] = (K[0, 2] + 0.5) * ssaa - 0.5
    Ks[1, 2] = (K[1, 2] + 0.5) * ssaa - 0.5
    H, W = height * ssaa, width * ssaa

    face_id, bary, cam = rasterize_torch(vertices, faces, Ks, w2c, H, W)
    # Shade in camera space (camera at the origin looking along +z)
    normals = normals @ torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=normals.device).T
    bg = torch.tensor(BACKGROUND, device=vertices.device)
    img = bg.expand(H, W, 3).clone()

    mask = face_id >= 0
    if mask.any():
        f = face_id[mask]  # (n,)
        b = bary[mask]  # (n, 3)
        tri = faces[f]  # (n, 3)
        interp = lambda attr: (attr[tri] * b[..., None]).sum(1)  # noqa: E731
        base = interp(colors)
        n = torch.nn.functional.normalize(interp(normals), dim=-1)
        pos = interp(cam)  # camera space, camera at origin
        view = torch.nn.functional.normalize(-pos, dim=-1)
        # two-sided lighting: flip normals facing away from the viewer
        n = torch.where((n * view).sum(-1, keepdim=True) < 0, -n, n)

        def light(direction, strength):
            l = torch.nn.functional.normalize(
                torch.as_tensor(direction, dtype=torch.float32, device=n.device), dim=0
            )
            diff = (n * l).sum(-1, keepdim=True).clamp_min(0)
            half = torch.nn.functional.normalize(l + view, dim=-1)
            spec = (n * half).sum(-1, keepdim=True).clamp_min(0) ** 32
            return strength * diff, strength * spec

        # camera space: +x right, +y down, +z forward. Headlight + a key light from upper left.
        d1, s1 = light([0.0, 0.0, -1.0], 0.55)
        d2, s2 = light([-0.5, -0.7, -0.5], 0.35)
        shaded = base * (0.4 + d1 + d2) + 0.15 * (s1 + s2)
        img[mask] = shaded.clamp(0, 1)

    if ssaa > 1:
        img = img.view(height, ssaa, width, ssaa, 3).mean(dim=(1, 3))
    return (img.clamp(0, 1) * 255).round().byte().cpu().numpy()


###
# Open3D backend
###
def open3d_available() -> bool:
    """Probe in a subprocess: a missing GL/Vulkan stack may abort the process."""
    code = (
        "import open3d as o3d, numpy as np;"
        "m=o3d.geometry.TriangleMesh.create_box();m.compute_vertex_normals();"
        "r=o3d.visualization.rendering.OffscreenRenderer(64,64);"
        "mat=o3d.visualization.rendering.MaterialRecord();mat.shader='defaultLit';"
        "r.scene.add_geometry('m',m,mat);"
        "r.setup_camera(60,[.5,.5,.5],[2,2,2],[0,0,1]);"
        "a=np.asarray(r.render_to_image());"
        "assert a.std()>0"
    )
    try:
        return (
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, timeout=120
            ).returncode
            == 0
        )
    except (subprocess.TimeoutExpired, OSError):
        return False


class Open3DRenderer:
    def __init__(self, mesh, width: int, height: int):
        import open3d as o3d

        self.o3d = o3d
        mesh = self._double_sided(o3d, mesh)
        rendering = o3d.visualization.rendering
        self.renderer = rendering.OffscreenRenderer(width, height)
        mat = rendering.MaterialRecord()
        mat.shader = "defaultLit"
        self.renderer.scene.set_background([*BACKGROUND, 1.0])
        self.renderer.scene.add_geometry("mesh", mesh, mat)
        self.size = (width, height)

    @staticmethod
    def _double_sided(o3d, mesh):
        """Copy of the mesh with every triangle duplicated with reversed winding
        (and its own, opposite vertex normals), so back faces are never culled
        and lit from the viewer side. Filament culls single-sided triangles and
        otherwise some views of open surfaces come out solid black."""
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        n = len(vertices)
        both = o3d.geometry.TriangleMesh()
        both.vertices = o3d.utility.Vector3dVector(np.concatenate([vertices, vertices]))
        both.triangles = o3d.utility.Vector3iVector(
            np.concatenate([faces, faces[:, ::-1] + n])
        )
        if mesh.has_vertex_colors():
            colors = np.asarray(mesh.vertex_colors)
            both.vertex_colors = o3d.utility.Vector3dVector(np.concatenate([colors, colors]))
        both.compute_vertex_normals()  # flipped copy gets the opposite normals
        return both

    def render(self, K, w2c) -> np.ndarray:
        w, h = self.size
        intrinsic = self.o3d.camera.PinholeCameraIntrinsic(
            w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        )
        self.renderer.setup_camera(intrinsic, np.asarray(w2c, dtype=np.float64))
        return np.asarray(self.renderer.render_to_image()).copy()


###
# Driver
###
def render_mesh_views(
    mesh_path: Path,
    cams,
    width: int,
    height: int,
    backend: str,
    out_dir: Path,
    ssaa: int,
    with_gt: bool,
    device: torch.device,
) -> List[Path]:
    mesh, vertices_np, faces_np, colors_np = load_mesh(mesh_path)
    print(f"{mesh_path}: {len(vertices_np)} vertices, {len(faces_np)} triangles ({backend})")

    if backend == "open3d":
        renderer = Open3DRenderer(mesh, width, height)
    else:
        vertices = torch.from_numpy(vertices_np).to(device)
        faces = torch.from_numpy(faces_np).to(device)
        colors = torch.from_numpy(colors_np).to(device)
        normals = vertex_normals(vertices, faces)

    outputs, tiles = [], []
    for cam in cams:
        K, w2c, name = cam[:3]
        gt = cam[3] if len(cam) > 3 else None
        if backend == "open3d":
            image = renderer.render(K, w2c)
        else:
            image = render_torch(vertices, faces, colors, normals, K, w2c, height, width, ssaa, device)

        tile = image
        if with_gt and gt is not None:
            gt_im = cv2.cvtColor(cv2.resize(cv2.imread(str(gt)), (width, height)), cv2.COLOR_BGR2RGB)
            tile = np.concatenate((gt_im, image), axis=1)
        path = out_dir / f"{mesh_path.stem}_{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))
        outputs.append(path)
        tiles.append(tile)

    # contact sheet
    cols = min(len(tiles), 3 if tiles[0].shape[1] <= width else 2)
    rows = math.ceil(len(tiles) / cols)
    sheet = np.full((rows * tiles[0].shape[0], cols * tiles[0].shape[1], 3), 255, np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * tile.shape[0] : (r + 1) * tile.shape[0], c * tile.shape[1] : (c + 1) * tile.shape[1]] = tile
    sheet_path = out_dir / f"{mesh_path.stem}_sheet.png"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    outputs.append(sheet_path)
    return outputs


def main(argv=None):
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meshes", nargs="+", type=Path, help="one or more .ply meshes")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/render"))
    parser.add_argument("--backend", choices=["auto", "open3d", "torch"], default="torch")
    parser.add_argument("--width", type=int, default=None, help="default 800 (orbit) or the dataset's image width")
    parser.add_argument("--height", type=int, default=None, help="default 600 (orbit) or follows the dataset's aspect")
    parser.add_argument("--num_views", type=int, default=8)
    parser.add_argument("--fov", type=float, default=50.0, help="vertical field of view of orbit views, degrees")
    parser.add_argument("--elevation", type=float, default=25.0, help="orbit camera elevation, degrees")
    parser.add_argument("--up", choices=list(UP_AXES), default="z", help="world up axis for orbit views")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="dataset folder with poses.txt and intrinsic.txt: render from its cameras instead of an orbit")
    parser.add_argument("--normalize_scene", action="store_true",
                        help="normalize dataset poses like ImageDataset(normalize_scene=True), for bounded-fusion meshes")
    parser.add_argument("--with_gt", action="store_true", help="put the dataset RGB image next to each render")
    parser.add_argument("--ssaa", type=int, default=2, help="supersampling factor of the torch backend")
    # fmt: on
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backend = args.backend
    if backend == "auto":
        backend = "open3d" if open3d_available() else "torch"
        print(f"Auto-selected backend: {backend}")

    if args.dataset is not None:
        dataset_cams, width, height = dataset_cameras(
            args.dataset, args.num_views, args.width, args.height, args.normalize_scene
        )
    else:
        width, height = args.width or 800, args.height or 600

    all_outputs = []
    for mesh_path in args.meshes:
        if args.dataset is not None:
            cams = dataset_cams
        else:
            _, vertices_np, _, _ = load_mesh(mesh_path)
            cams = orbit_cameras(
                vertices_np, args.num_views, width, height, args.fov, args.elevation, args.up
            )
        all_outputs += render_mesh_views(
            mesh_path, cams, width, height, backend, args.output_dir, args.ssaa, args.with_gt, device
        )
    print("Wrote:")
    for p in all_outputs:
        print(" ", p)
    return all_outputs


if __name__ == "__main__":
    main()
