import glob
import os
import os.path as osp
import subprocess

from setuptools import setup
import torch.utils.cpp_extension as _cpp_ext
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT_DIR = osp.dirname(osp.abspath(__file__))

# stdgpu is a git submodule. It is configured, built and installed under
# build/stdgpu so that the submodule working tree stays clean.
STDGPU_DIR = osp.join(ROOT_DIR, "ext", "stdgpu")
STDGPU_BUILD_DIR = osp.join(ROOT_DIR, "build", "stdgpu", "build")
STDGPU_INSTALL_DIR = osp.join(ROOT_DIR, "build", "stdgpu", "install")


def find_cuda_home():
    """Locate the CUDA toolkit without requiring CUDA_HOME or PATH to be set.

    torch already checks $CUDA_HOME, `nvcc` on PATH and /usr/local/cuda; fall
    back to the newest versioned /usr/local/cuda-* toolkit that ships nvcc.
    """
    home = _cpp_ext.CUDA_HOME
    if home and osp.isfile(osp.join(home, "bin", "nvcc")):
        return home
    candidates = sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
    return osp.dirname(osp.dirname(candidates[0])) if candidates else None


CUDA_HOME = find_cuda_home()
if CUDA_HOME:
    # Make nvcc discoverable by CMake (stdgpu) and by torch's BuildExtension,
    # also inside uv's isolated build environment.
    _cpp_ext.CUDA_HOME = CUDA_HOME
    os.environ["CUDA_HOME"] = CUDA_HOME
    os.environ["PATH"] = (
        osp.join(CUDA_HOME, "bin") + os.pathsep + os.environ.get("PATH", "")
    )

CC_FLAGS = ["-std=c++20", "-O3", "-fPIC", "-Wunused-local-typedefs"]
NVCC_FLAGS = [
    "-std=c++20",
    "-O3",
    "-Xcompiler=-fno-gnu-unique,-fPIC",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    # torch's headers use "module" as an identifier, which nvcc flags with
    # warning #3189-D on every translation unit.
    "-diag-suppress=3189",
]

include_dirs = [
    osp.join(ROOT_DIR, "ash", "src"),
    osp.join(STDGPU_INSTALL_DIR, "include"),
]
library_dirs = [osp.join(STDGPU_INSTALL_DIR, "lib")]
libraries = ["stdgpu"]

# Only honored when explicitly requested (CUDA >= 11 ships CUB).
cub_home = os.environ.get("CUB_HOME")
if cub_home:
    include_dirs.append(osp.realpath(cub_home).replace("\\ ", " "))


def cuda_arch_list():
    """Architectures from TORCH_CUDA_ARCH_LIST (e.g. "8.0;9.0+PTX"), as
    CMake architecture numbers (e.g. ["80", "90"])."""
    archs = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    out = []
    for a in archs.replace(" ", ";").split(";"):
        a = a.strip().split("+")[0]
        if a:
            out.append(a.replace(".", ""))
    return out


def build_stdgpu():
    if not osp.isfile(osp.join(STDGPU_DIR, "CMakeLists.txt")):
        raise RuntimeError(
            f"{STDGPU_DIR}/CMakeLists.txt not found. Fetch the stdgpu submodule "
            "with `git submodule update --init --recursive`."
        )

    cmake_flags = [
        f"-DCMAKE_INSTALL_PREFIX={STDGPU_INSTALL_DIR}",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTDGPU_BUILD_SHARED_LIBS=OFF",
        "-DSTDGPU_BUILD_EXAMPLES=OFF",
        "-DSTDGPU_BUILD_BENCHMARKS=OFF",
        "-DSTDGPU_BUILD_TESTS=OFF",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
    ]
    if CUDA_HOME:
        cmake_flags.append(f"-DCMAKE_CUDA_COMPILER={osp.join(CUDA_HOME, 'bin', 'nvcc')}")
    archs = cuda_arch_list()
    if archs:
        cmake_flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(archs)}")

    print("Building stdgpu ...", flush=True)
    os.makedirs(STDGPU_BUILD_DIR, exist_ok=True)
    subprocess.run(
        ["cmake", "-S", STDGPU_DIR, "-B", STDGPU_BUILD_DIR] + cmake_flags,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", STDGPU_BUILD_DIR, "--target", "install", "--parallel"],
        check=True,
    )


class AshBuildExtension(BuildExtension):
    """Builds stdgpu with CMake right before compiling the extension, so that
    metadata-only commands (egg_info, sdist, ...) do not trigger a CMake build."""

    def build_extensions(self):
        build_stdgpu()
        super().build_extensions()


# Default to the architecture of the visible GPU (torch would otherwise probe
# it as well); fall back to torch's own default when no GPU is present.
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    except Exception:
        pass

ext_modules = [
    CUDAExtension(
        "__ash",
        [
            "ash/src/pybind.cpp",
            "ash/src/hashmap.cpp",
            "ash/src/hashmap_gpu.cu",
            "ash/src/hashmap_cpu.cpp",
            "ash/src/sampler.cu",
            "ash/src/grid.cu",
        ],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args={"cxx": CC_FLAGS, "nvcc": NVCC_FLAGS},
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": AshBuildExtension},
)
