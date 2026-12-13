#include <c10/cuda/CUDAException.h>

#include "hashmap_gpu.cuh"
#include "minivec.h"
#include "sampler.h"

namespace {
// Kernels reinterpret the buffers as packed float32 vectors.
inline at::Tensor to_float_contiguous(const at::Tensor& t) {
    return t.to(t.device(), torch::kFloat32).contiguous();
}
}  // namespace

__global__ void ray_find_near_far_kernel(
        stdgpu::unordered_map<MiniVec<int, 3>,
                              int,
                              MiniVecHash<int, 3>,
                              MiniVecEq<int, 3>> map,
        const MiniVec<float, 3>* ray_origins,
        const MiniVec<float, 3>* ray_directions,
        const MiniVec<float, 3>* bbox_min,
        const MiniVec<float, 3>* bbox_max,
        float* ray_nears,
        float* ray_fars,
        const float t_min,
        const float t_max,
        const float t_step,
        const float grid2cell_multiplier,
        const int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    auto xyz_min = bbox_min[0];
    auto xyz_max = bbox_max[0];

    auto ray_o = ray_origins[idx];
    auto ray_d = ray_directions[idx];

    const float cell2grid_multiplier = 1.0f / grid2cell_multiplier;
    const float t_grid_step = grid2cell_multiplier * 0.5f;

    // Analytic ray-AABB slab intersection [t_box_near, t_box_far]. The ray
    // origin may well be outside of the box (e.g. a camera), in which case the
    // march has to start at the box entry instead of at t_min.
    float t_box_near = -INFINITY;
    float t_box_far = INFINITY;
    bool hit = true;
    for (int d = 0; d < 3; ++d) {
        const float o = ray_o[d];
        const float dir = ray_d[d];
        if (fabsf(dir) < 1e-12f) {
            // Parallel to this slab: either always inside or never inside
            if (o < xyz_min[d] || o > xyz_max[d]) {
                hit = false;
            }
            continue;
        }
        const float inv = 1.0f / dir;
        float t0 = (xyz_min[d] - o) * inv;
        float t1 = (xyz_max[d] - o) * inv;
        if (t0 > t1) {
            const float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        t_box_near = fmaxf(t_box_near, t0);
        t_box_far = fminf(t_box_far, t1);
    }

    const float t_start = fmaxf(t_min, t_box_near);
    const float t_end = fminf(t_max, t_box_far);
    if (!hit || !(t_start < t_end)) {
        ray_nears[idx] = -1;
        ray_fars[idx] = -1;
        return;
    }

    float near = -1;
    float far = -1;
    float t = t_start;

    // Coarse estimate
    while (t < t_end) {
        auto xyz_cell = ray_o + t * ray_d;

        // Empty check
        auto xyz_grid = floor((xyz_cell * cell2grid_multiplier)).cast<int>();
        auto it = map.find(xyz_grid);
        if (it != map.end()) {
            // Valid sample exists. The first hit fixes near (with a margin of
            // one half grid); every later hit only pushes far.
            // If this branch is never reached, near/far stay -1, indicating no
            // valid sample exists along this ray.
            if (near < 0) {
                near = fmaxf(t - t_grid_step, t_start);
            }
            far = fminf(t + t_grid_step, t_end);
        }

        t += t_grid_step;
    }
    ray_nears[idx] = near;
    ray_fars[idx] = far;
}

std::tuple<at::Tensor, at::Tensor> ray_find_near_far(
        const HashMap& hashmap,
        const at::Tensor& ray_origins,
        const at::Tensor& ray_directions,
        const at::Tensor& bbox_min,
        const at::Tensor& bbox_max,
        const float t_min,
        const float t_max,
        const float t_step,
        const float grid2cell_multiplier) {
    // Ray sample is for 3D hash map only

    using key_t = MiniVec<int, 3>;
    using eq_t = MiniVecEq<int, 3>;
    using hash_t = MiniVecHash<int, 3>;

    auto hashmap_impl =
            std::dynamic_pointer_cast<HashMapGPUImpl<key_t, hash_t, eq_t>>(
                    hashmap.impl_);
    if (hashmap_impl == nullptr) {
        TORCH_CHECK(false,
                "hashmap is not a GPU hashmap of type <int, 3>, ray sample not "
                "supported");
    }

    stdgpu::unordered_map<key_t, int, hash_t, eq_t> map =
            hashmap_impl->backend_;

    TORCH_CHECK(ray_origins.is_cuda(), "ray_origins must be a CUDA tensor");
    TORCH_CHECK(ray_origins.dim() == 2 && ray_origins.size(1) == 3,
                "ray_origins must have shape (N, 3)");
    TORCH_CHECK(ray_directions.sizes() == ray_origins.sizes(),
                "ray_directions must have the same shape as ray_origins");
    TORCH_CHECK(hashmap.device() == ray_origins.device(),
                "hashmap and rays must be on the same device");
    c10::cuda::CUDAGuard device_guard(ray_origins.device());

    int len = ray_origins.size(0);

    auto float_options = at::TensorOptions()
                                 .dtype(torch::kFloat32)
                                 .device(ray_origins.device());

    at::Tensor ray_nears = at::zeros({len}, float_options);
    at::Tensor ray_fars = at::zeros({len}, float_options);
    if (len == 0) {
        return std::make_tuple(ray_nears, ray_fars);
    }

    const auto origins_c = to_float_contiguous(ray_origins);
    const auto directions_c = to_float_contiguous(ray_directions);
    const auto bbox_min_c = to_float_contiguous(bbox_min);
    const auto bbox_max_c = to_float_contiguous(bbox_max);
    TORCH_CHECK(bbox_min_c.numel() == 3 && bbox_max_c.numel() == 3,
                "bbox_min and bbox_max must have 3 elements");

    int block_size = 256;
    int grid_size = (len + block_size - 1) / block_size;

    ray_find_near_far_kernel<<<grid_size, block_size>>>(
            map, static_cast<MiniVec<float, 3>*>(origins_c.data_ptr()),
            static_cast<MiniVec<float, 3>*>(directions_c.data_ptr()),
            static_cast<MiniVec<float, 3>*>(bbox_min_c.data_ptr()),
            static_cast<MiniVec<float, 3>*>(bbox_max_c.data_ptr()),
            ray_nears.data_ptr<float>(), ray_fars.data_ptr<float>(), t_min,
            t_max, t_step, grid2cell_multiplier, len);
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    return std::make_tuple(ray_nears, ray_fars);
}

__global__ void ray_sample_count_kernel(
        stdgpu::unordered_map<MiniVec<int, 3>,
                              int,
                              MiniVecHash<int, 3>,
                              MiniVecEq<int, 3>> map,
        const MiniVec<float, 3>* ray_origins,
        const MiniVec<float, 3>* ray_directions,
        const float* ray_nears,
        const float* ray_fars,
        int64_t* ray_sample_counts,  // temporary
        int64_t* ray_indices,
        float* t_nears,
        float* t_fars,
        const int64_t* prefix_sum_ray_sample_counts,
        const int64_t max_samples_per_ray,
        const float grid2cell_multiplier,
        const int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    auto ray_o = ray_origins[idx];
    auto ray_d = ray_directions[idx];
    auto ray_near = ray_nears[idx];
    auto ray_far = ray_fars[idx];

    bool allocation_pass = (ray_sample_counts != nullptr);
    bool assignment_pass = (ray_indices != nullptr) && (t_nears != nullptr) &&
                           (t_fars != nullptr) &&
                           (prefix_sum_ray_sample_counts != nullptr);
    if (!allocation_pass && !assignment_pass) return;
    if (allocation_pass && assignment_pass) {
        printf("Cannot run allocation and assignment in the same pass, "
               "abort!\n");
        return;
    }

    // Rays that never touch the grid (near < 0, marked by ray_find_near_far)
    // or have an empty/invalid range contribute no samples. The counts are
    // zero-initialized, so there is nothing to write for them.
    if (!(ray_near >= 0 && ray_near < ray_far)) {
        return;
    }

    const float cell2grid_multiplier = 1.0f / grid2cell_multiplier;

    const float t_step =
            fmaxf(0.7f, (ray_far - ray_near) / (float)max_samples_per_ray);

    const float t_cell_step = t_step;
    // Skip empty space by (at most) half a grid, so that no grid can be
    // jumped over entirely even with large sample steps.
    const float t_grid_step =
            fminf(t_step * grid2cell_multiplier, grid2cell_multiplier * 0.5f);

    float t = ray_near;
    float t_near = ray_near;
    int local_count = 0;

    int64_t start = -1, end = -1;
    if (assignment_pass) {
        start = (idx == 0) ? 0 : prefix_sum_ray_sample_counts[idx - 1];
        end = prefix_sum_ray_sample_counts[idx];
    }

    while (t < ray_far) {
        auto xyz_cell = ray_o + t * ray_d;

        // Empty check
        auto xyz_grid = floor((xyz_cell * cell2grid_multiplier)).cast<int>();
        auto it = map.find(xyz_grid);
        if (it == map.end()) {
            // Restart the interval after the empty gap, so that the next
            // occupied sample does not span empty space.
            t += t_grid_step;
            t_near = t;
        } else {
            t += t_cell_step;
            if (assignment_pass) {
                ray_indices[start + local_count] = idx;
                t_nears[start + local_count] = t_near;
                t_fars[start + local_count] = t;
            }
            t_near = t;

            local_count++;
        }
    }
    if (allocation_pass) {
        ray_sample_counts[idx] = local_count;
    }

    if (assignment_pass) {
        if (end != start + local_count) {
            printf("[thread %d]Inconsistent sample counts between allocation "
                   "and assignment. Should never reach here!\n",
                   idx);
        }
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> ray_sample(
        const HashMap& hashmap,
        const at::Tensor& ray_origins,
        const at::Tensor& ray_directions,
        const at::Tensor& ray_nears,
        const at::Tensor& ray_fars,
        const at::Tensor& bbox_min,
        const at::Tensor& bbox_max,
        const int64_t max_samples_per_ray,
        const float grid2cell_multiplier) {
    // Ray sample is for 3D hash map only

    using key_t = MiniVec<int, 3>;
    using eq_t = MiniVecEq<int, 3>;
    using hash_t = MiniVecHash<int, 3>;

    auto hashmap_impl =
            std::dynamic_pointer_cast<HashMapGPUImpl<key_t, hash_t, eq_t>>(
                    hashmap.impl_);
    if (hashmap_impl == nullptr) {
        TORCH_CHECK(false,
                "hashmap is not a GPU hashmap of type <int, 3>, ray sample not "
                "supported");
    }

    stdgpu::unordered_map<key_t, int, hash_t, eq_t> map =
            hashmap_impl->backend_;

    TORCH_CHECK(ray_origins.is_cuda(), "ray_origins must be a CUDA tensor");
    TORCH_CHECK(ray_origins.dim() == 2 && ray_origins.size(1) == 3,
                "ray_origins must have shape (N, 3)");
    TORCH_CHECK(ray_directions.sizes() == ray_origins.sizes(),
                "ray_directions must have the same shape as ray_origins");
    TORCH_CHECK(hashmap.device() == ray_origins.device(),
                "hashmap and rays must be on the same device");
    TORCH_CHECK(max_samples_per_ray > 0, "max_samples_per_ray must be > 0");
    c10::cuda::CUDAGuard device_guard(ray_origins.device());

    int len = ray_origins.size(0);

    auto int64_options = at::TensorOptions()
                                 .dtype(torch::kInt64)
                                 .device(ray_origins.device());
    auto float_options = at::TensorOptions()
                                 .dtype(torch::kFloat32)
                                 .device(ray_origins.device());

    if (len == 0) {
        return std::make_tuple(at::zeros({0}, int64_options),
                               at::zeros({0}, float_options),
                               at::zeros({0}, float_options),
                               at::zeros({0}, int64_options));
    }

    const auto origins_c = to_float_contiguous(ray_origins);
    const auto directions_c = to_float_contiguous(ray_directions);
    const auto nears_c = to_float_contiguous(ray_nears);
    const auto fars_c = to_float_contiguous(ray_fars);
    TORCH_CHECK(nears_c.numel() == len && fars_c.numel() == len,
                "ray_nears and ray_fars must have one entry per ray");

    int block_size = 256;
    int grid_size = (len + block_size - 1) / block_size;

    // bbox_min / bbox_max are accepted for API compatibility. The ranges are
    // already clipped to the box by ray_find_near_far.
    (void)bbox_min;
    (void)bbox_max;

    at::Tensor ray_sample_counts = at::zeros({len}, int64_options);
    ray_sample_count_kernel<<<grid_size, block_size>>>(
            map, static_cast<MiniVec<float, 3>*>(origins_c.data_ptr()),
            static_cast<MiniVec<float, 3>*>(directions_c.data_ptr()),
            nears_c.data_ptr<float>(), fars_c.data_ptr<float>(),
            ray_sample_counts.data_ptr<int64_t>(), nullptr, nullptr, nullptr,
            nullptr, max_samples_per_ray, grid2cell_multiplier, len);
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    at::Tensor prefix_sum_ray_sample_counts = at::cumsum(ray_sample_counts, 0);

    int64_t total_count =
            prefix_sum_ray_sample_counts.index({-1}).item<int64_t>();

    at::Tensor ray_indices = at::zeros({total_count}, int64_options);
    at::Tensor t_nears = at::zeros({total_count}, float_options);
    at::Tensor t_fars = at::zeros({total_count}, float_options);
    if (total_count == 0) {
        return std::make_tuple(ray_indices, t_nears, t_fars,
                               prefix_sum_ray_sample_counts);
    }

    ray_sample_count_kernel<<<grid_size, block_size>>>(
            map, static_cast<MiniVec<float, 3>*>(origins_c.data_ptr()),
            static_cast<MiniVec<float, 3>*>(directions_c.data_ptr()),
            nears_c.data_ptr<float>(), fars_c.data_ptr<float>(), nullptr,
            ray_indices.data_ptr<int64_t>(), t_nears.data_ptr<float>(),
            t_fars.data_ptr<float>(),
            prefix_sum_ray_sample_counts.data_ptr<int64_t>(),
            max_samples_per_ray, grid2cell_multiplier, len);
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    return std::make_tuple(ray_indices, t_nears, t_fars,
                           prefix_sum_ray_sample_counts);
}
