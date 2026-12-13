#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>

#include <algorithm>

#include <stdgpu/unordered_map.cuh>

#include "dispatch.h"
#include "hashmap_impl.h"

struct HeapContext {
    int* heap_counter;
    int* heap;
    int capacity;  // number of slots in `heap`, guards against over-insertion
};

// External to avoid constructor on kernel
inline HeapContext construct_heap_ctx(at::Tensor& heap_counter,
                                      at::Tensor& heap,
                                      int64_t capacity) {
    HeapContext ctx;
    ctx.heap_counter = heap_counter.data_ptr<int>();
    ctx.heap = heap.data_ptr<int>();
    ctx.capacity = static_cast<int>(capacity);
    return ctx;
}

template <typename Blob>
struct ValueContext {
    /// Reinterpret values as blocks for faster copying

    /// value_ptrs[i]: Blob[M][value_blob_sizes[i]]
    /// external_value_ptrs[i]: Blob[M][value_blob_sizes[i]]
    int64_t n_values;            // N
    int64_t* value_blob_sizes;   // [N]
    Blob** value_ptrs;           // [N]
    Blob** external_value_ptrs;  // [N]
};

template <typename Blob>
void destruct_value_ctx(ValueContext<Blob> ctx) {
    C10_CUDA_CHECK(cudaFree(ctx.value_blob_sizes));
    C10_CUDA_CHECK(cudaFree(ctx.value_ptrs));
    C10_CUDA_CHECK(cudaFree(ctx.external_value_ptrs));
}

template <typename Blob>
ValueContext<Blob> construct_value_ctx(
        const std::unordered_map<std::string, at::Tensor>& values,
        const std::unordered_map<std::string, at::Tensor>& external_values,
        const std::vector<int64_t>& value_blob_sizes) {
    // Use DISPATCH to decide the Blob template before calling this function
    ValueContext<Blob> ctx;

    ctx.n_values = value_blob_sizes.size();

    C10_CUDA_CHECK(cudaMalloc(&ctx.value_ptrs, ctx.n_values * sizeof(Blob*)));
    C10_CUDA_CHECK(
            cudaMalloc(&ctx.external_value_ptrs, ctx.n_values * sizeof(Blob*)));

    // Owned by the context (released in destruct_value_ctx). A local
    // thrust::device_vector would be freed on return and leave the kernel with
    // a dangling pointer.
    C10_CUDA_CHECK(cudaMalloc(&ctx.value_blob_sizes,
                              ctx.n_values * sizeof(int64_t)));
    C10_CUDA_CHECK(cudaMemcpy(ctx.value_blob_sizes, value_blob_sizes.data(),
                              ctx.n_values * sizeof(int64_t),
                              cudaMemcpyHostToDevice));

    std::vector<Blob*> value_ptrs, external_value_ptrs;
    for (auto kv : values) {
        auto& name = kv.first;
        auto& tensor = kv.second;
        auto& external_tensor = external_values.at(name);

        value_ptrs.push_back((Blob*)tensor.data_ptr());
        external_value_ptrs.push_back((Blob*)external_tensor.data_ptr());
    }

    C10_CUDA_CHECK(cudaMemcpy(ctx.value_ptrs, value_ptrs.data(),
                              ctx.n_values * sizeof(Blob*),
                              cudaMemcpyHostToDevice));
    C10_CUDA_CHECK(cudaMemcpy(ctx.external_value_ptrs,
                              external_value_ptrs.data(),
                              ctx.n_values * sizeof(Blob*),
                              cudaMemcpyHostToDevice));

    return ctx;
}

// Compute the max data blob size for fast copying/dispatching.
inline std::pair<int64_t, std::vector<int64_t>> get_max_blob_size(
        const std::unordered_map<std::string, at::Tensor>& values,
        const std::unordered_map<std::string, at::Tensor>& external_values) {
    std::vector<int64_t> value_item_sizes;
    for (auto& kv : values) {
        auto& name = kv.first;
        auto& tensor = kv.second;
        auto& external_tensor = external_values.at(name);

        int64_t item_size =
                (tensor.numel() / tensor.size(0)) * tensor.element_size();
        value_item_sizes.push_back(item_size);
    }

    int64_t block_size = 1u;

    int64_t n = value_item_sizes.size();
    const std::vector<int64_t> kDivisors = {16, 12, 8, 4, 2, 1};
    for (const auto& divisor : kDivisors) {
        bool valid = true;

        for (int64_t i = 0; i < n; ++i) {
            int64_t value_item_size = value_item_sizes[i];
            valid = valid && (value_item_size % divisor == 0);
        }
        if (valid) {
            block_size = divisor;
            break;
        }
    }

    for (auto& s : value_item_sizes) {
        s /= block_size;
    }
    return std::make_pair(block_size, value_item_sizes /* in blobs */);
}

template <typename Key, typename Hash, typename Eq>
class HashMapGPUImpl : public HashMapImpl {
public:
    HashMapGPUImpl(int64_t key_dim,
                   int64_t capacity,
                   at::Tensor& heap,
                   c10::Device device)
        : HashMapImpl(key_dim, capacity, heap, device) {
        c10::cuda::CUDAGuard device_guard(device);
        allocate(capacity_);
    }

    ~HashMapGPUImpl() {
        c10::cuda::CUDAGuard device_guard(device());
        free();
    }

    void allocate(int64_t capacity) {
        // stdgpu only reserves a limited number of excess (collision) slots
        // per table, which overflows when the table is filled close to 100%
        // ("Associated bucket and excess list full") and silently drops keys.
        // Keep the external heap/embeddings at `capacity` and give the hash
        // table backing a load factor <= 0.5.
        const int64_t backend_capacity =
                std::max<int64_t>(capacity * 2, kMinBackendCapacity);
        backend_ =
                stdgpu::unordered_map<Key, int, Hash, Eq>::createDeviceObject(
                        backend_capacity);
    }
    void free() {
        stdgpu::unordered_map<Key, int, Hash, Eq>::destroyDeviceObject(
                backend_);
    }

    static constexpr int64_t kMinBackendCapacity = 1024;

    std::pair<at::Tensor, at::Tensor> find(const at::Tensor& keys) override;

    void insert_keys(const at::Tensor& keys) override;

    void insert(const at::Tensor& keys,
                const std::unordered_map<std::string, at::Tensor>& values,
                const std::unordered_map<std::string, at::Tensor>&
                        external_values) override;

    void erase(const at::Tensor& keys) override;

    void clear() override;

    void load_states(
            const std::unordered_map<std::string, at::Tensor>& states) override;

    std::pair<at::Tensor, at::Tensor> items() override;

    int64_t size() override { return backend_.size(); }

    stdgpu::unordered_map<Key, int, Hash, Eq> backend_;
};

// Find
template <typename Key, typename Hash, typename Eq>
__global__ void find_kernel(stdgpu::unordered_map<Key, int, Hash, Eq> map,
                            const Key* keys,
                            int64_t* indices,
                            bool* masks,
                            int count) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    Key key = keys[tid];
    auto iter = map.find(key);
    bool flag = (iter != map.end());

    masks[tid] = flag;
    indices[tid] = flag ? iter->second : 0;
}

template <typename Key, typename Hash, typename Eq>
std::pair<at::Tensor, at::Tensor> HashMapGPUImpl<Key, Hash, Eq>::find(
        const at::Tensor& keys) {
    c10::cuda::CUDAGuard device_guard(device());
    int count = keys.size(0);

    // Return
    auto index_options =
            at::TensorOptions().dtype(torch::kInt64).device(keys.device());
    auto mask_options =
            at::TensorOptions().dtype(torch::kBool).device(keys.device());

    at::Tensor indices = at::zeros({count}, index_options);
    at::Tensor masks = at::zeros({count}, mask_options);
    if (count == 0) {
        return std::make_pair(indices, masks);
    }

    int threads = 128;
    int blocks = (count + threads - 1) / threads;

    auto keys_ptr = static_cast<const Key*>(keys.data_ptr());
    auto indices_ptr = indices.data_ptr<int64_t>();
    auto masks_ptr = masks.data_ptr<bool>();

    find_kernel<Key, Hash, Eq>
            <<<blocks, threads>>>(backend_, keys_ptr,      // input
                                  indices_ptr, masks_ptr,  // output
                                  count);
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    return std::make_pair(indices, masks);
}

// insert -- no keys
template <typename Key, typename Hash, typename Eq>
__global__ void insert_kernel(stdgpu::unordered_map<Key, int, Hash, Eq> map,
                              const Key* keys,
                              HeapContext ctx,
                              int count) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    Key key = keys[tid];

    // First apply 'try insert' with a dummy index
    auto res = map.emplace(key, 0);

    // If success, change the iterator and provide the actual index
    if (res.second) {
        int top = atomicAdd(ctx.heap_counter, 1);
        if (top >= ctx.capacity) {
            // Out of capacity: roll back instead of reading out of the heap.
            atomicSub(ctx.heap_counter, 1);
            map.erase(key);
            return;
        }
        int idx = ctx.heap[top];

        // Update from the dummy index
        res.first->second = idx;
    }
}

template <typename Key, typename Hash, typename Eq>
void HashMapGPUImpl<Key, Hash, Eq>::insert_keys(const at::Tensor& keys) {
    c10::cuda::CUDAGuard device_guard(device());
    int count = keys.size(0);
    if (count == 0) return;

    int threads = 128;
    int blocks = (count + threads - 1) / threads;

    auto heap_ctx = construct_heap_ctx(heap_counter_, heap_, capacity_);
    auto keys_ptr = static_cast<const Key*>(keys.data_ptr());

    insert_kernel<Key, Hash, Eq>
            <<<blocks, threads>>>(backend_, keys_ptr, heap_ctx, count);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
}

template <typename Key, typename Hash, typename Eq, typename blob_t>
__global__ void insert_kernel(stdgpu::unordered_map<Key, int, Hash, Eq> map,
                              const Key* keys,
                              HeapContext heap_ctx,
                              ValueContext<blob_t> value_ctx,
                              int count) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    Key key = keys[tid];

    // First apply 'try insert' with a dummy index
    auto res = map.emplace(key, 0);

    // If success, change the iterator and provide the actual index
    if (res.second) {
        int top = atomicAdd(heap_ctx.heap_counter, 1);
        if (top >= heap_ctx.capacity) {
            // Out of capacity: roll back instead of reading/writing out of
            // the heap and the external values.
            atomicSub(heap_ctx.heap_counter, 1);
            map.erase(key);
            return;
        }
        int idx = heap_ctx.heap[top];

        // Copy/reset non-templated value in buffer
        for (int j = 0; j < value_ctx.n_values; ++j) {
            const int64_t blob_size = value_ctx.value_blob_sizes[j];

            blob_t* dst_ptr =
                    value_ctx.external_value_ptrs[j] + blob_size * idx;
            blob_t* src_ptr = value_ctx.value_ptrs[j] + blob_size * tid;
            for (int b = 0; b < blob_size; ++b) {
                dst_ptr[b] = src_ptr[b];
            }
        }

        // Update from the dummy index
        res.first->second = idx;
    }
}

template <typename Key, typename Hash, typename Eq>
void HashMapGPUImpl<Key, Hash, Eq>::insert(
        const at::Tensor& keys,
        const std::unordered_map<std::string, at::Tensor>& values,
        const std::unordered_map<std::string, at::Tensor>& external_values) {
    c10::cuda::CUDAGuard device_guard(device());
    int count = keys.size(0);
    if (count == 0) return;

    int threads = 128;
    int blocks = (count + threads - 1) / threads;

    auto heap_ctx = construct_heap_ctx(heap_counter_, heap_, capacity_);

    auto result = get_max_blob_size(values, external_values);
    int64_t shared_blob_size = result.first;
    std::vector<int64_t> value_blob_sizes = result.second;

    auto keys_ptr = static_cast<const Key*>(keys.data_ptr());
    DISPATCH_DIVISOR_SIZE_TO_BLOB_T(shared_blob_size, [&]() {
        auto value_ctx = construct_value_ctx<blob_t>(values, external_values,
                                                     value_blob_sizes);
        insert_kernel<Key, Hash, Eq, blob_t>
                <<<blocks, threads>>>(backend_, keys_ptr,   // input
                                      heap_ctx, value_ctx,  // output
                                      count);
        C10_CUDA_CHECK(cudaDeviceSynchronize());

        destruct_value_ctx<blob_t>(value_ctx);
    });
}

// Erase
template <typename Key, typename Hash, typename Eq>
__global__ void erase_kernel(stdgpu::unordered_map<Key, int, Hash, Eq> map,
                             const Key* keys,
                             HeapContext ctx,
                             int count) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    Key key = keys[tid];
    auto iter = map.find(key);
    bool flag = (iter != map.end());

    if (flag) {  // found
        // Read the value BEFORE erasing: the iterator is invalid afterwards.
        const int val = iter->second;
        flag = map.erase(key);
        if (flag) {  // success (could fail if duplicates are erased
                     // simultaneously); only then recycle the slot
            int top = atomicSub(ctx.heap_counter, 1);
            ctx.heap[top - 1] = val;
        }
    }
}

template <typename Key, typename Hash, typename Eq>
void HashMapGPUImpl<Key, Hash, Eq>::erase(const at::Tensor& keys) {
    c10::cuda::CUDAGuard device_guard(device());
    int count = keys.size(0);
    if (count == 0) return;

    int threads = 128;
    int blocks = (count + threads - 1) / threads;

    auto ctx = construct_heap_ctx(heap_counter_, heap_, capacity_);
    auto keys_ptr = static_cast<const Key*>(keys.data_ptr());

    erase_kernel<Key, Hash, Eq>
            <<<blocks, threads>>>(backend_, keys_ptr, ctx, count);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
}

// Clear
template <typename Key, typename Hash, typename Eq>
void HashMapGPUImpl<Key, Hash, Eq>::clear() {
    c10::cuda::CUDAGuard device_guard(device());
    backend_.clear();
    reset_heap();
}

// Enumerate
template <typename Key>
struct IndexExtractor {
    // stdgpu's value_type is stdgpu::pair<const Key, int> (formerly
    // thrust::pair), so accept any pair-like type.
    template <typename Pair>
    __host__ __device__ int64_t operator()(const Pair& x) const {
        return int64_t(x.second);
    }
};

template <typename Key>
struct KeyExtractor {
    template <typename Pair>
    __host__ __device__ Key operator()(const Pair& x) const {
        return x.first;
    }
};

template <typename Key, typename Hash, typename Eq>
std::pair<at::Tensor, at::Tensor> HashMapGPUImpl<Key, Hash, Eq>::items() {
    c10::cuda::CUDAGuard device_guard(device());
    int64_t n = backend_.size();
    if (n == 0) {
        auto key_option = at::TensorOptions()
                                  .dtype(torch::kInt32)
                                  .device(heap_counter_.device());
        auto index_option = at::TensorOptions()
                                    .dtype(torch::kInt64)
                                    .device(heap_counter_.device());
        return std::make_pair(at::zeros({0, (int64_t)key_dim_}, key_option),
                              at::zeros({0}, index_option));
    }

    std::vector<int64_t> key_shape{n, (int64_t)key_dim_};

    auto range = backend_.device_range();
    auto key_option = at::TensorOptions()
                              .dtype(torch::kInt32)
                              .device(heap_counter_.device());
    at::Tensor active_keys = at::zeros(key_shape, key_option);

    auto index_option = at::TensorOptions()
                                .dtype(torch::kInt64)
                                .device(heap_counter_.device());
    at::Tensor active_indices = at::zeros({n}, index_option);

    thrust::transform(range.begin(), range.end(),
                      static_cast<Key*>(active_keys.data_ptr()),
                      KeyExtractor<Key>());
    thrust::transform(range.begin(), range.end(),
                      static_cast<int64_t*>(active_indices.data_ptr()),
                      IndexExtractor<Key>());

    return std::make_pair(active_keys, active_indices);
}

template <typename Key, typename Hash, typename Eq>
__global__ void load_states_kernel(
        stdgpu::unordered_map<Key, int, Hash, Eq> map,
        const Key* keys,
        int64_t* indices,
        int count) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    Key key = keys[tid];
    int index = indices[tid];
    auto res = map.emplace(key, index);
    if (!res.second) {
        printf("Error loading, should never reach here!\n");
    }
}

template <typename Key, typename Hash, typename Eq>
void HashMapGPUImpl<Key, Hash, Eq>::load_states(
        const std::unordered_map<std::string, at::Tensor>& states) {
    using namespace torch::indexing;
    c10::cuda::CUDAGuard device_guard(device());

    auto active_keys = states.at("active_keys")
                               .to(heap_.device(), torch::kInt32)
                               .contiguous();
    auto active_indices = states.at("active_indices")
                                  .to(heap_.device(), torch::kInt64)
                                  .contiguous();
    auto heap = states.at("heap");

    // Drop whatever the map currently holds: the states fully replace it.
    backend_.clear();

    // Load heap info
    int count = active_keys.size(0);
    TORCH_CHECK(count <= capacity_, "Cannot load ", count,
                " active keys into a hash map of capacity ", capacity_);
    heap_counter_[0] = count;
    heap_.index_put_({None}, heap.to(heap_.device()));

    if (count == 0) return;

    // Load key-index map into the unordered map
    int threads = 128;
    int blocks = (count + threads - 1) / threads;

    auto keys_ptr = static_cast<const Key*>(active_keys.data_ptr());
    auto indices_ptr = active_indices.data_ptr<int64_t>();

    load_states_kernel<Key, Hash, Eq>
            <<<blocks, threads>>>(backend_, keys_ptr, indices_ptr, count);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
}
