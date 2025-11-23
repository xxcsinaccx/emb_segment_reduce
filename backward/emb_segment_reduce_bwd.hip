#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>

#include <hip/hip_runtime.h>

enum class ReduceMode { SUM, MEAN, TILE };

#define HIP_CHECK(expr)                                            \
    do {                                                           \
        hipError_t err = expr;                                     \
        if (err != hipSuccess) {                                   \
            std::cerr << "HIP error at " << __FILE__ << ": "       \
                      << __LINE__ << ": "                          \
                      << hipGetErrorString(err) << std::endl;      \
            std::exit(EXIT_FAILURE);                               \
        }                                                          \
    } while(0)

template<typename T>
void gen_data(std::vector<T>& out_values,
              const int& num=10,
              const int& min = 100,
              const int& max = 1000,
              const float& scale = 10.f) {
  std::random_device rd;
  std::mt19937 gen(rd());
  if constexpr (std::is_same<T, float>::value) {
    std::uniform_real_distribution<float> dist(0.f, 1.f);
    for (int i = 0; i < num; ++i) {
      float r = dist(gen);
      out_values.push_back(r * scale);
    }
  }
  else if constexpr (std::is_same<T, int>::value ||
                     std::is_same<T, int32_t>::value ||
                     std::is_same<T, int64_t>::value) {
    std::uniform_int_distribution<int> dist(min, max);
    for (int i = 0; i < num; ++i) {
      float r = dist(gen);
      out_values.push_back(r);
    }
  } else {
    std::cerr << "Currently type is not supported!" << std::endl;
  }
}

void gen_offset_data(std::vector<int64_t>& out_values,
                     const int start = 0,
                     const int end = 100,
                     const int num = 10) {
  int interval = (end - start) / (num - 1);
  int inter_end = start;
  for (int i = 0; i < num; ++i) {
    if (inter_end < end && i != num - 1) {
      out_values.push_back(inter_end);
    } else {
      out_values.push_back(end);
    }
    inter_end = out_values[i] + interval;
  }
}

bool almost_equal(float a, float b, float eps = 1.5e-5f) {
    return std::fabs(a - b) < eps ||
           std::fabs(a - b) <= eps * std::max(std::fabs(a), std::fabs(b));
}

template <typename T, int pack_size>
struct Packer {
  using type = T;
  static constexpr int vec_size = 1;

  __device__ static void load(const T* ptr, T& val) { val = *ptr; }
  __device__ static void store(T* ptr, const T& val) { *ptr = val; }

  __device__ static T get_element(const T& v, int idx) { return v; }
  __device__ static void set_element(T& v, int idx, T val) { v = val; }
};
#define PACKER_TEMPLATE(C_TYPE, CUDA_VEC_TYPE, PACK_SIZE)                   \
  template <>                                                               \
  struct Packer<C_TYPE, PACK_SIZE> {                                        \
    using type = CUDA_VEC_TYPE;                                             \
    static constexpr int vec_size = PACK_SIZE;                              \
                                                                            \
    __device__ static void load(const C_TYPE* ptr, CUDA_VEC_TYPE& v) {      \
      v = *(const CUDA_VEC_TYPE*)ptr;                                       \
    }                                                                       \
                                                                            \
    __device__ static void store(C_TYPE* ptr, const CUDA_VEC_TYPE& v) {     \
      *(CUDA_VEC_TYPE*)ptr = v;                                             \
    }                                                                       \
                                                                            \
    __device__ static C_TYPE get_element(const CUDA_VEC_TYPE& v, int idx) { \
      return (&v.x)[idx];                                                   \
    }                                                                       \
                                                                            \
    __device__ static void set_element(CUDA_VEC_TYPE& v, int idx,           \
                                       C_TYPE val) {                        \
      (&v.x)[idx] = val;                                                    \
    }                                                                       \
  };

PACKER_TEMPLATE(float, float4, 4)
PACKER_TEMPLATE(float, float2, 2)
PACKER_TEMPLATE(int, int2, 2)
PACKER_TEMPLATE(int, int4, 4)
PACKER_TEMPLATE(int64_t, longlong2, 2)
#undef PACKER_TEMPLATE

__inline__ int get_sm_count() {
  int device;
  HIP_CHECK(hipGetDevice(&device));
  int sm_count;
  HIP_CHECK(hipDeviceGetAttribute(&sm_count, hipDeviceAttributeMultiprocessorCount, device));
  return sm_count;
}

template <typename T>
__device__ __forceinline__ void atomic_add_custom(T* address, const T val) {
  atomicAdd(address, val);
}

template <typename scalar_t, typename offset_t, ReduceMode mode,
          bool USE_WEIGHT, int PACK_SIZE>
__global__ void segment_reduce_backward_kernel(
    const scalar_t* __restrict__ grad_output,
    const scalar_t* __restrict__ weight,
    const int64_t* __restrict__ reverse_indices,
    const offset_t* __restrict__ offsets, scalar_t* grad_unique_emb, int64_t B,
    int64_t N, int64_t S, int64_t D) {
  using AP = Packer<scalar_t, PACK_SIZE>;

  constexpr int COARSEN = 2;

  // Power-of-two fast path for D
  const bool is_pow2_D = (D & (D - 1)) == 0;
  int log2D = 0;
  if (is_pow2_D) {
    unsigned int Du = static_cast<unsigned int>(D);
    log2D = 31 - __clz(Du);
  }

  for (int64_t s = blockIdx.x; s < S - 1; s += gridDim.x) {
    offset_t start = offsets[s];
    offset_t end = offsets[s + 1];
    int64_t length = end - start;

    if constexpr (mode == ReduceMode::TILE) {
      int64_t total_elems = (end - start) * D;
      int64_t total_packs = (total_elems + PACK_SIZE - 1) / PACK_SIZE;
      for (int64_t ii = threadIdx.x; ii < total_packs; ii += blockDim.x * COARSEN) {
        #pragma unroll
        for (int c = 0; c < COARSEN; ++c) {
          int64_t i = ii + c * blockDim.x;
          int64_t elem_off = i * PACK_SIZE;
          if (elem_off >= total_elems) break;

          int64_t idx, dp;
          if (is_pow2_D) {
            idx = start + (elem_off >> log2D);
            dp  = (elem_off & (static_cast<int64_t>(D) - 1));
          } else {
            idx = start + (elem_off / D);
            dp  = (elem_off % D);
          }

          int64_t raw_idx = reverse_indices[idx];
          typename AP::type g_vec;
          // Packed load with implicit alignment; tail checked in store
          AP::load(grad_output + idx * D + dp, g_vec);

          scalar_t w_base = static_cast<scalar_t>(1);
          if constexpr (USE_WEIGHT) { w_base = weight[idx]; }

          int64_t base = raw_idx * D;
          #pragma unroll
          for (int j = 0; j < PACK_SIZE; ++j) {
            int dpt = static_cast<int>(dp + j);
            if (dpt < D) {
              scalar_t addv = AP::get_element(g_vec, j) * w_base;
              atomic_add_custom<scalar_t>(&grad_unique_emb[base + dpt], addv);
            }
          }
        }
      }
    } else {
      // SUM/MEAN: grad_output[s*D + d] identical across rows in the segment
      scalar_t inv_len = static_cast<scalar_t>(1);
      if constexpr (mode == ReduceMode::MEAN) {
        inv_len = static_cast<scalar_t>(1) / static_cast<scalar_t>(length);
      }

      for (int64_t dp = threadIdx.x * PACK_SIZE; dp < D; dp += blockDim.x * PACK_SIZE) {
        typename AP::type g_vec;
        AP::load(grad_output + s * D + dp, g_vec);

        int64_t idx_row = start;
        for (; idx_row + 1 < end; idx_row += 2) {
          int64_t raw0 = reverse_indices[idx_row];
          int64_t raw1 = reverse_indices[idx_row + 1];

          scalar_t w0 = static_cast<scalar_t>(1);
          scalar_t w1 = static_cast<scalar_t>(1);
          if constexpr (USE_WEIGHT) {
            w0 = weight[idx_row];
            w1 = weight[idx_row + 1];
          }
          if constexpr (mode == ReduceMode::MEAN) {
            w0 *= inv_len;
            w1 *= inv_len;
          }

          int64_t base0 = raw0 * D;
          int64_t base1 = raw1 * D;
          #pragma unroll
          for (int j = 0; j < PACK_SIZE; ++j) {
            int dpt = static_cast<int>(dp + j);
            if (dpt < D) {
              scalar_t g = AP::get_element(g_vec, j);
              atomic_add_custom<scalar_t>(&grad_unique_emb[base0 + dpt], g * w0);
              atomic_add_custom<scalar_t>(&grad_unique_emb[base1 + dpt], g * w1);
            }
          }
        }
        if (idx_row < end) {
          int64_t raw0 = reverse_indices[idx_row];
          scalar_t w0 = static_cast<scalar_t>(1);
          if constexpr (USE_WEIGHT) { w0 = weight[idx_row]; }
          if constexpr (mode == ReduceMode::MEAN) { w0 *= inv_len; }

          int64_t base0 = raw0 * D;
          #pragma unroll
          for (int j = 0; j < PACK_SIZE; ++j) {
            int dpt = static_cast<int>(dp + j);
            if (dpt < D) {
              scalar_t g = AP::get_element(g_vec, j);
              atomic_add_custom<scalar_t>(&grad_unique_emb[base0 + dpt], g * w0);
            }
          }
        }
      }
    }
  }
}

#define LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, use_weight, vec_size) \
  segment_reduce_backward_kernel<scalar_t, offset_t, mode, use_weight,         \
                                 vec_size>                                     \
      <<<block_num, block_size, shared_memory_size, stream>>>(        \
          grad_output, weight, reverse_indices, offsets, grad_unique_emb, B,   \
          N, S, D);

template <typename scalar_t, typename offset_t, ReduceMode mode>
void segment_reduce_backward_kernel_launcher(
    const scalar_t* grad_output, const scalar_t* weight, bool use_weight,
    const int64_t* reverse_indices, const offset_t* offsets,
    scalar_t* grad_unique_emb, int64_t B, int64_t N, int64_t S, int64_t D,
    const hipStream_t& stream) {
  int64_t block_size = 256;
  int64_t block_num = get_sm_count() * 8;
  block_num = std::min(block_num, S);

  // Explicitly define shared memory size (unused here)
  size_t shared_memory_size = 0;

  // latency measurement
  double kernel_time = 0;
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));

  const constexpr unsigned int iterations = 1;
  HIP_CHECK(hipStreamSynchronize(stream));
  for(unsigned int i = 0; i < iterations; ++i)
  {

    float kernel_ms{};

    HIP_CHECK(hipEventRecord(start, stream));

    if (D % 4 == 0) {
      if (use_weight) {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, true, 4)
      } else {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, false, 4)
      }
    } else if (D % 2 == 0) {
      if (use_weight) {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, true, 2)
      } else {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, false, 2)
      }
    } else {
      if (use_weight) {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, true, 1)
      } else {
        LAUNCH_BACKWARD_KERNEL(scalar_t, offset_t, mode, false, 1)
      }
    }

    HIP_CHECK(hipEventRecord(stop, stream)); 
    HIP_CHECK(hipEventSynchronize(stop));

    HIP_CHECK(hipEventElapsedTime(&kernel_ms, start, stop));
    kernel_time += kernel_ms;
  }

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  kernel_time /= iterations;

  std::cout << "The mean time needed for each iteration has been " << kernel_time << "ms" << std::endl;
}

template <typename scalar_t, typename offset_t>
void emb_segment_reduce_backward_cpu(const scalar_t* __restrict__ grad_output,
                                    const scalar_t* __restrict__ weight,
                                    const int64_t* __restrict__ reverse_indices,
                                    const offset_t* __restrict__ offsets,
                                    const int mode,
                                    scalar_t* grad_unique_emb, int64_t B,
                                    int64_t N, int64_t S, int64_t D) {
  for (int s = 0; s < S - 1; ++s) {
    offset_t start = offsets[s];
    offset_t end = offsets[s + 1];
    for (int row_idx = start; row_idx < end; ++row_idx) {
      int out_idx = reverse_indices[row_idx];
      for (int d = 0; d < D; ++d) {
        scalar_t grad_val;
        if (mode == static_cast<int>(ReduceMode::TILE)) {
          grad_val = grad_output[row_idx * D + d] * weight[row_idx];
        } else {
          if (mode == static_cast<int>(ReduceMode::MEAN)) {
            grad_val = grad_output[s * D + d] * weight[row_idx] / (end - start);
          } else {
            grad_val = grad_output[s * D + d] * weight[row_idx];
          }
        }
        grad_unique_emb[out_idx * D + d] += grad_val;
      }
    }
  }
}

int main() {
  // set input/output and indices/offset type
  using scalar_t = float;
  using offset_t = int64_t;

  // ctx.unique_size passed by forward
  constexpr int unique_size = 3338974;

  std::vector<int64_t> grad_output_tile_size = {33389730, 32};
  std::vector<int64_t> weight_size = {33389730};
  std::vector<int64_t> reverse_indices_size = {33389730};
  std::vector<int64_t> offsets_size = {1025};
  std::vector<int64_t> grad_output_non_tile_size = {offsets_size[0] - 1, 32};
  int64_t B = reverse_indices_size[0];
  int64_t S = offsets_size[0];
  int64_t D = grad_output_tile_size[1];

  int64_t grad_output_tile_bytes = std::accumulate(grad_output_tile_size.begin(),
                                             grad_output_tile_size.end(),
                                             1, std::multiplies<int64_t>())
                                             * sizeof(scalar_t);
  int64_t grad_output_non_tile_bytes = std::accumulate(grad_output_non_tile_size.begin(),
                                             grad_output_non_tile_size.end(),
                                             1, std::multiplies<int64_t>())
                                             * sizeof(scalar_t);    
  int64_t weight_bytes = std::accumulate(weight_size.begin(),
                                         weight_size.end(),
                                         1, std::multiplies<int64_t>())
                                         * sizeof(scalar_t);
  int64_t reverse_indices_bytes = std::accumulate(reverse_indices_size.begin(),
                                                  reverse_indices_size.end(),
                                                  1, std::multiplies<int64_t>())
                                                  * sizeof(offset_t);
  int64_t offsets_bytes = std::accumulate(offsets_size.begin(),
                                          offsets_size.end(),
                                          1, std::multiplies<int64_t>())
                                          * sizeof(offset_t);
  
  // generate data on host
  scalar_t* h_grad_output_tile_ptr;
  scalar_t* h_grad_output_non_tile_ptr;
  scalar_t* h_weight_ptr;
  offset_t* h_reverse_indices_ptr;
  offset_t* h_offsets_ptr;
  std::vector<scalar_t> h_grad_output_tile;
  std::vector<scalar_t> h_grad_output_non_tile;
  std::vector<scalar_t> h_weight;
  std::vector<offset_t> h_reverse_indices;
  std::vector<offset_t> h_offset;
  gen_data<scalar_t>(h_grad_output_tile, grad_output_tile_bytes / sizeof(scalar_t));
  gen_data<scalar_t>(h_grad_output_non_tile, grad_output_non_tile_bytes / sizeof(scalar_t));
  gen_data<scalar_t>(h_weight, weight_bytes / sizeof(scalar_t));
  gen_data<offset_t>(h_reverse_indices, reverse_indices_bytes / sizeof(offset_t), 0, unique_size - 1);
  gen_offset_data(h_offset, 0, B, S);

  h_grad_output_tile_ptr = h_grad_output_tile.data();
  h_grad_output_non_tile_ptr = h_grad_output_non_tile.data();
  h_weight_ptr = h_weight.data();
  h_reverse_indices_ptr = h_reverse_indices.data();
  h_offsets_ptr = h_offset.data();

  // copy to device
  void* d_grad_output_tile_ptr;
  void* d_grad_output_non_tile_ptr;
  void* d_weight_ptr;
  void* d_reverse_indices_ptr;
  void* d_offsets_ptr;
  HIP_CHECK(hipMalloc(&d_grad_output_tile_ptr, grad_output_tile_bytes));
  HIP_CHECK(hipMalloc(&d_grad_output_non_tile_ptr, grad_output_non_tile_bytes));
  HIP_CHECK(hipMalloc(&d_weight_ptr, weight_bytes));
  HIP_CHECK(hipMalloc(&d_reverse_indices_ptr, reverse_indices_bytes));
  HIP_CHECK(hipMalloc(&d_offsets_ptr, offsets_bytes));
  HIP_CHECK(hipMemcpy(d_grad_output_tile_ptr, h_grad_output_tile_ptr, grad_output_tile_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_grad_output_non_tile_ptr, h_grad_output_non_tile_ptr, grad_output_non_tile_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_weight_ptr, h_weight_ptr, weight_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_reverse_indices_ptr, h_reverse_indices_ptr, reverse_indices_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_offsets_ptr, h_offsets_ptr, offsets_bytes, hipMemcpyHostToDevice));

  bool use_weight = (h_weight_ptr != nullptr && d_weight_ptr != nullptr);
  void* d_weight_data_ptr;
  if (!use_weight) {
    HIP_CHECK(hipMalloc(&d_weight_data_ptr, 1 * sizeof(scalar_t)));
    HIP_CHECK(hipMemset(d_weight_data_ptr, 1, 1 * sizeof(scalar_t)));
  } else {
    d_weight_data_ptr = d_weight_ptr;
  }

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* d_grad_unique_emb_ptr;
  int64_t grad_unique_emb_bytes = unique_size * D * sizeof(scalar_t);
  HIP_CHECK(hipMalloc(&d_grad_unique_emb_ptr, grad_unique_emb_bytes));

  // mode can be set to "sum", "mean", "tile"
  for (int loop = 0; loop < 1; ++loop) {
    for (int mode = 0; mode < 3; ++mode) {
      HIP_CHECK(hipMemset(d_grad_unique_emb_ptr, 0, grad_unique_emb_bytes));
      if (mode == static_cast<int>(ReduceMode::SUM)) {
        segment_reduce_backward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::SUM>(
            (scalar_t*)d_grad_output_non_tile_ptr,
            (scalar_t*)d_weight_ptr, use_weight,
            (offset_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr,
            (scalar_t*)d_grad_unique_emb_ptr,
            B, unique_size, S, D, stream);
      } else if (mode == static_cast<int>(ReduceMode::MEAN)) {
        segment_reduce_backward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::MEAN>(
            (scalar_t*)d_grad_output_non_tile_ptr,
            (scalar_t*)d_weight_ptr, use_weight,
            (offset_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr,
            (scalar_t*)d_grad_unique_emb_ptr,
            B, unique_size, S, D, stream);
      } else if (mode == static_cast<int>(ReduceMode::TILE)) {
        segment_reduce_backward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::TILE>(
            (scalar_t*)d_grad_output_tile_ptr,
            (scalar_t*)d_weight_ptr, use_weight,
            (offset_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr,
            (scalar_t*)d_grad_unique_emb_ptr,
            B, unique_size, S, D, stream);
      }
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipDeviceSynchronize());

      // copy output back to host
      scalar_t* h_grad_unique_emb_ptr = (scalar_t*)malloc(grad_unique_emb_bytes);
      HIP_CHECK(hipMemcpy(h_grad_unique_emb_ptr, d_grad_unique_emb_ptr, grad_unique_emb_bytes, hipMemcpyDeviceToHost));

      // call cpu
      scalar_t* h_grad_unique_emb_refer_ptr = (scalar_t*)calloc(grad_unique_emb_bytes / sizeof(scalar_t), sizeof(scalar_t));
      if (mode == static_cast<int>(ReduceMode::TILE)) {
        emb_segment_reduce_backward_cpu<scalar_t, offset_t>(
                                        h_grad_output_tile_ptr, h_weight_ptr, h_reverse_indices_ptr,
                                        h_offsets_ptr, mode,
                                        h_grad_unique_emb_refer_ptr, B, unique_size, S, D);
      } else {
        emb_segment_reduce_backward_cpu<scalar_t, offset_t>(
                                        h_grad_output_non_tile_ptr, h_weight_ptr, h_reverse_indices_ptr,
                                        h_offsets_ptr, mode,
                                        h_grad_unique_emb_refer_ptr, B, unique_size, S, D);
      }

      // check result
      bool is_pass = true;
      int err_count = 0;
      for (int i = 0; i < grad_unique_emb_bytes / sizeof(scalar_t); ++i) {
        if (!almost_equal(h_grad_unique_emb_ptr[i], h_grad_unique_emb_refer_ptr[i])) {
          std::cerr << "The " << i << "th element is not equal!\n";
          std::cout << "CPU: " << h_grad_unique_emb_refer_ptr[i] << ", GPU: "
                    << h_grad_unique_emb_ptr[i] << std::endl;
          is_pass = false;
          err_count += 1;
          if (err_count > 10) break;
        }
      }

      if (mode == 0) {
        std::cout << "Running with mode: SUM\n";
      } else if (mode == 1) {
        std::cout << "Running with mode: MEAN\n";
      } else {
        std::cout << "Running with mode: TILE\n";
      }
      if (is_pass) {
        std::cout << "\n================================================================\n"
                  << "============================ PASSED ============================\n"
                  << "================================================================\n";
      } else {
        std::cout << "\n================================================================\n"
                  << "============================ FAILED ============================\n"
                  << "================================================================\n";

      }

      free(h_grad_unique_emb_ptr);
      free(h_grad_unique_emb_refer_ptr);
    }
  }

  // free resource
  HIP_CHECK(hipFree(d_grad_output_tile_ptr));
  HIP_CHECK(hipFree(d_grad_output_non_tile_ptr));
  HIP_CHECK(hipFree(d_weight_ptr));
  HIP_CHECK(hipFree(d_reverse_indices_ptr));
  HIP_CHECK(hipFree(d_offsets_ptr));
  HIP_CHECK(hipFree(d_grad_unique_emb_ptr));
  if (!use_weight) HIP_CHECK(hipFree(d_weight_data_ptr));
}
