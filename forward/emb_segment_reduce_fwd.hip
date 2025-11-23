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

template <typename T>
__device__ __forceinline__ void atomic_add_custom(T* address, const T val) {
  atomicAdd(address, val);
}

// Warp-level reduction helper to minimize synchronizations in block reduction
__device__ __forceinline__ float warp_reduce_sum(float val, int width) {
#pragma unroll
  for (int offset = width >> 1; offset > 0; offset >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
    val += __shfl_down(val, offset, width);
#else
    val += __shfl_down_sync(0xffffffff, val, offset, width);
#endif
  }
  return val;
}

// Optimized kernel: LDS tiling reduction for SUM/MEAN (no global atomics),
// vectorized I/O, arithmetic progression for indices, and bounded accesses.
template <typename scalar_t, typename offset_t, ReduceMode mode,
          bool USE_WEIGHT, int PACK_SIZE>
__global__ __launch_bounds__(256, 2) void segment_reduce_forward_kernel(
    const scalar_t* __restrict__ unique_emb,
    const scalar_t* __restrict__ weight,
    const int64_t* __restrict__ reverse_indices,
    const offset_t* __restrict__ offsets, scalar_t* output, int64_t B,
    int64_t N, int64_t S, int64_t D) {
  using AP = Packer<scalar_t, PACK_SIZE>;

  extern __shared__ __align__(sizeof(scalar_t)) unsigned char shared_raw[];
  scalar_t* __restrict__ smem = reinterpret_cast<scalar_t*>(shared_raw);

  // Shared memory budget (64KB per CU). We'll tile across D to fit.
  constexpr size_t LDS_LIMIT_BYTES = 64u * 1024u;
  const int warp = warpSize; // 64 on AMD
  const int waves = blockDim.x / warp;
  const int lane = threadIdx.x & (warp - 1);
  const int wave_id = threadIdx.x / warp;

  // Use 32-bit for D-local arithmetic to reduce 64-bit SALU pressure
  const int D32 = static_cast<int>(D);

  // Precompute stride increments to reduce div/mod inside the loop
  const int64_t stride_items = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(PACK_SIZE);
  const int64_t delta_q = (D32 > 0) ? (stride_items / D32) : 0;
  const int delta_dp = (D32 > 0) ? static_cast<int>(stride_items % D32) : 0;

  // Initial dp/q per thread
  int64_t q0 = ((int64_t)threadIdx.x * (int64_t)PACK_SIZE) / D32;
  int dp0 = ((int)threadIdx.x * (int)PACK_SIZE) % D32;

  // Adaptive chunk to improve ILP while keeping register usage reasonable
  constexpr int kChunk = (PACK_SIZE == 4 ? 2 : (PACK_SIZE == 2 ? 4 : 8));

  // LDS row-stride padding to reduce bank conflicts: use stride = blockDim.x + 1
  const int lds_row_stride = blockDim.x + 1;

  for (int s = blockIdx.x; s < S - 1; s += gridDim.x) {
    offset_t start = offsets[s];
    offset_t end = offsets[s + 1];
    int64_t length = end - start;
    int64_t total_size = length * D32;

    if constexpr (mode == ReduceMode::TILE) {
      // TILE mode: direct scaled write per idx, vectorized
      int64_t q = q0;
      int dp = dp0;

      typename AP::type a_vec_prefetch;
      bool has_prefetch = false;

      for (int64_t i_base = threadIdx.x; i_base * PACK_SIZE < total_size; i_base += blockDim.x * kChunk) {
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          int64_t it = i_base + c * blockDim.x;
          if (!(it * PACK_SIZE < total_size)) break;
          int64_t idx = start + q;
          int64_t raw_idx = reverse_indices[idx];
          scalar_t w = scalar_t(1);
          if constexpr (USE_WEIGHT) { w = weight[idx]; }

          typename AP::type a_vec;
          if (!has_prefetch) {
            const size_t row_off = static_cast<size_t>(raw_idx) * static_cast<size_t>(D32) + static_cast<size_t>(dp);
            AP::load(unique_emb + row_off, a_vec);
          } else {
            a_vec = a_vec_prefetch;
            has_prefetch = false;
          }

          // next prefetch if the next iteration remains in bounds
          int next_dp = dp + delta_dp;
          int64_t next_q  = q + delta_q + ((next_dp >= D32) ? 1 : 0);
          next_dp = (next_dp >= D32) ? (next_dp - D32) : next_dp;
          int64_t next_it = it + blockDim.x;
          if (next_it * PACK_SIZE < total_size) {
            int64_t next_idx = start + next_q;
            int64_t next_raw = reverse_indices[next_idx];
            const size_t next_off = static_cast<size_t>(next_raw) * static_cast<size_t>(D32) + static_cast<size_t>(next_dp);
            AP::load(unique_emb + next_off, a_vec_prefetch);
            has_prefetch = true;
          }

          typename AP::type b_vec;
#pragma unroll
          for (int j = 0; j < PACK_SIZE; j++) {
            auto a_val = AP::get_element(a_vec, j);
            AP::set_element(b_vec, j, a_val * w);
          }
          const size_t out_off = static_cast<size_t>(idx) * static_cast<size_t>(D32) + static_cast<size_t>(dp);
          AP::store(output + out_off, b_vec);

          dp += delta_dp;
          q += delta_q;
          if (dp >= D32) { dp -= D32; ++q; }
        }
      }
    } else {
      // SUM/MEAN: process D in tiles to keep LDS under 64KB
      scalar_t inv_len = scalar_t(1);
      if constexpr (mode == ReduceMode::MEAN) {
        inv_len = length > 0 ? (scalar_t(1) / scalar_t(length)) : scalar_t(0);
      }

      // Occupancy-aware LDS tiling: target ~24KB per block to allow more resident workgroups
      const int max_cols_limit = static_cast<int>(LDS_LIMIT_BYTES / sizeof(scalar_t) / lds_row_stride);
      int max_cols_target = static_cast<int>((24u * 1024u) / sizeof(scalar_t) / lds_row_stride);
      if (max_cols_target < 1) max_cols_target = 1;
      int max_cols = max_cols_target;
      if (max_cols > max_cols_limit) max_cols = max_cols_limit;

      for (int d_base = 0; d_base < D32; d_base += max_cols) {
        int this_cols = max_cols;
        if (d_base + this_cols > D32) this_cols = D32 - d_base;
        if (this_cols <= 0) break;

        // Initialize LDS tile: layout [col][row_stride], padding to reduce bank conflicts
        for (int idx = threadIdx.x; idx < this_cols * lds_row_stride; idx += blockDim.x) {
          smem[idx] = scalar_t(0);
        }
        __syncthreads();

        // Reset per-thread q/dp for this tile
        int64_t q = q0;
        int dp = dp0;

        typename AP::type a_vec_prefetch;
        bool has_prefetch = false;

        // Iterate global order but only accumulate indices in [d_base, d_base+this_cols)
        for (int64_t i_base = threadIdx.x; i_base * PACK_SIZE < total_size; i_base += blockDim.x * kChunk) {
#pragma unroll
          for (int c = 0; c < kChunk; ++c) {
            int64_t it = i_base + c * blockDim.x;
            if (!(it * PACK_SIZE < total_size)) break;

            int64_t idx = start + q;
            int64_t raw_idx = reverse_indices[idx];
            scalar_t w = scalar_t(1);
            if constexpr (USE_WEIGHT) { w = weight[idx]; }
            if constexpr (mode == ReduceMode::MEAN) { w = w * inv_len; }

            typename AP::type a_vec;
            if (!has_prefetch) {
              const size_t row_off = static_cast<size_t>(raw_idx) * static_cast<size_t>(D32) + static_cast<size_t>(dp);
              AP::load(unique_emb + row_off, a_vec);
            } else {
              a_vec = a_vec_prefetch;
              has_prefetch = false;
            }

            // Prefetch next if available
            int next_dp = dp + delta_dp;
            int64_t next_q  = q + delta_q + ((next_dp >= D32) ? 1 : 0);
            next_dp = (next_dp >= D32) ? (next_dp - D32) : next_dp;
            int64_t next_it = it + blockDim.x;
            if (next_it * PACK_SIZE < total_size) {
              int64_t next_idx = start + next_q;
              int64_t next_raw = reverse_indices[next_idx];
              const size_t next_off = static_cast<size_t>(next_raw) * static_cast<size_t>(D32) + static_cast<size_t>(next_dp);
              AP::load(unique_emb + next_off, a_vec_prefetch);
              has_prefetch = true;
            }

#pragma unroll
            for (int j = 0; j < PACK_SIZE; j++) {
              int gcol = dp + j;
              auto a_val = AP::get_element(a_vec, j);
              auto res = a_val * w;
              if (gcol >= d_base && gcol < d_base + this_cols) {
                int lcol = gcol - d_base;
                smem[lcol * lds_row_stride + threadIdx.x] += res;
              }
            }

            dp += delta_dp;
            q += delta_q;
            if (dp >= D32) { dp -= D32; ++q; }
          }
        }

        __syncthreads();
        // Reduce across threads for each column in tile using wave-level reduction
        for (int lc = 0; lc < this_cols; ++lc) {
          scalar_t* row = smem + lc * lds_row_stride;

          // Stage 1: per-wavefront reduction, write lane0 of each wave to row[wave_id]
          scalar_t val = row[threadIdx.x];
          val = warp_reduce_sum(val, warp);
          if (lane == 0) {
            row[wave_id] = val;
          }
          __syncthreads();

          // Stage 2: first warp reduces across waves using shuffles
          if (threadIdx.x < warp) {
            scalar_t v2 = (lane < waves) ? row[lane] : scalar_t(0);
            v2 = warp_reduce_sum(v2, warp);
            if (lane == 0) {
              output[s * D32 + (d_base + lc)] = v2;
            }
          }
          __syncthreads();
        }
      }
    }
  }
}

#define FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, use_weight, vec_size) \
  segment_reduce_forward_kernel<scalar_t, offset_t, mode, use_weight,         \
                                vec_size>                                     \
      <<<block_num, block_size, shared_memory_size,                           \
         stream>>>(                                 \
          unique_emb, weight, reverse_indices, offsets, output, B, N, S, D);

template <typename scalar_t, typename offset_t, ReduceMode mode>
void segment_reduce_forward_kernel_launcher(
    const scalar_t* unique_emb, const scalar_t* weight, bool use_weight,
    const int64_t* reverse_indices, const offset_t* offsets, scalar_t* output,
    int64_t B, int64_t N, int64_t S, int64_t D, const hipStream_t& stream) {
  int64_t block_size = 256;
  // Heuristic occupancy-aware blocks for MI308
  int64_t block_num = std::min<int64_t>(S, 80 * 32);

  // Define dynamic shared memory size per launch.
  size_t shared_memory_size = 0;
  if (mode != ReduceMode::TILE) {
    // LDS stride includes +1 padding to mitigate bank conflicts
    size_t lds_row_stride = static_cast<size_t>(block_size + 1);
    size_t max_cols_limit = (64u * 1024u) / sizeof(scalar_t) / lds_row_stride;
    size_t target_cols = (24u * 1024u) / sizeof(scalar_t) / lds_row_stride; // target ~24KB per block
    if (target_cols < 1) target_cols = 1;
    size_t cols = std::min(static_cast<size_t>(D), std::min(target_cols, max_cols_limit));
    shared_memory_size = cols * lds_row_stride * sizeof(scalar_t);
  }

    // latency measurement
  double kernel_time = 0;
  // Create events to measure the execution time of the kernels.
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));

  const constexpr unsigned int iterations = 1;
  HIP_CHECK(hipStreamSynchronize(stream));
  for(unsigned int i = 0; i < iterations; ++i)
  {

    float kernel_ms{};

    // Record the start event.
    HIP_CHECK(hipEventRecord(start, stream));

  if (D % 4 == 0) {
    if (use_weight) {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, true, 4)
    } else {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, false, 4)
    }
  } else if (D % 2 == 0) {
    if (use_weight) {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, true, 2)
    } else {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, false, 2)
    }
  } else {
    if (use_weight) {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, true, 1)
    } else {
      FORWARD_LAUNCH_KERNEL(scalar_t, offset_t, mode, false, 1)
    }
  }


  HIP_CHECK(hipEventRecord(stop, stream)); 
    HIP_CHECK(hipEventSynchronize(stop));

    // Get the execution time of the kernel and add it to the total count.
    HIP_CHECK(hipEventElapsedTime(&kernel_ms, start, stop));
    kernel_time += kernel_ms;

  }

  // Destroy hipEvents.
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  kernel_time /= iterations;

  std::cout << "The mean time needed for each iteration has been " << kernel_time << "ms" << std::endl;



}

template <typename scalar_t, typename offset_t>
void emb_segment_reduce_forward_cpu(const scalar_t* __restrict__ unique_emb,
                                    const scalar_t* __restrict__ weight,
                                    const int64_t* __restrict__ reverse_indices,
                                    const offset_t* __restrict__ offsets,
                                    const int mode,
                                    scalar_t* output, int64_t B,
                                    int64_t N, int64_t S, int64_t D) {
  // gather
  std::vector<std::vector<scalar_t>> emb(B);
  for (int b = 0; b < B; ++b) {
    int idx = reverse_indices[b];
    for (int d = 0; d < D; ++d) {
      emb[b].push_back(unique_emb[idx*D + d]);
    }
  }

  // emb * weight
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < D; ++j) {
      emb[i][j] *= weight[i];
    }
  }

  if (emb.size() < 1) {
    std::cerr << "emb should not be less than 1!" << std::endl;
    return;
  }

  if (mode == static_cast<int>(ReduceMode::TILE)) {
    for (int i = 0; i < B; ++i) {
      for (int j = 0; j < D; ++j) {
        *(output + i * D + j) = emb[i][j];
      }
    } 
  } else {
    int group = S - 1;
    for (int g = 0; g < group; ++g) {
      for (int j = 0; j < D; ++j) {
        scalar_t reduce_sum = 0;
        for (int i = offsets[g]; i < offsets[g+1]; ++i) {
          reduce_sum += emb[i][j];
        }
        if (mode == static_cast<int>(ReduceMode::SUM)) {
          *(output + g * D + j) = reduce_sum;
        } else if (mode == static_cast<int>(ReduceMode::MEAN)) {
          *(output + g * D + j) = reduce_sum / (offsets[g+1] - offsets[g]);
        } else {
          // std::cerr << mode << " is not supported!\n";
          break;
        }
      }
    }
  }
}

int main() {
  // set input/output and indices/offset type
  using scalar_t = float;
  using offset_t = int64_t;

  std::vector<int64_t> unique_emb_size = {3338974, 32};
  std::vector<int64_t> weight_size = {33389730};
  std::vector<int64_t> reverse_indices_size = {33389730};
  std::vector<int64_t> offsets_size = {1025};

  // std::vector<int64_t> unique_emb_size = {3, 32};
  // std::vector<int64_t> weight_size = {3};
  // std::vector<int64_t> reverse_indices_size = {3};
  // std::vector<int64_t> offsets_size = {4};

  int64_t B = reverse_indices_size[0];
  int64_t N = unique_emb_size[0];
  int64_t S = offsets_size[0];
  int64_t D = unique_emb_size[1];

  int64_t unique_emb_bytes = std::accumulate(unique_emb_size.begin(),
                                             unique_emb_size.end(),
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
  scalar_t* h_unique_emb_ptr;
  scalar_t* h_weight_ptr;
  offset_t* h_reverse_indices_ptr;
  offset_t* h_offsets_ptr;
  std::vector<scalar_t> h_unique_emb;
  std::vector<scalar_t> h_weight;
  std::vector<offset_t> h_reverse_indices;
  std::vector<offset_t> h_offset;
  gen_data<scalar_t>(h_unique_emb, unique_emb_bytes / sizeof(scalar_t));
  gen_data<scalar_t>(h_weight, weight_bytes / sizeof(scalar_t));
  gen_data<offset_t>(h_reverse_indices, reverse_indices_bytes / sizeof(offset_t), 0, N - 1);
  gen_offset_data(h_offset, 0, B, S);
  h_unique_emb_ptr = h_unique_emb.data();
  h_weight_ptr = h_weight.data();
  h_reverse_indices_ptr = h_reverse_indices.data();
  h_offsets_ptr = h_offset.data();

  // copy to device
  void* d_unique_emb_ptr;
  void* d_weight_ptr;
  void* d_reverse_indices_ptr;
  void* d_offsets_ptr;
  HIP_CHECK(hipMalloc(&d_unique_emb_ptr, unique_emb_bytes));
  HIP_CHECK(hipMalloc(&d_weight_ptr, weight_bytes));
  HIP_CHECK(hipMalloc(&d_reverse_indices_ptr, reverse_indices_bytes));
  HIP_CHECK(hipMalloc(&d_offsets_ptr, offsets_bytes));
  HIP_CHECK(hipMemcpy(d_unique_emb_ptr, h_unique_emb_ptr, unique_emb_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_weight_ptr, h_weight_ptr, weight_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_reverse_indices_ptr, h_reverse_indices_ptr, reverse_indices_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_offsets_ptr, h_offsets_ptr, offsets_bytes, hipMemcpyHostToDevice));

  bool use_weight = (h_weight_ptr != nullptr && d_weight_ptr != nullptr);
  void* d_weight_data_ptr;
  if (!use_weight) {
    HIP_CHECK(hipMalloc(&d_weight_data_ptr, 1 * sizeof(scalar_t)));
    HIP_CHECK(hipMemset(d_weight_data_ptr, 1 * sizeof(scalar_t), 1));
  } else {
    d_weight_data_ptr = d_weight_ptr;
  }

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  void* d_output_ptr;
  int64_t output_bytes;

  // mode can be set to "sum", "mean", "tile"
  // ReduceMode mode = ReduceMode::TILE;
  for (int loop = 0; loop < 1; ++loop) {
    for (int mode = 0; mode < 3; ++mode) {
      if (mode == static_cast<int>(ReduceMode::SUM)) {
        output_bytes = (S - 1) * D * sizeof(scalar_t);
        HIP_CHECK(hipMalloc(&d_output_ptr, output_bytes));
        HIP_CHECK(hipMemset(d_output_ptr, 0, output_bytes));
        segment_reduce_forward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::SUM>(
            (scalar_t*)d_unique_emb_ptr,
            (scalar_t*)d_weight_data_ptr, use_weight,
            (int64_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr, (scalar_t*)d_output_ptr,
            B, N, S, D, stream);
      } else if (mode == static_cast<int>(ReduceMode::MEAN)) {
        output_bytes = (S - 1) * D * sizeof(scalar_t);
        HIP_CHECK(hipMalloc(&d_output_ptr, output_bytes));
        HIP_CHECK(hipMemset(d_output_ptr, 0, output_bytes));
        segment_reduce_forward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::MEAN>(
            (scalar_t*)d_unique_emb_ptr,
            (scalar_t*)d_weight_data_ptr, use_weight,
            (int64_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr, (scalar_t*)d_output_ptr,
            B, N, S, D, stream);
      } else if (mode == static_cast<int>(ReduceMode::TILE)) {
        output_bytes = B * D * sizeof(scalar_t);
        HIP_CHECK(hipMalloc(&d_output_ptr, output_bytes));
        HIP_CHECK(hipMemset(d_output_ptr, 0, output_bytes));
        segment_reduce_forward_kernel_launcher<scalar_t, offset_t,
                                                ReduceMode::TILE>(
            (scalar_t*)d_unique_emb_ptr,
            (scalar_t*)d_weight_data_ptr, use_weight,
            (int64_t*)d_reverse_indices_ptr,
            (offset_t*)d_offsets_ptr, (scalar_t*)d_output_ptr,
            B, N, S, D, stream);
      }
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipDeviceSynchronize());

      // copy output back to host
      scalar_t* h_output_ptr = (scalar_t*)malloc(output_bytes);
      HIP_CHECK(hipMemcpy(h_output_ptr, d_output_ptr, output_bytes, hipMemcpyDeviceToHost));


      // call cpu
      scalar_t* h_output_refer_ptr = (scalar_t*)malloc(output_bytes);
      emb_segment_reduce_forward_cpu<scalar_t, offset_t>(
                                      h_unique_emb_ptr, h_weight_ptr, h_reverse_indices_ptr,
                                      h_offsets_ptr, mode,
                                      h_output_refer_ptr, B, N, S, D);

      // check result
      bool is_pass = true;
      for (int i = 0; i < output_bytes / sizeof(scalar_t); ++i) {
        if (!almost_equal(h_output_ptr[i], h_output_refer_ptr[i], 1e-3)) {
          std::cerr << "The " << i << "th element is not equal!\n";
          std::cout << "CPU: " << h_output_refer_ptr[i] << ", GPU: "
                    << h_output_ptr[i] << std::endl;
          is_pass = false;
          break;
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

      free(h_output_ptr);
      free(h_output_refer_ptr);
      HIP_CHECK(hipFree(d_output_ptr));
    }
  }

  // free resource
  HIP_CHECK(hipFree(d_unique_emb_ptr));
  HIP_CHECK(hipFree(d_weight_ptr));
  HIP_CHECK(hipFree(d_reverse_indices_ptr));
  HIP_CHECK(hipFree(d_offsets_ptr));
  if (!use_weight) HIP_CHECK(hipFree(d_weight_data_ptr));
}
