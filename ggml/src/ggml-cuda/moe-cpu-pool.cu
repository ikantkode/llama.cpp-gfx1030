#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml-cuda-moe-cache-hooks.cuh"
#include "moe-cpu-pool.h"
#include "moe-cpu-pool-kernels.h"
#include "moe-expert-cache.h"
#include "quantize-types.cuh"

#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && \
    (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
static_assert(MOE_CPU_POOL_COMPILED_AVX2 == 1,
              "moe-cpu-pool.cu host pass must compile AVX2+FMA on x86-64 (check vendors/hip.h __CUDA_ARCH__ leakage)");
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32) && defined(GGML_USE_HIP)
void ggml_cuda_win32_flush_active_comm(int kind);
#endif

// Verify wire-format parity between moe-cpu-pool-kernels.h and ggml-common.h.
static_assert(sizeof(moe_cpu_block_q8_0)  == sizeof(block_q8_0),  "block_q8_0 size mismatch");
static_assert(sizeof(moe_cpu_block_q8_1)  == sizeof(block_q8_1),  "block_q8_1 size mismatch");
static_assert(sizeof(moe_cpu_block_q4_K)  == sizeof(block_q4_K),  "block_q4_K size mismatch");
static_assert(sizeof(moe_cpu_block_q6_K)  == sizeof(block_q6_K),  "block_q6_K size mismatch");
static_assert(sizeof(moe_cpu_block_iq3_s) == sizeof(block_iq3_s), "block_iq3_s size mismatch");
static_assert(sizeof(moe_cpu_block_iq2_s) == sizeof(block_iq2_s), "block_iq2_s size mismatch");
static_assert(MOE_CPU_POOL_Q8_1_BYTES     == sizeof(block_q8_1),  "MOE_CPU_POOL_Q8_1_BYTES mismatch");
static_assert(MOE_CPU_POOL_QK8_1          == QK8_1,               "MOE_CPU_POOL_QK8_1 mismatch");

// =================================================================================================
// Per-Device < 64 KiB Mapped Doorbell Control Page (cudaHostAllocMapped | cudaHostAllocPortable)
// =================================================================================================

struct alignas(32) moe_cpu_doorbell_job {
    int32_t  expert_id;
    int32_t  gate_expert_id;  // >= 0 for fused GLU, -1 for non-GLU
    uint32_t token_idx;
    uint32_t channel_dst;
    uint32_t x_byte_off;
    uint32_t out_float_off;
    uint32_t _pad[2];
};
static_assert(sizeof(moe_cpu_doorbell_job) == 32, "moe_cpu_doorbell_job must be 32 bytes");

struct alignas(64) moe_cpu_doorbell_page {
    // Cache line 0 (64 B): GPU-written -> Host-read doorbell request header
    uint32_t req_seq;
    uint32_t gpu_seq;
    uint32_t op_id;
    uint32_t n_jobs;
    uint32_t x_bytes;
    uint32_t out_floats;
    uint32_t n_tok;
    uint32_t dev_id;
    uint32_t _pad0[8];

    // Cache line 1 (64 B): Host/GPU completion, abort & fail-closed fault header
    uint32_t done_seq;
    uint32_t abort_flag;
    uint32_t failed_flag;
    uint32_t status;
    uint32_t gpu_timeouts;
    uint32_t gpu_overflows;
    uint32_t _pad1[10];

    // Job descriptors (512 B)
    moe_cpu_doorbell_job jobs[MOE_CPU_POOL_MAX_JOBS];

    // Packed Q8_1 activations (24 KiB) + F32 CPU outputs (32 KiB)
    uint8_t x_buf[MOE_CPU_POOL_X_BUF_BYTES];
    float   out_buf[MOE_CPU_POOL_OUT_BUF_FLOATS];
};

static_assert(sizeof(moe_cpu_doorbell_page) == 57984u, "unexpected doorbell page size");
static_assert(sizeof(moe_cpu_doorbell_page) < 65536u,  "doorbell page must stay strictly < 64 KiB");

// =================================================================================================
// Device Kernels: 1-Block Publish & 1-Block Wait-and-Accumulate (HIP-Graph Capturable)
// =================================================================================================

static __device__ __forceinline__ uint32_t moe_cpu_dev_load_acquire_sys(uint32_t * ptr) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return atomicAdd(ptr, 0u);
#endif
}

static __device__ __forceinline__ void moe_cpu_dev_store_release_sys(uint32_t * ptr, uint32_t val) {
#if defined(GGML_USE_HIP)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    atomicExch(ptr, val);
#endif
}

static __device__ __forceinline__ int32_t moe_cpu_dev_id_raw_expert(int32_t v) {
    if (v < 0) {
        return -1;
    }
    return (v & MOE_CPU_ID_POOL_BIT) != 0 ? (v & MOE_CPU_ID_RAW_MASK) : v;
}

// 1-block publish kernel (256 threads): compacts active CPU-miss slots from up_cpu_ids (and optional
// gate_cpu_ids for #629 fused mmvq_glu), deduplicates and copies needed Q8_1 rows into mapped x_buf,
// issues __threadfence_system(), and bumps gpu_seq + req_seq with system-scope release semantics.
// When 0 CPU misses are active in this pass, sets page->n_jobs = 0 and skips req_seq bump (zero wake).
// Fail-closed: if abort_flag/failed_flag is set, the prior host request is still busy, fused up/gate
// raw ids disagree, or active CPU jobs exceed doorbell capacity, sets failed_flag = 1 without
// overwriting an in-flight doorbell page or silently dropping delegated slots.
__launch_bounds__(256, 1)
static __global__ void moe_cpu_pool_publish_kernel(
        moe_cpu_doorbell_page * __restrict__ page,
        const uint32_t                       op_id,
        const uint32_t                       is_glu_flag,
        const int32_t * __restrict__         up_cpu_ids,
        const int32_t * __restrict__         gate_cpu_ids,
        const uint8_t * __restrict__         src1_q8_1,
        const uint32_t                       n_used,
        const uint32_t                       n_tok,
        const uint32_t                       nchannels_y,
        const uint32_t                       stride_channel_y_bytes,
        const uint32_t                       stride_col_y_bytes,
        const uint32_t                       x_row_bytes,
        const uint32_t                       nrows_x,
        const uint32_t                       max_jobs) {
    __shared__ moe_cpu_doorbell_job s_jobs[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint64_t             s_x_src_off[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint32_t             s_n_jobs;
    __shared__ uint32_t             s_n_uniq_x;

    if (threadIdx.x == 0) {
        s_n_jobs   = 0u;
        s_n_uniq_x = 0u;

        if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) != 0u ||
            moe_cpu_dev_load_acquire_sys(&page->failed_flag) != 0u) {
            page->n_jobs = 0u;
        } else if (page->gpu_seq != 0u &&
                   (int32_t) (moe_cpu_dev_load_acquire_sys(&page->done_seq) - page->gpu_seq) < 0) {
            // Host dispatcher is still executing a prior request (e.g. after timeout): fail closed
            // without overwriting jobs/x_buf/out_buf.
            page->status = 2u;
            __threadfence_system();
            moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
            __threadfence_system();
            page->n_jobs = 0u;
        } else {
            const uint32_t total = n_used * n_tok;
            const uint32_t cap   = max_jobs < MOE_CPU_POOL_MAX_JOBS ? max_jobs : MOE_CPU_POOL_MAX_JOBS;
            uint32_t nj         = 0u;
            uint32_t nux        = 0u;
            uint32_t out_o      = 0u;
            bool     fault      = false;
            uint32_t fault_code = 0u;

            for (uint32_t idx = 0u; idx < total; ++idx) {
                const int32_t ue = up_cpu_ids   != nullptr ? up_cpu_ids[idx]   : -1;
                const int32_t ge = gate_cpu_ids != nullptr ? gate_cpu_ids[idx] : -1;
                if (ue < 0 && ge < 0) {
                    continue;
                }
                const int32_t ue_raw = moe_cpu_dev_id_raw_expert(ue);
                const int32_t ge_raw = moe_cpu_dev_id_raw_expert(ge);
                if (ue >= 0 && ge >= 0 && ue_raw != ge_raw) {
                    fault      = true;
                    fault_code = 3u;
                    break;
                }
                if (nj >= cap || out_o + nrows_x > MOE_CPU_POOL_OUT_BUF_FLOATS) {
                    fault      = true;
                    fault_code = 4u;
                    break;
                }
                const uint32_t tok    = idx / n_used;
                const uint32_t ch_dst = idx % n_used;
                const uint32_t ch_y   = (nchannels_y <= 1u) ? 0u : (ch_dst % nchannels_y);
                const uint64_t x_src  = (uint64_t) ch_y * (uint64_t) stride_channel_y_bytes +
                                        (uint64_t) tok  * (uint64_t) stride_col_y_bytes;

                uint32_t x_slot = nux;
                for (uint32_t u = 0u; u < nux; ++u) {
                    if (s_x_src_off[u] == x_src) {
                        x_slot = u;
                        break;
                    }
                }
                if (x_slot == nux) {
                    if ((nux + 1u) * x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES || nux >= MOE_CPU_POOL_MAX_JOBS) {
                        fault      = true;
                        fault_code = 5u;
                        break;
                    }
                    s_x_src_off[nux] = x_src;
                    ++nux;
                }

                moe_cpu_doorbell_job & jb = s_jobs[nj];
                jb.expert_id      = (ue >= 0) ? ue : ge_raw;
                jb.gate_expert_id = (is_glu_flag != 0u) ? ((ge >= 0) ? ge : ue_raw) : -1;
                jb.token_idx      = tok;
                jb.channel_dst    = ch_dst;
                jb.x_byte_off     = x_slot * x_row_bytes;
                jb.out_float_off  = out_o;
                jb._pad[0]        = 0u;
                jb._pad[1]        = 0u;
                out_o += nrows_x;
                ++nj;
            }

            if (fault) {
                page->gpu_overflows = page->gpu_overflows + 1u;
                page->status        = fault_code;
                __threadfence_system();
                moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                __threadfence_system();
                page->n_jobs = 0u;
            } else {
                s_n_jobs   = nj;
                s_n_uniq_x = nux;
            }
        }
    }
    __syncthreads();

    const uint32_t nj = s_n_jobs;
    if (nj == 0u) {
        if (threadIdx.x == 0) {
            page->n_jobs = 0u;
        }
        return;
    }

    // Copy job descriptors into mapped page.
    if (threadIdx.x < nj) {
        page->jobs[threadIdx.x] = s_jobs[threadIdx.x];
    }

    // Coalesced 32-bit copy of unique Q8_1 rows into mapped x_buf (x_row_bytes is a multiple of 36 B = 9 u32).
    const uint32_t words_per_row = x_row_bytes >> 2;
    const uint32_t nux           = s_n_uniq_x;
    for (uint32_t u = 0u; u < nux; ++u) {
        const uint32_t * src_w = (const uint32_t *) (src1_q8_1 + s_x_src_off[u]);
        uint32_t *       dst_w = (uint32_t *) (page->x_buf + (size_t) u * x_row_bytes);
        for (uint32_t w = threadIdx.x; w < words_per_row; w += 256u) {
            dst_w[w] = src_w[w];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t next_seq = page->gpu_seq + 1u;
        page->gpu_seq    = next_seq;
        page->op_id      = op_id;
        page->n_jobs     = nj;
        page->x_bytes    = nux * x_row_bytes;
        page->out_floats = nj * nrows_x;
        page->n_tok      = n_tok;
        __threadfence_system();
        moe_cpu_dev_store_release_sys(&page->req_seq, next_seq);
    }
}

// 1-block wait-and-accumulate kernel (256 threads): waits on system-scope mapped done_seq with backoff
// and bounded timeout guard (never deadlocks or trips WDDM 2s TDR), then writes CPU-computed rows into
// dst slots that mul_mat_vec_q_moe masked to 0.0f (-1 ids), applying optional x_scale / x_bias.
// Checks abort_flag and failed_flag BEFORE done_seq so an aborted or faulted pass never copies
// uncomputed out_buf values into dst; on timeout, sets failed_flag = 1 (fail-closed).
__launch_bounds__(256, 1)
static __global__ void moe_cpu_pool_wait_acc_kernel(
        moe_cpu_doorbell_page * __restrict__ page,
        float * __restrict__                 dst,
        const float * __restrict__           x_bias,
        const float * __restrict__           x_scale,
        const uint32_t                       nrows_x,
        const uint32_t                       nchannels_dst,
        const uint32_t                       n_tok,
        const uint32_t                       stride_channel_dst,
        const uint32_t                       stride_col_dst,
        const moe_cpu_pool_fusion_args       fargs,
        const uint32_t                       max_spins) {
    __shared__ moe_cpu_doorbell_job s_jobs[MOE_CPU_POOL_MAX_JOBS];
    __shared__ uint32_t             s_n_jobs;
    __shared__ uint32_t             s_ready;

    if (threadIdx.x == 0) {
        const uint32_t nj = page->n_jobs;
        s_n_jobs = nj;
        s_ready  = 0u;
        if (nj > 0u) {
            const uint32_t want_seq = page->gpu_seq;
            uint32_t spins = 0u;
            for (;;) {
                if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) != 0u ||
                    moe_cpu_dev_load_acquire_sys(&page->failed_flag) != 0u) {
                    break;
                }
                const uint32_t done = moe_cpu_dev_load_acquire_sys(&page->done_seq);
                if ((int32_t) (done - want_seq) >= 0) {
                    if (moe_cpu_dev_load_acquire_sys(&page->abort_flag) == 0u &&
                        moe_cpu_dev_load_acquire_sys(&page->failed_flag) == 0u) {
                        s_ready = 1u;
                    }
                    break;
                }
                if (++spins >= max_spins) {
                    page->gpu_timeouts = page->gpu_timeouts + 1u;
                    page->status       = 6u;
                    __threadfence_system();
                    moe_cpu_dev_store_release_sys(&page->failed_flag, 1u);
                    __threadfence_system();
                    break;
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(16);
#elif !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(128);
#endif
            }
            if (s_ready != 0u) {
                __threadfence_system();
            }
        }
    }
    __syncthreads();

    const uint32_t nj = s_n_jobs;
    if (nj == 0u || s_ready == 0u) {
        return;
    }

    if (threadIdx.x < nj) {
        s_jobs[threadIdx.x] = page->jobs[threadIdx.x];
    }
    __syncthreads();

    for (uint32_t j = 0u; j < nj; ++j) {
        const moe_cpu_doorbell_job jb = s_jobs[j];
        const float scale = (x_scale != nullptr)
            ? x_scale[(size_t) jb.channel_dst + (size_t) jb.token_idx * (size_t) nchannels_dst]
            : 1.0f;
        float * drow = dst + (size_t) jb.channel_dst * (size_t) stride_channel_dst +
                             (size_t) jb.token_idx   * (size_t) stride_col_dst;
        const float * srow = page->out_buf + jb.out_float_off;
        const int32_t raw_e = moe_cpu_dev_id_raw_expert(jb.expert_id);
        const size_t  bias_base = (size_t) raw_e * (size_t) stride_channel_dst;

        for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
            float v = srow[r] * scale;
            if (x_bias != nullptr) {
                v += x_bias[bias_base + r];
            }
            drow[r] = v;
        }
    }

    // 1-token fused GLU -> Q8_1 quantization for CPU-delegated lanes.
    if (fargs.glu_q8 != nullptr && n_tok == 1u && (nrows_x % QK8_1) == 0u) {
        __syncthreads();
        const uint32_t n_groups = nrows_x / QK8_1;
        const uint32_t warp_id  = threadIdx.x >> 5;
        const uint32_t lane_id  = threadIdx.x & 31u;
        block_q8_1 *   glu_q8   = (block_q8_1 *) fargs.glu_q8;

        for (uint32_t j = 0u; j < nj; ++j) {
            const uint32_t ch    = s_jobs[j].channel_dst;
            const float *  drow  = dst + (size_t) ch * (size_t) stride_channel_dst;
            block_q8_1 *   ybase = glu_q8 + (size_t) ch * (size_t) fargs.glu_q8_stride_channel;

            for (uint32_t g = warp_id; g < n_groups; g += 8u) {
                const float  xi   = drow[g * QK8_1 + lane_id];
                float        amax = fabsf(xi);
                amax              = warp_reduce_max<QK8_1>(amax);
                const float  d    = amax / 127.0f;
                const int8_t q    = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
                const float  sum  = d * warp_reduce_sum<QK8_1, true>((int) q);
                block_q8_1 * y    = ybase + g;
                y->qs[lane_id]    = q;
                if (lane_id == 0u) {
                    y->ds = make_half2(d, sum);
                }
            }
            if (fargs.glu_q8_stride_channel > n_groups) {
                char * pad0 = (char *) (ybase + n_groups);
                char * pad1 = (char *) (ybase + fargs.glu_q8_stride_channel);
                for (char * p = pad0 + threadIdx.x; p < pad1; p += 256u) {
                    *p = 0;
                }
            }
        }
    }

    // 1-token MoE down + weighted reduction recompute over all experts now that CPU rows are in dst.
    if (fargs.red_dst != nullptr && n_tok == 1u && nchannels_dst > 0u) {
        __syncthreads();
        const float   s0       = fargs.red_scale != nullptr ? fargs.red_scale[0] : 1.0f;
        const float * ws_e     = fargs.red_wscale;
        const bool    ws_by_id = fargs.red_wscale_per_expert;
        auto wscale_at = [&](uint32_t e) -> float {
            if (ws_e == nullptr) {
                return 1.0f;
            }
            if (!ws_by_id) {
                return ws_e[0];
            }
            const int32_t id = fargs.red_ids[(size_t) e * (size_t) fargs.red_ids_stride];
            return id >= 0 ? ws_e[id] : 1.0f;
        };

        for (uint32_t r = threadIdx.x; r < nrows_x; r += 256u) {
            if (!fargs.red_contract) {
#pragma clang fp contract(off)
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            } else {
                float sum = ((dst[r] * wscale_at(0u)) * s0) * fargs.red_w[0];
                for (uint32_t e = 1u; e < nchannels_dst; ++e) {
                    const float s = fargs.red_scale != nullptr ? fargs.red_scale[e] : 1.0f;
                    sum += ((dst[(size_t) e * (size_t) stride_channel_dst + r] * wscale_at(e)) * s) * fargs.red_w[e];
                }
                fargs.red_dst[r] = sum;
            }
        }
    }
}

// =================================================================================================
// Host-Side Per-Device Dispatcher, Shared Worker Pool, Registration & Teardown
// =================================================================================================

namespace {

static inline moe_cpu_glu_op map_ggml_glu(ggml_glu_op op) noexcept {
    switch (op) {
        case GGML_GLU_OP_REGLU:        return MOE_CPU_GLU_REGLU;
        case GGML_GLU_OP_GEGLU:        return MOE_CPU_GLU_GEGLU;
        case GGML_GLU_OP_SWIGLU:       return MOE_CPU_GLU_SWIGLU;
        case GGML_GLU_OP_SWIGLU_OAI:   return MOE_CPU_GLU_SWIGLU_OAI;
        case GGML_GLU_OP_SWIGLU_CLAMP: return MOE_CPU_GLU_SWIGLU_CLAMP;
        default:                       return MOE_CPU_GLU_NONE;
    }
}

static inline void host_cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline void wddm_flush_stream(cudaStream_t s) noexcept {
#if defined(_WIN32) && defined(GGML_USE_HIP)
    ggml_cuda_win32_flush_active_comm(/*sync=*/1);
#endif
#if defined(GGML_USE_HIP)
    const hipError_t err = hipStreamQuery(s);
    if (err != hipSuccess && err != hipErrorNotReady) {
        (void) hipGetLastError();
    }
#else
    const cudaError_t err = cudaStreamQuery(s);
    if (err != cudaSuccess && err != cudaErrorNotReady) {
        (void) cudaGetLastError();
    }
#endif
}

static inline bool stream_is_capturing(cudaStream_t s) noexcept {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    const hipError_t err = hipStreamIsCapturing(s, &st);
    if (err != hipSuccess) {
        (void) hipGetLastError();
        return true;  // fail-closed: never issue hipStreamQuery if capture status is unknown
    }
    return st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(s, &st);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never issue cudaStreamQuery if capture status is unknown
    }
    return st != cudaStreamCaptureStatusNone;
#endif
}

struct moe_cpu_op_desc {
    const void *   up_arena             = nullptr;
    const void *   gate_arena           = nullptr;
    const void *   up_host              = nullptr;
    const void *   gate_host            = nullptr;
    const void *   up_pool_base         = nullptr;
    const void *   gate_pool_base       = nullptr;
    size_t         up_host_bytes        = 0;
    size_t         up_pool_host_bytes   = 0;
    size_t         up_src_off           = 0;
    size_t         up_row_stride        = 0;
    size_t         gate_host_bytes      = 0;
    size_t         gate_pool_host_bytes = 0;
    size_t         gate_src_off         = 0;
    size_t         gate_row_stride      = 0;
    int            up_n_experts         = 0;
    int            up_pool_slots        = 0;
    int            gate_n_experts       = 0;
    int            gate_pool_slots      = 0;
    moe_cpu_qtype  qtype                = MOE_CPU_QTYPE_UNSUPPORTED;
    int            ncols_x              = 0;
    int            nrows_x              = 0;
    moe_cpu_glu_op glu_op               = MOE_CPU_GLU_NONE;
    float          glu_limit            = 0.0f;
    bool           is_glu               = false;
};

struct moe_cpu_dev_state {
    std::mutex              mu;
    std::condition_variable wake_cv;
    std::thread             dispatcher;

    moe_cpu_doorbell_page *                page_host = nullptr;
    moe_cpu_doorbell_page *                page_dev  = nullptr;
    std::atomic<moe_cpu_doorbell_page *>   page_host_atomic{nullptr};

    std::atomic<bool>       active{false};
    std::atomic<bool>       dormant_pending{false};
    std::atomic<bool>       standdown_pending{false};
    std::atomic<bool>       dormant_logged{false};
    std::atomic<bool>       fault_logged{false};
    std::atomic<bool>       dispatcher_stop{false};
    std::atomic<bool>       dispatcher_started{false};
    std::atomic<int>        active_passes{0};
    std::atomic<int64_t>    hot_until_ns{0};
    std::atomic<uint64_t>   wake_epoch{0};

    uint32_t                last_seen_seq = 0u;
    moe_cpu_pool_calibrator calibrator;

    std::vector<moe_cpu_op_desc> ops;

    // Per-device census counters (all reset in moe_cpu_pool_forget_all)
    std::atomic<int64_t>    stat_batches{0};
    std::atomic<int64_t>    stat_jobs{0};
    std::atomic<int64_t>    stat_bytes{0};
    std::atomic<int64_t>    stat_us{0};
    std::atomic<int64_t>    stat_pcie_updates{0};
    std::atomic<int64_t>    stat_gpu_timeouts{0};
    std::atomic<int64_t>    stat_gpu_overflows{0};
    std::atomic<int64_t>    stat_route_hits{0};
    std::atomic<int64_t>    stat_route_accesses{0};
    std::atomic<int64_t>    stat_l2_reads{0};
    std::atomic<int64_t>    stat_host_reads{0};
};

// Immortal singletons avoid running std::thread::~thread() / join() under the Windows DLL
// loader lock on abnormal process exit; normal teardown (moe_cache_forget_all -> moe_cpu_pool_forget_all)
// joins all threads and frees all mapped doorbell pages cleanly.
static moe_cpu_dev_state * g_devs_ptr() {
    static moe_cpu_dev_state * p = new moe_cpu_dev_state[GGML_CUDA_MAX_DEVICES];
    return p;
}

static moe_cpu_worker_pool & g_worker_pool_ref() {
    static moe_cpu_worker_pool * p = new moe_cpu_worker_pool();
    return *p;
}

static std::atomic<int> g_active_dev_count{0};
static std::mutex       g_init_mu;
static bool             g_atexit_registered = false;

static inline int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline void extend_hot_window(moe_cpu_dev_state & st, int64_t ms = 5) noexcept {
    const int64_t deadline = steady_now_ns() + ms * 1000000LL;
    int64_t cur = st.hot_until_ns.load(std::memory_order_relaxed);
    while (cur < deadline &&
           !st.hot_until_ns.compare_exchange_weak(
               cur, deadline, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

static void deactivate_device_atomic(moe_cpu_dev_state & st) noexcept {
    st.hot_until_ns.store(0, std::memory_order_release);
    st.dormant_pending.store(false, std::memory_order_release);
    st.standdown_pending.store(false, std::memory_order_release);
    if (st.active.exchange(false, std::memory_order_acq_rel)) {
        // Strictly 1-to-1 paired with `if (!st.active.exchange(true)) fetch_add(1)`;
        // never issue a separate store(0) clamp that could clobber a concurrent arm.
        g_active_dev_count.fetch_sub(1, std::memory_order_acq_rel);
    }
}

static bool check_device_faulted_atomic(moe_cpu_dev_state & st, int dev) noexcept {
    moe_cpu_doorbell_page * page = st.page_host_atomic.load(std::memory_order_acquire);
    if (page != nullptr && __atomic_load_n(&page->failed_flag, __ATOMIC_ACQUIRE) != 0u) {
        if (!st.fault_logged.exchange(true, std::memory_order_acq_rel)) {
            GGML_LOG_ERROR("moe_cpu_pool: dev %d doorbell failed_flag=1 "
                           "(status=%u timeouts=%u overflows=%u); disabling CPU-miss pool on this device\n",
                           dev, page->status, page->gpu_timeouts, page->gpu_overflows);
        }
        deactivate_device_atomic(st);
        return true;
    }
    return false;
}

#if defined(_WIN32)
// Windows DLL loader-lock-safe atexit handler: atomic flag flips ONLY (zero locks, zero thread
// joins, zero HIP/CUDA API calls).  Full thread join and cudaFreeHost run in moe_cpu_pool_forget_all().
static void win32_atexit_abort_only() noexcept {
    moe_cpu_dev_state * devs = g_devs_ptr();
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        moe_cpu_dev_state & st = devs[d];
        st.active.store(false, std::memory_order_release);
        st.hot_until_ns.store(0, std::memory_order_release);
        st.dispatcher_stop.store(true, std::memory_order_release);
        st.wake_epoch.fetch_add(1u, std::memory_order_release);
        moe_cpu_doorbell_page * page = st.page_host_atomic.load(std::memory_order_acquire);
        if (page != nullptr) {
            __atomic_store_n(&page->abort_flag, 1u, __ATOMIC_RELEASE);
        }
    }
    g_active_dev_count.store(0, std::memory_order_release);
}
#endif

static const moe_cpu_pool_config & get_env_config() {
    static const moe_cpu_pool_config cfg = []() {
        const unsigned hc = std::thread::hardware_concurrency();
        const int cores   = hc > 0u ? (int) hc : 1;
        return moe_cpu_pool_parse_config(
                std::getenv("MOE_CPU_MISS_POOL"),
                std::getenv("MOE_CPU_MISS_POOL_PCIE_FRAC"),
                std::getenv("MOE_CPU_MISS_POOL_THREADS"),
                std::getenv("MOE_CPU_MISS_POOL_MIN_COMMIT_MIB"),
                cores,
                std::getenv("MOE_CPU_MISS_POOL_L2_ONLY"),
                std::getenv("MOE_CPU_MISS_POOL_DEVREMAP"));
    }();
    return cfg;
}

static bool use_avx2_runtime() noexcept {
    static const bool avx2 = moe_cpu_host_has_avx2_fma();
    return avx2;
}

static void execute_doorbell_request(int dev, moe_cpu_dev_state & st, uint32_t seq) {
    moe_cpu_doorbell_page * page = st.page_host;
    if (page == nullptr) {
        return;
    }
    const uint32_t op_id       = page->op_id;
    const uint32_t n_jobs      = page->n_jobs;
    const int      active_rows = (int) (page->n_tok > 0u ? page->n_tok : 1u);

    moe_cpu_op_desc desc{};
    bool desc_ok = false;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (op_id < (uint32_t) st.ops.size()) {
            desc    = st.ops[op_id];
            desc_ok = true;
        }
    }

    const uint32_t x_row_bytes = (desc_ok && desc.ncols_x > 0 && (desc.ncols_x % (int) MOE_CPU_POOL_QK8_1) == 0)
        ? ((uint32_t) (desc.ncols_x / (int) MOE_CPU_POOL_QK8_1) * MOE_CPU_POOL_Q8_1_BYTES)
        : 0u;

    bool req_valid = desc_ok && n_jobs > 0u && n_jobs <= MOE_CPU_POOL_MAX_JOBS &&
                     desc.up_host != nullptr && desc.nrows_x > 0 && x_row_bytes > 0u &&
                     x_row_bytes <= MOE_CPU_POOL_X_BUF_BYTES;

    moe_cpu_gemv_task tasks[MOE_CPU_POOL_MAX_JOBS];
    int     n_tasks      = 0;
    int64_t expert_bytes = 0;
    int64_t l2_reads     = 0;
    int64_t host_reads   = 0;

    if (req_valid) {
        const size_t row_b = moe_cpu_row_bytes_for_qtype(desc.qtype, desc.ncols_x);
        if (row_b == 0) {
            req_valid = false;
        }
        if (req_valid && desc.up_pool_base != nullptr) {
            const size_t up_span = desc.up_src_off + (size_t) (desc.nrows_x - 1) * desc.up_row_stride + row_b;
            if (desc.up_pool_slots <= 0 || desc.up_pool_host_bytes < desc.up_host_bytes ||
                up_span > desc.up_pool_host_bytes) {
                req_valid = false;
            }
        }
        if (req_valid && desc.is_glu && desc.gate_pool_base != nullptr) {
            const size_t gt_span = desc.gate_src_off + (size_t) (desc.nrows_x - 1) * desc.gate_row_stride + row_b;
            if (desc.gate_pool_slots <= 0 || desc.gate_pool_host_bytes < desc.gate_host_bytes ||
                gt_span > desc.gate_pool_host_bytes) {
                req_valid = false;
            }
        }
        for (uint32_t j = 0u; j < n_jobs && req_valid; ++j) {
            const moe_cpu_doorbell_job & jb = page->jobs[j];
            const int32_t up_raw = moe_cpu_id_raw_expert(jb.expert_id);
            const int32_t up_ps  = moe_cpu_id_pool_slot(jb.expert_id);
            if (up_raw < 0 || up_raw >= desc.up_n_experts) {
                req_valid = false;
                break;
            }
            const uint8_t * up_ptr = nullptr;
            if (up_ps >= 0 && desc.up_pool_base != nullptr) {
                if (up_ps >= desc.up_pool_slots) {
                    req_valid = false;
                    break;
                }
                up_ptr = (const uint8_t *) desc.up_pool_base +
                         (size_t) up_ps * desc.up_pool_host_bytes + desc.up_src_off;
                ++l2_reads;
            } else {
                up_ptr = (const uint8_t *) desc.up_host +
                         (size_t) up_raw * desc.up_host_bytes + desc.up_src_off;
                ++host_reads;
            }

            const uint8_t * gate_ptr = nullptr;
            if (desc.is_glu) {
                const int32_t gate_raw = moe_cpu_id_raw_expert(jb.gate_expert_id);
                const int32_t gate_ps  = moe_cpu_id_pool_slot(jb.gate_expert_id);
                if (desc.gate_host == nullptr || gate_raw < 0 || gate_raw >= desc.gate_n_experts) {
                    req_valid = false;
                    break;
                }
                if (gate_ps >= 0 && desc.gate_pool_base != nullptr) {
                    if (gate_ps >= desc.gate_pool_slots) {
                        req_valid = false;
                        break;
                    }
                    gate_ptr = (const uint8_t *) desc.gate_pool_base +
                               (size_t) gate_ps * desc.gate_pool_host_bytes + desc.gate_src_off;
                    ++l2_reads;
                } else {
                    gate_ptr = (const uint8_t *) desc.gate_host +
                               (size_t) gate_raw * desc.gate_host_bytes + desc.gate_src_off;
                    ++host_reads;
                }
            }

            if ((uint64_t) jb.x_byte_off + (uint64_t) x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES ||
                (uint64_t) jb.out_float_off + (uint64_t) desc.nrows_x > MOE_CPU_POOL_OUT_BUF_FLOATS) {
                req_valid = false;
                break;
            }

            moe_cpu_gemv_task & tk = tasks[n_tasks++];
            tk.qtype           = desc.qtype;
            tk.up_base         = up_ptr;
            tk.up_row_stride   = desc.up_row_stride;
            tk.gate_base       = gate_ptr;
            tk.gate_row_stride = desc.gate_row_stride;
            tk.x_q8_1          = page->x_buf + jb.x_byte_off;
            tk.out             = page->out_buf + jb.out_float_off;
            tk.ncols_x         = desc.ncols_x;
            tk.nrows_x         = desc.nrows_x;
            tk.glu_op          = desc.glu_op;
            tk.glu_limit       = desc.glu_limit;

            expert_bytes += (int64_t) row_b * (int64_t) desc.nrows_x * (desc.is_glu ? 2 : 1);
        }
    }

    if (!req_valid || n_tasks != (int) n_jobs) {
        // Fail closed: mark failed_flag = 1 and DO NOT publish done_seq as ready so wait_acc_kernel
        // never copies stale out_buf values into dst.
        page->status = 1u;
        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(&page->failed_flag, 1u, __ATOMIC_RELEASE);
        if (!st.fault_logged.exchange(true, std::memory_order_acq_rel)) {
            GGML_LOG_ERROR("moe_cpu_pool: dev %d invalid doorbell request seq=%u op_id=%u n_jobs=%u; "
                           "failing closed and disabling CPU-miss pool on this device\n",
                           dev, seq, op_id, n_jobs);
        }
        deactivate_device_atomic(st);
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    g_worker_pool_ref().run_batch(tasks, n_tasks, use_avx2_runtime());
    const auto t1 = std::chrono::steady_clock::now();

    const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    st.stat_batches.fetch_add(1, std::memory_order_relaxed);
    st.stat_jobs.fetch_add(n_tasks, std::memory_order_relaxed);
    st.stat_bytes.fetch_add(expert_bytes, std::memory_order_relaxed);
    st.stat_us.fetch_add(us > 0 ? us : 1, std::memory_order_relaxed);
    st.stat_l2_reads.fetch_add(l2_reads, std::memory_order_relaxed);
    st.stat_host_reads.fetch_add(host_reads, std::memory_order_relaxed);

    // Update online pcie_frac calibrator with actual token count (active_rows).
    bool dma_won_standdown = false;
    if (n_tasks > 0 && expert_bytes > 0) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!(st.calibrator.link_gbs() > 0.0)) {
            const double live_gbs = (double) ggml_cuda_device_h2d_gbps(dev);
            if (live_gbs > 0.0) {
                st.calibrator.set_link_gbs(live_gbs);
            }
        }
        const double next = st.calibrator.observe((double) (us > 0 ? us : 1),
                                                  (double) expert_bytes,
                                                  n_tasks,
                                                  active_rows);
        if (next >= 0.0) {
            st.stat_pcie_updates.fetch_add(1, std::memory_order_relaxed);
            dma_won_standdown = st.calibrator.dma_won();
            GGML_LOG_INFO("moe_cpu_pool: dev %d calibrated pcie_frac=%.2f (cpu=%.1f GB/s, link=%.1f GB/s%s)\n",
                          dev, next, st.calibrator.last_cpu_gbs(), st.calibrator.link_gbs(),
                          dma_won_standdown ? ", DMA-only -> deferring stand-down to pass end" : "");
        }
    }
    if (dma_won_standdown) {
        // Defer healthy stand-down to moe_cpu_pool_pass_end so in-flight tables in the
        // current multi-table split never see orphaned -1 GPU masks.
        st.standdown_pending.store(true, std::memory_order_release);
    }

    // Publish completion with full release barrier before writing mapped done_seq.
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&page->done_seq, seq, __ATOMIC_RELEASE);
    if (!dma_won_standdown &&
        st.active.load(std::memory_order_acquire) &&
        !st.dormant_pending.load(std::memory_order_acquire) &&
        !st.standdown_pending.load(std::memory_order_acquire) &&
        !check_device_faulted_atomic(st, dev)) {
        extend_hot_window(st, 5);
    }
}

static void dispatcher_loop(int dev) {
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    for (;;) {
        if (st.dispatcher_stop.load(std::memory_order_acquire)) {
            return;
        }
        moe_cpu_doorbell_page * page = st.page_host;
        if (page == nullptr) {
            std::unique_lock<std::mutex> lk(st.mu);
            st.wake_cv.wait(lk, [&]() {
                return st.dispatcher_stop.load(std::memory_order_acquire) ||
                       st.active_passes.load(std::memory_order_acquire) > 0;
            });
            continue;
        }

        const uint32_t cur_seq = __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE);
        if (cur_seq != st.last_seen_seq) {
            st.last_seen_seq = cur_seq;
            execute_doorbell_request(dev, st, cur_seq);
            continue;
        }

        const bool hot = st.active_passes.load(std::memory_order_acquire) > 0 ||
                         steady_now_ns() < st.hot_until_ns.load(std::memory_order_acquire);
        if (hot) {
            // Active graph pass or hot decode window: brief low-latency poll then yield.
            bool got = false;
            for (int s = 0; s < 512; ++s) {
                host_cpu_pause();
                const uint32_t next_seq = __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE);
                if (next_seq != st.last_seen_seq) {
                    st.last_seen_seq = next_seq;
                    execute_doorbell_request(dev, st, next_seq);
                    got = true;
                    break;
                }
                if (st.dispatcher_stop.load(std::memory_order_acquire)) {
                    return;
                }
            }
            if (!got) {
                std::this_thread::yield();
            }
        } else {
            // Idle between turns: park on condition variable (0% CPU).
            const uint64_t seen_wake = st.wake_epoch.load(std::memory_order_acquire);
            std::unique_lock<std::mutex> lk(st.mu);
            st.wake_cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return st.dispatcher_stop.load(std::memory_order_acquire) ||
                       st.active_passes.load(std::memory_order_acquire) > 0 ||
                       steady_now_ns() < st.hot_until_ns.load(std::memory_order_acquire) ||
                       st.wake_epoch.load(std::memory_order_acquire) != seen_wake ||
                       __atomic_load_n(&page->req_seq, __ATOMIC_ACQUIRE) != st.last_seen_seq;
            });
        }
    }
}

static bool ensure_device_ready_locked(int dev, moe_cpu_dev_state & st, int worker_threads) {
    if (st.page_host != nullptr && st.dispatcher_started.load(std::memory_order_acquire)) {
        return true;
    }

    int prev_dev = -1;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    (void) cudaSetDevice(ggml_cuda_get_physical_device(dev));

    if (st.page_host == nullptr) {
        void * h = nullptr;
        void * d = nullptr;
        const cudaError_t aerr = cudaHostAlloc(&h, sizeof(moe_cpu_doorbell_page),
                                               cudaHostAllocMapped | cudaHostAllocPortable);
        if (aerr != cudaSuccess || h == nullptr) {
            (void) cudaGetLastError();
            if (had_dev) { (void) cudaSetDevice(prev_dev); }
            return false;
        }
        std::memset(h, 0, sizeof(moe_cpu_doorbell_page));
        const cudaError_t gerr = cudaHostGetDevicePointer(&d, h, 0);
        if (gerr != cudaSuccess || d == nullptr) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(h);
            if (had_dev) { (void) cudaSetDevice(prev_dev); }
            return false;
        }
        st.page_host     = (moe_cpu_doorbell_page *) h;
        st.page_dev      = (moe_cpu_doorbell_page *) d;
        st.page_host->dev_id = (uint32_t) dev;
        st.page_host_atomic.store(st.page_host, std::memory_order_release);
        st.last_seen_seq = 0u;
    }

    if (had_dev) {
        (void) cudaSetDevice(prev_dev);
    }

    g_worker_pool_ref().configure_threads(worker_threads);

    if (!st.dispatcher_started.load(std::memory_order_acquire)) {
        st.dispatcher_stop.store(false, std::memory_order_release);
        st.dispatcher = std::thread(dispatcher_loop, dev);
        st.dispatcher_started.store(true, std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> ilk(g_init_mu);
        if (!g_atexit_registered) {
            g_atexit_registered = true;
#if defined(_WIN32)
            std::atexit(win32_atexit_abort_only);
#else
            std::atexit([]() { moe_cpu_pool_forget_all(-1); });
#endif
        }
    }
    return true;
}

static void abort_device_waits(int dev) noexcept {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    moe_cpu_doorbell_page * page = st.page_host_atomic.load(std::memory_order_acquire);
    if (page != nullptr) {
        // Set abort_flag ONLY; NEVER bump done_seq to a "ready" value so wait_acc_kernel exits
        // strictly as cancelled (s_ready = 0) and never copies uncomputed out_buf into dst.
        __atomic_store_n(&page->abort_flag, 1u, __ATOMIC_RELEASE);
    }
}

static void release_and_teardown_device(int dev) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    std::thread to_join;
    moe_cpu_doorbell_page * page_to_free = nullptr;
    bool was_active = false;

    {
        std::lock_guard<std::mutex> lk(st.mu);
        was_active = st.active.exchange(false, std::memory_order_acq_rel);
        st.dormant_pending.store(false, std::memory_order_release);
        st.standdown_pending.store(false, std::memory_order_release);
        st.active_passes.store(0, std::memory_order_release);
        st.hot_until_ns.store(0, std::memory_order_release);

        // Release any in-flight GPU wait kernel via abort_flag (NEVER bump done_seq).
        if (st.page_host != nullptr) {
            __atomic_store_n(&st.page_host->abort_flag, 1u, __ATOMIC_RELEASE);
            st.stat_gpu_timeouts.fetch_add((int64_t) st.page_host->gpu_timeouts, std::memory_order_relaxed);
            st.stat_gpu_overflows.fetch_add((int64_t) st.page_host->gpu_overflows, std::memory_order_relaxed);
        }

        st.dispatcher_stop.store(true, std::memory_order_release);
        st.wake_epoch.fetch_add(1u, std::memory_order_release);
        if (st.dispatcher_started.exchange(false, std::memory_order_acq_rel)) {
            to_join = std::move(st.dispatcher);
        }
    }
    st.wake_cv.notify_all();

    if (to_join.joinable()) {
        to_join.join();
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        page_to_free = st.page_host;
        st.page_host_atomic.store(nullptr, std::memory_order_release);
        st.page_host = nullptr;
        st.page_dev  = nullptr;
        st.ops.clear();
        st.calibrator.reset();
        st.last_seen_seq = 0u;
        st.fault_logged.store(false, std::memory_order_relaxed);
        st.dormant_logged.store(false, std::memory_order_relaxed);
        st.dormant_pending.store(false, std::memory_order_release);
        st.standdown_pending.store(false, std::memory_order_release);
        st.stat_batches.store(0, std::memory_order_relaxed);
        st.stat_jobs.store(0, std::memory_order_relaxed);
        st.stat_bytes.store(0, std::memory_order_relaxed);
        st.stat_us.store(0, std::memory_order_relaxed);
        st.stat_pcie_updates.store(0, std::memory_order_relaxed);
        st.stat_gpu_timeouts.store(0, std::memory_order_relaxed);
        st.stat_gpu_overflows.store(0, std::memory_order_relaxed);
        st.stat_route_hits.store(0, std::memory_order_relaxed);
        st.stat_route_accesses.store(0, std::memory_order_relaxed);
        st.stat_l2_reads.store(0, std::memory_order_relaxed);
        st.stat_host_reads.store(0, std::memory_order_relaxed);
    }

    if (page_to_free != nullptr) {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        (void) cudaSetDevice(ggml_cuda_get_physical_device(dev));
        // Synchronize the GPU BEFORE freeing the mapped doorbell page so no in-flight
        // publish/wait_acc kernel can ever dereference freed mapped host memory.
        (void) cudaDeviceSynchronize();
        (void) cudaFreeHost(page_to_free);
        (void) cudaGetLastError();
        if (had_dev) {
            (void) cudaSetDevice(prev_dev);
        }
    }

    if (was_active) {
        g_active_dev_count.fetch_sub(1, std::memory_order_acq_rel);
    }
}

}  // namespace

// =================================================================================================
// Public API
// =================================================================================================

bool moe_cpu_pool_disabled_by_env() {
    return get_env_config().mode == MOE_CPU_POOL_OFF;
}

bool moe_cpu_pool_l2_only() {
    return get_env_config().l2_only;
}

bool moe_cpu_pool_devremap_enabled() {
    return get_env_config().devremap;
}

bool moe_cpu_pool_any_active() {
    return g_active_dev_count.load(std::memory_order_acquire) > 0;
}

bool moe_cpu_pool_device_faulted(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return check_device_faulted_atomic(g_devs_ptr()[device], device);
}

bool moe_cpu_pool_device_active(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire)) {
        return false;
    }
    if (check_device_faulted_atomic(st, device)) {
        return false;
    }
    return st.active.load(std::memory_order_acquire);
}

double moe_cpu_pool_get_pcie_frac(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 1.0;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!moe_cpu_pool_device_active(device)) {
        return 1.0;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.calibrator.enabled()) {
        return 1.0;
    }
    return st.calibrator.current_pcie_frac();
}

bool moe_cpu_pool_observe_routing_hits(int device, int64_t vram_hits, int64_t total_accesses) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, device)) {
        return false;
    }
    if (total_accesses > 0) {
        const int64_t hits = st.stat_route_hits.fetch_add(vram_hits, std::memory_order_relaxed) + vram_hits;
        const int64_t acc  = st.stat_route_accesses.fetch_add(total_accesses, std::memory_order_relaxed) + total_accesses;

        const moe_cpu_pool_config & cfg = get_env_config();
        const moe_cpu_pool_thresholds thr{};
        if (moe_cpu_pool_should_enter_runtime_dormancy(cfg.mode, hits, acc, thr)) {
            // Defer healthy dormancy flip to moe_cpu_pool_pass_end so earlier tables in the
            // same multi-table split that already uploaded -1 GPU masks still execute their
            // publish/wait kernels consistently.
            st.dormant_pending.store(true, std::memory_order_release);
        }
    }
    return st.active.load(std::memory_order_acquire) && !check_device_faulted_atomic(st, device);
}

void moe_cpu_pool_mark_device_fault(int device, const char * reason) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    moe_cpu_doorbell_page * page = st.page_host_atomic.load(std::memory_order_acquire);
    if (page != nullptr) {
        __atomic_store_n(&page->failed_flag, 1u, __ATOMIC_RELEASE);
    }
    if (!st.fault_logged.exchange(true, std::memory_order_acq_rel)) {
        GGML_LOG_ERROR("moe_cpu_pool: dev %d fail-closed fault (%s); disabling CPU-miss pool on this device\n",
                       device, reason != nullptr ? reason : "unknown");
    }
    deactivate_device_atomic(st);
}

bool moe_cpu_pool_configure_device(
        int       device,
        int       n_overflow_tables,
        double    vram_residency_frac,
        double    runtime_hit_rate,
        int64_t   runtime_accesses,
        double    link_gbs,
        int64_t   commit_headroom_bytes,
        bool      discrete_gpu,
        bool      gtt_arena,
        ggml_type sample_qtype) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const moe_cpu_pool_config & cfg = get_env_config();
    moe_cpu_pool_activation_input in{};
    in.cfg                   = cfg;
    in.n_overflow_tables     = n_overflow_tables;
    in.vram_residency_frac   = vram_residency_frac;
    in.runtime_hit_rate      = runtime_hit_rate;
    in.runtime_accesses      = runtime_accesses;
    in.link_gbs              = link_gbs;
    in.commit_headroom_bytes = commit_headroom_bytes;
    in.discrete_gpu          = discrete_gpu;
    in.gtt_arena             = gtt_arena;
    in.qtype                 = moe_cpu_pool_qtype_from_ggml(sample_qtype);

    const moe_cpu_pool_activation_plan plan = moe_cpu_pool_plan_activation(in);
    moe_cpu_dev_state & st = g_devs_ptr()[device];

    if (plan.dormant || !plan.enabled) {
        // Stay completely dormant: zero threads created, zero mapped pages allocated.
        deactivate_device_atomic(st);
        return false;
    }

    std::lock_guard<std::mutex> lk(st.mu);
    if (!ensure_device_ready_locked(device, st, plan.worker_threads)) {
        GGML_LOG_WARN("moe_cpu_pool: dev %d failed to allocate <64 KiB mapped doorbell page; staying dormant\n",
                      device);
        return false;
    }
    st.calibrator.configure(plan, link_gbs, cfg.mode == MOE_CPU_POOL_FORCE);
    st.fault_logged.store(false, std::memory_order_relaxed);
    st.dormant_logged.store(false, std::memory_order_relaxed);
    st.dormant_pending.store(false, std::memory_order_release);
    st.standdown_pending.store(false, std::memory_order_release);
    if (st.page_host != nullptr) {
        __atomic_store_n(&st.page_host->abort_flag, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&st.page_host->failed_flag, 0u, __ATOMIC_RELEASE);
    }
    if (!st.active.exchange(true, std::memory_order_acq_rel)) {
        g_active_dev_count.fetch_add(1, std::memory_order_acq_rel);
        GGML_LOG_INFO("moe_cpu_pool: dev %d armed (%s, threads=%d, pcie_frac=%.2f, l2_only=%s, avx2=%s, doorbell=%zu B)\n",
                      device, plan.reason, plan.worker_threads, plan.initial_pcie_frac,
                      cfg.l2_only ? "on" : "off", use_avx2_runtime() ? "yes" : "scalar",
                      sizeof(moe_cpu_doorbell_page));
    }
    return true;
}

void moe_cpu_pool_pass_begin(int device, void * stream) {
    (void) stream;
    if (!moe_cpu_pool_any_active() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, device)) {
        return;
    }
    extend_hot_window(st, 5);
    st.active_passes.fetch_add(1, std::memory_order_acq_rel);
    st.wake_epoch.fetch_add(1u, std::memory_order_release);
    st.wake_cv.notify_one();
}

void moe_cpu_pool_pass_after_graph_launch(int device, void * stream) {
    if (!moe_cpu_pool_any_active() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    if (!st.active.load(std::memory_order_acquire)) {
        return;
    }
    extend_hot_window(st, 5);
    st.wake_epoch.fetch_add(1u, std::memory_order_release);
    st.wake_cv.notify_one();
    if (stream != nullptr) {
        wddm_flush_stream((cudaStream_t) stream);
    }
}

void moe_cpu_pool_pass_end(int device, void * stream) {
    (void) stream;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[device];
    // Lock-free non-negative decrement via CAS loop (never clobbers a concurrent fetch_add).
    int cur = st.active_passes.load(std::memory_order_acquire);
    while (cur > 0 && !st.active_passes.compare_exchange_weak(
            cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
    if (st.dormant_pending.exchange(false, std::memory_order_acq_rel)) {
        const int64_t hits = st.stat_route_hits.load(std::memory_order_relaxed);
        const int64_t acc  = st.stat_route_accesses.load(std::memory_order_relaxed);
        const moe_cpu_pool_thresholds thr{};
        const double hit_rate = (acc > 0) ? ((double) hits / (double) acc) : 0.0;
        deactivate_device_atomic(st);
        if (!st.dormant_logged.exchange(true, std::memory_order_acq_rel)) {
            GGML_LOG_INFO("moe_cpu_pool: dev %d entering runtime dormancy "
                          "(hit_rate=%.2f%% >= %.0f%% over %lld accesses)\n",
                          device, hit_rate * 100.0, thr.dormant_hit_rate * 100.0, (long long) acc);
        }
    }
    if (st.standdown_pending.exchange(false, std::memory_order_acq_rel)) {
        deactivate_device_atomic(st);
    }
    (void) check_device_faulted_atomic(st, device);
}

moe_cpu_pool_launch_ctx moe_cpu_pool_publish(
        const moe_cpu_pool_table_desc & up_desc,
        const moe_cpu_pool_table_desc * gate_desc,
        bool                            expect_glu,
        bool                            has_unsupported_glu_mod,
        const void *                    src1_q8_1,
        uint32_t                        ncols_x,
        uint32_t                        nrows_x,
        uint32_t                        n_used,
        uint32_t                        n_tok,
        uint32_t                        nchannels_y,
        uint32_t                        stride_channel_y_blocks,
        uint32_t                        stride_col_y_blocks,
        ggml_glu_op                     glu_op,
        float                           glu_limit,
        void *                          stream) {
    moe_cpu_pool_launch_ctx lctx{};
    const int dev = up_desc.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || stream == nullptr || src1_q8_1 == nullptr) {
        return lctx;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[dev];
    if (!st.active.load(std::memory_order_acquire) || check_device_faulted_atomic(st, dev) ||
        st.page_dev == nullptr) {
        return lctx;
    }

    const moe_cpu_qtype qt = moe_cpu_pool_qtype_from_ggml(up_desc.wtype);
    if (!moe_cpu_pool_qtype_supported(qt) || (ncols_x % QK8_1) != 0u || nrows_x == 0u ||
        n_used == 0u || n_tok == 0u) {
        return lctx;
    }
    const bool is_glu = expect_glu;
    if (!up_desc.layout_ok) {
        return lctx;
    }
    if (expect_glu) {
        if (has_unsupported_glu_mod || gate_desc == nullptr || gate_desc->host == nullptr ||
            !gate_desc->layout_ok || gate_desc->wtype != up_desc.wtype || gate_desc->device != dev) {
            moe_cpu_pool_mark_device_fault(
                    dev, has_unsupported_glu_mod ? "unsupported bias/scale modifier on fused GLU"
                                                 : "missing or incompatible gate_desc on fused GLU");
            return lctx;
        }
    }
    if (up_desc.host == nullptr) {
        return lctx;
    }
    if (up_desc.cpu_ids_dev == nullptr && (!is_glu || gate_desc->cpu_ids_dev == nullptr)) {
        return lctx;
    }

    const uint32_t x_row_bytes = (ncols_x / QK8_1) * (uint32_t) sizeof(block_q8_1);
    const int max_jobs = moe_cpu_pool_max_jobs_for_shape(
            (int64_t) ncols_x, (int64_t) nrows_x, (int64_t) n_tok,
            nchannels_y <= 1u, /*for_glu_pair_lane=*/false);
    if (max_jobs <= 0 || x_row_bytes == 0u || x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES) {
        return lctx;
    }

    const size_t row_bytes          = moe_cpu_row_bytes_for_qtype(qt, (int) ncols_x);
    const size_t up_row_stride      = up_desc.host_pitch > 0 ? up_desc.host_pitch : row_bytes;
    const size_t gt_row_stride      = is_glu ? (gate_desc->host_pitch > 0 ? gate_desc->host_pitch : row_bytes) : 0;
    const size_t gt_host_bytes      = is_glu ? gate_desc->host_bytes : 0;
    const size_t gt_src_off         = is_glu ? gate_desc->src_off : 0;
    const int    gt_n_experts       = is_glu ? gate_desc->n_experts : 0;
    const void * gt_arena           = is_glu ? gate_desc->arena : nullptr;
    const void * gt_host            = is_glu ? gate_desc->host : nullptr;
    const void * gt_pool_base       = is_glu ? gate_desc->pool_base : nullptr;
    const size_t gt_pool_host_bytes = is_glu ? gate_desc->pool_host_bytes : 0;
    const int    gt_pool_slots      = is_glu ? gate_desc->pool_slots : 0;
    const moe_cpu_glu_op mapped_glu = is_glu ? map_ggml_glu(glu_op) : MOE_CPU_GLU_NONE;

    uint32_t op_id = 0u;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        bool found = false;
        for (size_t i = 0; i < st.ops.size(); ++i) {
            const moe_cpu_op_desc & d = st.ops[i];
            if (d.up_arena == up_desc.arena &&
                d.gate_arena == gt_arena &&
                d.up_host == up_desc.host &&
                d.gate_host == gt_host &&
                d.up_pool_base == up_desc.pool_base &&
                d.gate_pool_base == gt_pool_base &&
                d.up_host_bytes == up_desc.host_bytes &&
                d.up_pool_host_bytes == up_desc.pool_host_bytes &&
                d.up_src_off == up_desc.src_off &&
                d.up_row_stride == up_row_stride &&
                d.gate_host_bytes == gt_host_bytes &&
                d.gate_pool_host_bytes == gt_pool_host_bytes &&
                d.gate_src_off == gt_src_off &&
                d.gate_row_stride == gt_row_stride &&
                d.up_n_experts == up_desc.n_experts &&
                d.up_pool_slots == up_desc.pool_slots &&
                d.gate_n_experts == gt_n_experts &&
                d.gate_pool_slots == gt_pool_slots &&
                d.qtype == qt &&
                d.ncols_x == (int) ncols_x &&
                d.nrows_x == (int) nrows_x &&
                d.is_glu == is_glu &&
                d.glu_op == mapped_glu &&
                std::memcmp(&d.glu_limit, &glu_limit, sizeof(float)) == 0) {
                op_id = (uint32_t) i;
                found = true;
                break;
            }
        }
        if (!found) {
            moe_cpu_op_desc nd{};
            nd.up_arena             = up_desc.arena;
            nd.gate_arena           = gt_arena;
            nd.up_host              = up_desc.host;
            nd.gate_host            = gt_host;
            nd.up_pool_base         = up_desc.pool_base;
            nd.gate_pool_base       = gt_pool_base;
            nd.up_host_bytes        = up_desc.host_bytes;
            nd.up_pool_host_bytes   = up_desc.pool_host_bytes;
            nd.up_src_off           = up_desc.src_off;
            nd.up_row_stride        = up_row_stride;
            nd.gate_host_bytes      = gt_host_bytes;
            nd.gate_pool_host_bytes = gt_pool_host_bytes;
            nd.gate_src_off         = gt_src_off;
            nd.gate_row_stride      = gt_row_stride;
            nd.up_n_experts         = up_desc.n_experts;
            nd.up_pool_slots        = up_desc.pool_slots;
            nd.gate_n_experts       = gt_n_experts;
            nd.gate_pool_slots      = gt_pool_slots;
            nd.qtype                = qt;
            nd.ncols_x              = (int) ncols_x;
            nd.nrows_x              = (int) nrows_x;
            nd.glu_op               = mapped_glu;
            nd.glu_limit            = glu_limit;
            nd.is_glu               = is_glu;
            op_id                   = (uint32_t) st.ops.size();
            st.ops.push_back(nd);
        }
    }

    const cudaStream_t s = (cudaStream_t) stream;
    const bool capturing = stream_is_capturing(s);

    const uint32_t stride_ch_y_bytes  = stride_channel_y_blocks * (uint32_t) sizeof(block_q8_1);
    const uint32_t stride_col_y_bytes = stride_col_y_blocks     * (uint32_t) sizeof(block_q8_1);

    moe_cpu_pool_publish_kernel<<<1, 256, 0, s>>>(
            st.page_dev,
            op_id,
            is_glu ? 1u : 0u,
            up_desc.cpu_ids_dev,
            is_glu ? gate_desc->cpu_ids_dev : nullptr,
            (const uint8_t *) src1_q8_1,
            n_used,
            n_tok,
            nchannels_y,
            stride_ch_y_bytes,
            stride_col_y_bytes,
            x_row_bytes,
            nrows_x,
            (uint32_t) max_jobs);

    if (!capturing) {
        // Keep dispatcher hot and flush WDDM user-mode command buffer immediately (Pitfall P12).
        extend_hot_window(st, 5);
        st.wake_epoch.fetch_add(1u, std::memory_order_release);
        st.wake_cv.notify_one();
        wddm_flush_stream(s);
    }

    lctx.active    = true;
    lctx.is_glu    = is_glu;
    lctx.device    = dev;
    lctx.op_id     = op_id;
    lctx.capturing = capturing;
    return lctx;
}

void moe_cpu_pool_wait_and_accumulate(
        const moe_cpu_pool_launch_ctx &  lctx,
        float *                          dst,
        const float *                    x_bias,
        const float *                    x_scale,
        bool                             x_scale_channel_dst,
        uint32_t                         nrows_x,
        uint32_t                         nchannels_dst,
        uint32_t                         n_tok,
        uint32_t                         stride_channel_dst,
        uint32_t                         stride_col_dst,
        const moe_cpu_pool_fusion_args & fargs,
        void *                           stream) {
    if (!lctx.active || lctx.device < 0 || lctx.device >= GGML_CUDA_MAX_DEVICES ||
        dst == nullptr || stream == nullptr) {
        return;
    }
    moe_cpu_dev_state & st = g_devs_ptr()[lctx.device];
    if (st.page_dev == nullptr) {
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    // Bounded spin cap: RDNA s_sleep(16) pauses 16 * 64 = 1024 scalar cycles (~0.35-0.5 us at 2-3 GHz),
    // so 1,000,000 spins bounds wait time to ~350-500 ms (safely below Windows WDDM 2000 ms TDR).
    constexpr uint32_t kMaxGpuSpins = 1000000u;

    moe_cpu_pool_wait_acc_kernel<<<1, 256, 0, s>>>(
            st.page_dev,
            dst,
            lctx.is_glu ? nullptr : x_bias,
            (!lctx.is_glu && x_scale_channel_dst) ? x_scale : nullptr,
            nrows_x,
            nchannels_dst,
            n_tok,
            stride_channel_dst,
            stride_col_dst,
            fargs,
            kMaxGpuSpins);
}

void moe_cpu_pool_abort_waits(int device) {
    if (device < 0) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            abort_device_waits(d);
        }
    } else if (device < GGML_CUDA_MAX_DEVICES) {
        abort_device_waits(device);
    }
}

void moe_cpu_pool_forget_all(int device) {
    if (device < 0) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            release_and_teardown_device(d);
        }
        g_worker_pool_ref().shutdown();
    } else if (device < GGML_CUDA_MAX_DEVICES) {
        release_and_teardown_device(device);
        if (g_active_dev_count.load(std::memory_order_acquire) <= 0) {
            g_worker_pool_ref().shutdown();
        }
    }
}

void moe_cpu_pool_report() {
    moe_cpu_dev_state * devs = g_devs_ptr();
    int64_t tot_batches    = 0;
    int64_t tot_jobs       = 0;
    int64_t tot_bytes      = 0;
    int64_t tot_us         = 0;
    int64_t tot_updates    = 0;
    int64_t tot_timeouts   = 0;
    int64_t tot_overflows  = 0;
    int64_t tot_l2_reads   = 0;
    int64_t tot_host_reads = 0;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        tot_batches    += devs[d].stat_batches.load(std::memory_order_relaxed);
        tot_jobs       += devs[d].stat_jobs.load(std::memory_order_relaxed);
        tot_bytes      += devs[d].stat_bytes.load(std::memory_order_relaxed);
        tot_us         += devs[d].stat_us.load(std::memory_order_relaxed);
        tot_updates    += devs[d].stat_pcie_updates.load(std::memory_order_relaxed);
        tot_timeouts   += devs[d].stat_gpu_timeouts.load(std::memory_order_relaxed);
        tot_overflows  += devs[d].stat_gpu_overflows.load(std::memory_order_relaxed);
        tot_l2_reads   += devs[d].stat_l2_reads.load(std::memory_order_relaxed);
        tot_host_reads += devs[d].stat_host_reads.load(std::memory_order_relaxed);
        moe_cpu_doorbell_page * page = devs[d].page_host_atomic.load(std::memory_order_acquire);
        if (page != nullptr) {
            tot_timeouts  += (int64_t) page->gpu_timeouts;
            tot_overflows += (int64_t) page->gpu_overflows;
        }
    }
    if (tot_jobs <= 0 && tot_timeouts <= 0 && tot_overflows <= 0) {
        return;
    }
    const double  mib       = (double) tot_bytes / (1024.0 * 1024.0);
    const double  ms        = (double) tot_us / 1000.0;
    const double  gbs       = tot_us > 0 ? ((double) tot_bytes / ((double) tot_us * 1e-6)) / 1e9 : 0.0;
    const int64_t tot_reads = tot_l2_reads + tot_host_reads;
    const double  l2_pct    = tot_reads > 0 ? (100.0 * (double) tot_l2_reads / (double) tot_reads) : 0.0;
    GGML_LOG_INFO("moe_cpu_pool: batches=%lld jobs=%lld weight_read=%.1f MiB time=%.1f ms (%.1f GB/s) "
                  "l2_ram=%lld/%lld (%.1f%%) l2_only=%s pcie_frac_updates=%lld gpu_timeouts=%lld "
                  "gpu_overflows=%lld avx2=%s\n",
                  (long long) tot_batches, (long long) tot_jobs, mib, ms, gbs,
                  (long long) tot_l2_reads, (long long) tot_reads, l2_pct,
                  get_env_config().l2_only ? "on" : "off",
                  (long long) tot_updates, (long long) tot_timeouts, (long long) tot_overflows,
                  use_avx2_runtime() ? "yes" : "scalar");
}
