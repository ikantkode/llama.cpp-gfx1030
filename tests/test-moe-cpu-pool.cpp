// Model-free Release-active unit, exactness, and concurrency test suite for
// Phase 1 Pageable-RAM AVX2/AVX-512 CPU-Miss Expert Pool:
//   - ggml/src/ggml-cuda/moe-cpu-pool-plan.h
//   - ggml/src/ggml-cuda/moe-cpu-pool-kernels.h
//
// Zero GPU/HIP runtime required. Uses Release-active CHECK() macros (never plain assert())
// and includes an explicit negative falsification mode (--falsify or TEST_MOE_CPU_POOL_FALSIFY=1)
// that must exit non-zero (RC=1) under -DNDEBUG.

// Simulate ROCm vendors/hip.h host pass (__CUDA_ARCH__ 1300 + __HIP_PLATFORM_AMD__ without
// __HIP_DEVICE_COMPILE__ or GGML_IS_DEVICE_COMPILE) so the AVX2 host-pass guard is tested live.
#ifndef __CUDA_ARCH__
#  define __CUDA_ARCH__ 1300
#  define TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH 1
#endif
#ifndef __HIP_PLATFORM_AMD__
#  define __HIP_PLATFORM_AMD__ 1
#  define TEST_MOE_CPU_POOL_UNDEF_HIP_AMD 1
#endif
#include "../ggml/src/ggml-cuda/moe-cpu-pool-plan.h"
#include "../ggml/src/ggml-cuda/moe-cpu-pool-kernels.h"
#ifdef TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH
#  undef __CUDA_ARCH__
#  undef TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH
#endif
#ifdef TEST_MOE_CPU_POOL_UNDEF_HIP_AMD
#  undef __HIP_PLATFORM_AMD__
#  undef TEST_MOE_CPU_POOL_UNDEF_HIP_AMD
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
static_assert(MOE_CPU_POOL_COMPILED_AVX2 == 1,
              "HIP host-pass simulation (__CUDA_ARCH__=1300 + __HIP_PLATFORM_AMD__=1) must compile AVX2+FMA");
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

static bool read_env_flag(const char * name) {
#if defined(_MSC_VER)
    char * buf = nullptr;
    size_t len = 0;
    bool on = false;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        on = (std::atoi(buf) != 0);
        std::free(buf);
    }
    return on;
#else
    const char * v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
#endif
}

// Release-active assertion macro (compiles and executes identically under -DNDEBUG).
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static uint32_t float_to_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t float_ulp_diff(float a, float b) noexcept {
    if (a == b) {
        return 0u;
    }
    if (std::isnan(a) || std::isnan(b)) {
        return 0xFFFFFFFFu;
    }
    int32_t ia = (int32_t) float_to_u32(a);
    int32_t ib = (int32_t) float_to_u32(b);
    if (ia < 0) {
        ia = (int32_t) (0x80000000u - (uint32_t) ia);
    }
    if (ib < 0) {
        ib = (int32_t) (0x80000000u - (uint32_t) ib);
    }
    const int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

// IEEE-754 binary32 -> binary16 encoder (round-to-nearest-even) for generating test blocks.
static uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = float_to_u32(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 128) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t he = (uint32_t) (exp + 15);
        const uint32_t hm = mant >> 13;
        const uint32_t r  = mant & 0x1FFFu;
        uint32_t out = sign | (he << 10) | hm;
        if (r > 0x1000u || (r == 0x1000u && (hm & 1u))) {
            ++out;
        }
        return (uint16_t) out;
    }
    if (exp >= -24) {
        const uint32_t shift = (uint32_t) (-14 - exp);
        const uint32_t m     = (0x00800000u | mant) >> (shift + 13);
        return (uint16_t) (sign | m);
    }
    return (uint16_t) sign;
}

// =================================================================================================
// Standalone Exact GPU vecdotq.cuh Reference Mirror (RDNA4 gfx1201 mul_mat_vec_q_moe)
// =================================================================================================

static int32_t ref_dp4a_s8(uint32_t a, uint32_t b, int32_t c) noexcept {
    int32_t acc = c;
    for (int k = 0; k < 4; ++k) {
        const int8_t va = (int8_t) ((a >> (8 * k)) & 0xFFu);
        const int8_t vb = (int8_t) ((b >> (8 * k)) & 0xFFu);
        acc += (int32_t) va * (int32_t) vb;
    }
    return acc;
}

static uint32_t ref_ld32(const void * p, int word_idx) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, (const uint8_t *) p + (size_t) word_idx * 4u, 4u);
    return v;
}

static float ref_warp_reduce_sum_32(float lanes[32]) noexcept {
    float cur[32];
    for (int i = 0; i < 32; ++i) {
        cur[i] = lanes[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float next[32];
        for (int i = 0; i < 32; ++i) {
            next[i] = cur[i] + cur[i ^ offset];
        }
        for (int i = 0; i < 32; ++i) {
            cur[i] = next[i];
        }
    }
    return cur[0];
}

// Exact mirror of vecdotq.cuh vec_dot_q8_0_q8_1_moe (VDR=4, QI=8, qi/vdr=2, n_groups=16) + warp_reduce_sum.
static float gpu_ref_q8_0_q8_1(const moe_cpu_block_q8_0 * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int kqs = 4 * (lane % 2);
        const int grp = lane / 2;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 16) {
            int32_t sumi = 0;
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = ref_ld32(bx[kbx].qs, kqs + i);
                const uint32_t u = ref_ld32(by[kbx].qs, kqs + i);
                sumi = ref_dp4a_s8(v, u, sumi);
            }
            const float d0 = moe_cpu_f16_to_f32(bx[kbx].d);
            const float d1 = moe_cpu_f16_to_f32(by[kbx].d);
            acc += (d0 * d1) * (float) sumi;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_q4_K_q8_1_vdr4 (VDR=4, QI=32, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_q4_K_q8_1(const moe_cpu_block_q4_K * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int iqs = 4 * (lane % 8);
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_q4_K * bq4 = bx + kbx;
            const moe_cpu_block_q8_1 * bq8 = by + kbx * 8;
            const int bq8_offset = 2 * ((iqs / 2) / 4);
            const int i8         = (iqs / 2) % 4;
            const uint8_t * q4p  = bq4->qs + 16 * bq8_offset + 4 * i8;
            const uint32_t v[4]  = { ref_ld32(q4p, 0), ref_ld32(q4p, 4), ref_ld32(q4p, 1), ref_ld32(q4p, 5) };

            uint16_t scales16[6];
            std::memcpy(scales16, bq4->scales, 12);
            uint16_t aux[2];
            const int j = bq8_offset / 2;
            if (j < 2) {
                aux[0] = (uint16_t) (scales16[j + 0] & 0x3F3Fu);
                aux[1] = (uint16_t) (scales16[j + 2] & 0x3F3Fu);
            } else {
                aux[0] = (uint16_t) (((scales16[j + 2] >> 0) & 0x0F0Fu) | ((scales16[j - 2] & 0xC0C0u) >> 2));
                aux[1] = (uint16_t) (((scales16[j + 2] >> 4) & 0x0F0Fu) | ((scales16[j - 0] & 0xC0C0u) >> 2));
            }
            const uint8_t sc[2] = { (uint8_t) (aux[0] & 0xFFu), (uint8_t) (aux[0] >> 8) };
            const uint8_t m[2]  = { (uint8_t) (aux[1] & 0xFFu), (uint8_t) (aux[1] >> 8) };
            const float d8[2]   = { moe_cpu_f16_to_f32(bq8[bq8_offset + 0].d),
                                    moe_cpu_f16_to_f32(bq8[bq8_offset + 1].d) };

            uint32_t u[8];
            for (int i = 0; i < 4; ++i) {
                const moe_cpu_block_q8_1 * bq8i = bq8 + bq8_offset + (i & 1);
                u[2 * i + 0] = ref_ld32(bq8i->qs, i8 + (i >> 1) + 0);
                u[2 * i + 1] = ref_ld32(bq8i->qs, i8 + (i >> 1) + 4);
            }
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0i  = (v[2 * (i >> 1)]     >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const uint32_t v1i  = (v[2 * (i >> 1) + 1] >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const int32_t  dot1 = ref_dp4a_s8(v1i, u[2 * i + 1], ref_dp4a_s8(v0i, u[2 * i + 0], 0));
                const int32_t  dot2 = ref_dp4a_s8(0x01010101u, u[2 * i + 1], ref_dp4a_s8(0x01010101u, u[2 * i + 0], 0));
                sumf_d = std::fmaf(d8[i & 1], (float) (dot1 * (int32_t) sc[i & 1]), sumf_d);
                sumf_m = std::fmaf(d8[i & 1], (float) (dot2 * (int32_t) m[i & 1]),  sumf_m);
            }
            const float dm_d = moe_cpu_f16_to_f32(bq4->d);
            const float dm_m = moe_cpu_f16_to_f32(bq4->dmin);
            acc += std::fmaf(dm_d, sumf_d, -(dm_m * sumf_m));
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_q6_K_q8_1_vdr2 (VDR=2, QI=32, qi/vdr=16, n_groups=2) + warp_reduce_sum.
static float gpu_ref_q6_K_q8_1(const moe_cpu_block_q6_K * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int iqs = 2 * (lane % 16);
        const int grp = lane / 16;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 2) {
            const moe_cpu_block_q6_K * bq6 = bx + kbx;
            const moe_cpu_block_q8_1 * bq8 = by + kbx * 8;
            const int bq8_offset   = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int vh_shift     = 2 * ((iqs % 16) / 8);
            const int vh_idx       = 8 * (iqs / 16) + (iqs % 8);
            const int i8           = iqs % 8;

            const uint32_t vl0 = ref_ld32(bq6->ql, iqs);
            const uint32_t vl1 = ref_ld32(bq6->ql, iqs + 1);
            const uint32_t vh0 = ref_ld32(bq6->qh, vh_idx)     >> vh_shift;
            const uint32_t vh1 = ref_ld32(bq6->qh, vh_idx + 1) >> vh_shift;

            const int8_t * scales = bq6->scales + scale_offset;
            const uint32_t u[4] = {
                ref_ld32(bq8[bq8_offset + 0].qs, i8),
                ref_ld32(bq8[bq8_offset + 2].qs, i8),
                ref_ld32(bq8[bq8_offset + 0].qs, i8 + 1),
                ref_ld32(bq8[bq8_offset + 2].qs, i8 + 1),
            };
            const float d8[2] = {
                moe_cpu_f16_to_f32(bq8[bq8_offset + 0].d),
                moe_cpu_f16_to_f32(bq8[bq8_offset + 2].d),
            };

            float sumf = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int32_t  sc  = (int32_t) scales[4 * (i & 1)];
                const uint32_t vl  = (i < 2) ? vl0 : vl1;
                const uint32_t vh  = (i < 2) ? vh0 : vh1;
                const uint32_t vil = (vl >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh >> (4 * (i & 1))) << 4) & 0x30303030u;
                uint32_t vi = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t raw = (uint8_t) (((vil | vih) >> (8 * b)) & 0xFFu);
                    const int8_t  sv  = (int8_t) ((int) raw - 32);
                    vi |= ((uint32_t) (uint8_t) sv) << (8 * b);
                }
                const int32_t dp = ref_dp4a_s8(vi, u[i], 0);
                sumf = std::fmaf(d8[i & 1], (float) (dp * sc), sumf);
            }
            acc += moe_cpu_f16_to_f32(bq6->d) * sumf;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

static uint32_t ref_apply_ksigns(uint32_t grid4, uint8_t signs4) noexcept {
    uint32_t out = 0;
    for (int b = 0; b < 4; ++b) {
        const int8_t raw = (int8_t) ((grid4 >> (8 * b)) & 0xFFu);
        const int8_t sv  = ((signs4 >> b) & 1u) ? (int8_t) (-raw) : raw;
        out |= ((uint32_t) (uint8_t) sv) << (8 * b);
    }
    return out;
}

// Exact mirror of vecdotq.cuh vec_dot_iq3_s_q8_1 (VDR=2, QI=16, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_iq3_s_q8_1(const moe_cpu_block_iq3_s * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g   = lane % 8;
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_iq3_s * bq3 = bx + kbx;
            const moe_cpu_block_q8_1  * bq8 = by + kbx * 8 + g;
            const uint32_t  qh    = bq3->qh[g];
            const uint8_t * qsp   = bq3->qs + 8 * g;
            const uint8_t * sgp   = bq3->signs + 4 * g;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx0 = (uint32_t) qsp[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t idx1 = (uint32_t) qsp[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
                const uint32_t g0   = moe_cpu_iq3s_grid[idx0];
                const uint32_t g1   = moe_cpu_iq3s_grid[idx1];
                const uint8_t  sg   = sgp[l];
                const uint32_t v0   = ref_apply_ksigns(g0, (uint8_t) (sg & 0x0Fu));
                const uint32_t v1   = ref_apply_ksigns(g1, (uint8_t) (sg >> 4));
                sumi = ref_dp4a_s8(v0, ref_ld32(bq8->qs, 2 * l + 0), sumi);
                sumi = ref_dp4a_s8(v1, ref_ld32(bq8->qs, 2 * l + 1), sumi);
            }
            const int32_t ls = 1 + 2 * (int32_t) ((bq3->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
            acc += moe_cpu_f16_to_f32(bq3->d) * moe_cpu_f16_to_f32(bq8->d) * (float) (sumi * ls);
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_iq2_s_q8_1 (VDR=2, QI=16, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_iq2_s_q8_1(const moe_cpu_block_iq2_s * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g   = lane % 8;
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_iq2_s * bq2 = bx + kbx;
            const moe_cpu_block_q8_1  * bq8 = by + kbx * 8 + g;
            const uint32_t  qh  = bq2->qh[g];
            const uint8_t * qsp = bq2->qs + 4 * g;
            const uint8_t * sgp = bq2->qs + 32 + 4 * g;
            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = (uint32_t) qsp[l] | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = moe_cpu_iq2s_grid[idx];
                const uint32_t g0  = (uint32_t) (g64 & 0xFFFFFFFFull);
                const uint32_t g1  = (uint32_t) (g64 >> 32);
                const uint8_t  sg  = sgp[l];
                const uint32_t v0  = ref_apply_ksigns(g0, (uint8_t) (sg & 0x0Fu));
                const uint32_t v1  = ref_apply_ksigns(g1, (uint8_t) (sg >> 4));
                int32_t dp = ref_dp4a_s8(v0, ref_ld32(bq8->qs, 2 * l + 0), 0);
                dp         = ref_dp4a_s8(v1, ref_ld32(bq8->qs, 2 * l + 1), dp);
                if (l < 2) {
                    sumi0 += dp;
                } else {
                    sumi1 += dp;
                }
            }
            const int32_t ls0  = (int32_t) (bq2->scales[g] & 0x0Fu);
            const int32_t ls1  = (int32_t) (bq2->scales[g] >> 4);
            const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            acc += moe_cpu_f16_to_f32(bq2->d) * moe_cpu_f16_to_f32(bq8->d) * (float) sumi;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// =================================================================================================
// Test 1: Planner, Kill Switch, Dormancy, Commit Floor, Threads, Calibrator, Partitioner & #629 GLU
// =================================================================================================

static void test_planner_and_calibrator() {
    // Default cores-1 policy capped at max_auto=12 (explicit env still overrides up to 256).
    CHECK(moe_cpu_pool_default_threads(1)  == 1);
    CHECK(moe_cpu_pool_default_threads(2)  == 1);
    CHECK(moe_cpu_pool_default_threads(8)  == 7);
    CHECK(moe_cpu_pool_default_threads(12) == 11);
    CHECK(moe_cpu_pool_default_threads(13) == 12);
    CHECK(moe_cpu_pool_default_threads(16) == 12);
    CHECK(moe_cpu_pool_default_threads(20) == 12);
    CHECK(moe_cpu_pool_default_threads(32) == 12);

    // Env parser: kill switch, auto, force, threads, pcie_frac, min_commit.
    {
        const moe_cpu_pool_config c0 = moe_cpu_pool_parse_config("0", nullptr, nullptr, nullptr, 16);
        CHECK(c0.mode == MOE_CPU_POOL_OFF);
        CHECK(c0.threads == 12);
        CHECK(!c0.pcie_frac_explicit);

        const moe_cpu_pool_config coff = moe_cpu_pool_parse_config("off", "0.35", "16", "4096", 20);
        CHECK(coff.mode == MOE_CPU_POOL_OFF);
        CHECK(coff.threads == 16 && coff.threads_explicit);
        CHECK(coff.pcie_frac_explicit && std::fabs(coff.explicit_pcie_frac - 0.35) < 1e-9);
        CHECK(coff.min_commit_mib == 4096);

        // Default is OFF (opt-in feature); an explicit `auto`/`default` selects AUTO.
        const moe_cpu_pool_config cdef = moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16);
        CHECK(cdef.mode == MOE_CPU_POOL_OFF);
        CHECK(cdef.threads == 12);
        const moe_cpu_pool_config cauto = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        CHECK(cauto.mode == MOE_CPU_POOL_AUTO);
        CHECK(cauto.threads == 12);

        const moe_cpu_pool_config cforce = moe_cpu_pool_parse_config("1", "0.20", "8", nullptr, 16);
        CHECK(cforce.mode == MOE_CPU_POOL_FORCE);
        CHECK(cforce.threads == 8);
        CHECK(cforce.pcie_frac_explicit && std::fabs(cforce.explicit_pcie_frac - 0.20) < 1e-9);

        const moe_cpu_pool_config ccap = moe_cpu_pool_parse_config("1", nullptr, "300", nullptr, 20);
        CHECK(ccap.threads == 256 && ccap.threads_explicit);
    }

    // Activation: dormant at 100%-VRAM / hit_rate >= 99% / kill switch / low commit / unsupported IQ3_S.
    {
        moe_cpu_pool_activation_input in{};
        in.cfg                   = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        in.n_overflow_tables     = 0;
        in.vram_residency_frac   = 1.0;
        in.link_gbs              = 28.3;
        in.commit_headroom_bytes = (int64_t) 16 << 30;
        in.qtype                 = MOE_CPU_QTYPE_Q4_K;
        const auto p100 = moe_cpu_pool_plan_activation(in);
        CHECK(p100.dormant && !p100.enabled && p100.worker_threads == 0);

        // 99.1% VRAM residency -> dormant.
        in.n_overflow_tables   = 4;
        in.vram_residency_frac = 0.991;
        const auto p99 = moe_cpu_pool_plan_activation(in);
        CHECK(p99.dormant && !p99.enabled && p99.worker_threads == 0);

        // Overflow (55% VRAM) but runtime hit_rate >= 99% with >= 1000 samples -> dormant in AUTO.
        in.vram_residency_frac = 0.55;
        in.runtime_hit_rate    = 0.992;
        in.runtime_accesses    = 5000;
        const auto phit = moe_cpu_pool_plan_activation(in);
        CHECK(phit.dormant && !phit.enabled);

        // Same overflow with hit_rate 88% -> ACTIVE!
        in.runtime_hit_rate = 0.88;
        const auto pact = moe_cpu_pool_plan_activation(in);
        CHECK(!pact.dormant && pact.enabled && pact.self_calibrate);
        CHECK(pact.worker_threads == 12);
        CHECK(pact.initial_pcie_frac >= 0.10 && pact.initial_pcie_frac <= 0.95);

        // Exact legacy kill switch: MOE_CPU_MISS_POOL=0 -> dormant even on heavy overflow.
        in.cfg.mode = MOE_CPU_POOL_OFF;
        const auto poff = moe_cpu_pool_plan_activation(in);
        CHECK(poff.dormant && !poff.enabled && poff.worker_threads == 0);
        in.cfg.mode = MOE_CPU_POOL_AUTO;

        // Low pageable-RAM commit headroom (< 2 GiB) -> dormant (no Windows pagefile thrash).
        in.commit_headroom_bytes = (int64_t) 512 << 20;
        const auto pmem = moe_cpu_pool_plan_activation(in);
        CHECK(pmem.dormant && !pmem.enabled);
        in.commit_headroom_bytes = (int64_t) 16 << 30;

        // Phase 2: IQ3_S and IQ2_S are supported and activate cleanly.
        CHECK(moe_cpu_pool_qtype_supported(MOE_CPU_QTYPE_IQ3_S));
        CHECK(moe_cpu_pool_qtype_supported(MOE_CPU_QTYPE_IQ2_S));
        CHECK(moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ3_S, 256) == 110u);
        CHECK(moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ2_S, 256) == 82u);
        in.qtype = MOE_CPU_QTYPE_IQ3_S;
        const auto piq3 = moe_cpu_pool_plan_activation(in);
        CHECK(!piq3.dormant && piq3.enabled);
        in.qtype = MOE_CPU_QTYPE_IQ2_S;
        const auto piq2 = moe_cpu_pool_plan_activation(in);
        CHECK(!piq2.dormant && piq2.enabled);

        // Unsupported quant -> dormant.
        in.qtype = MOE_CPU_QTYPE_UNSUPPORTED;
        const auto piq = moe_cpu_pool_plan_activation(in);
        CHECK(piq.dormant && !piq.enabled);
    }

    // Dynamic pcie_frac calibrator (multi-GPU per-device isolation).
    {
        moe_cpu_pool_calibrator cal_dev0;
        moe_cpu_pool_calibrator cal_dev1;

        moe_cpu_pool_activation_input in{};
        in.cfg                 = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        in.n_overflow_tables   = 72;
        in.vram_residency_frac = 0.55;
        in.runtime_hit_rate    = 0.88;
        in.link_gbs            = 28.3;
        in.qtype               = MOE_CPU_QTYPE_Q4_K;
        const auto plan = moe_cpu_pool_plan_activation(in);

        cal_dev0.configure(plan, 28.3, /*force_cpu_on=*/false);
        cal_dev1.configure(plan, 28.3, /*force_cpu_on=*/false);

        // Dev 0: fast CPU pool (~50 GB/s: 2 MB blob in 40 us -> 4 blobs = 8 MB in 160 us) -> hybrid share ~0.25!
        double updated0 = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_dev0.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                updated0 = u;
            }
        }
        CHECK(!cal_dev0.dma_won());
        CHECK(cal_dev0.enabled());
        CHECK(cal_dev0.current_pcie_frac() >= 0.15 && cal_dev0.current_pcie_frac() <= 0.35);
        CHECK(cal_dev0.last_cpu_gbs() > 45.0 && cal_dev0.last_cpu_gbs() < 55.0);
        (void) updated0;

        // Dev 1: slow CPU pool (~10 GB/s: 8 MB in 800 us) vs 28.3 GB/s PCIe on narrow batch -> DMA wins (1.0)!
        double updated1 = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_dev1.observe(/*elapsed_us=*/800.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                updated1 = u;
            }
        }
        CHECK(updated1 == 1.0);
        CHECK(cal_dev1.dma_won());
        CHECK(!cal_dev1.enabled());
        // Dev 0 unaffected by Dev 1 (multi-GPU isolation).
        CHECK(cal_dev0.enabled() && !cal_dev0.dma_won());

        // Reset restores clean dormant state (moe_cache_forget_all parity).
        cal_dev0.reset();
        CHECK(cal_dev0.dormant() && !cal_dev0.enabled() && cal_dev0.updates() == 0);
    }

    // Partitioner, negative-id masking, unsupported quant fallback, and #629 mmvq_glu pair reconciliation.
    {
        const int32_t raw[10]  = {  5, 12, -1, 33, 44, 55, 66, 77, 88, 99 };
        const int32_t vram[10] = {  0, -1, -1,  3, -1, -1, -1,  7, -1, -1 };
        const int32_t cold[10] = { -1, 512, -1, -1, -1, 555, 566, -1, -1, 599 };
        int32_t gpu_rm[10];
        int32_t cpu_id[10];

        // Unsupported quant (IQ3_S) -> 0 CPU misses!
        const auto ru = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_UNSUPPORTED, 0.25, 6, gpu_rm, cpu_id);
        CHECK(ru.n_cpu_misses == 0);
        CHECK(ru.n_vram_hits == 3);
        CHECK(ru.n_neg_ids == 1);
        for (int i = 0; i < 10; ++i) {
            CHECK(cpu_id[i] == -1);
        }

        // Q4_K active with pcie_frac=0.25, max_cpu_jobs=4:
        // Total misses = 6 (indices 1,4,5,6,8,9); 2 have no cold_id (4,8 -> prioritized to CPU!).
        const auto rq = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.25, 4, gpu_rm, cpu_id);
        CHECK(rq.n_vram_hits == 3);
        CHECK(rq.n_neg_ids == 1);
        CHECK(rq.n_cpu_misses == 4);
        CHECK(rq.n_pcie_misses == 2);
        CHECK(!rq.need_gpu_fill);
        CHECK(gpu_rm[2] == -1 && cpu_id[2] == -1);  // negative router id untouched
        CHECK(cpu_id[4] == 44 && gpu_rm[4] == -1);  // non-cold miss prioritized to CPU
        CHECK(cpu_id[8] == 88 && gpu_rm[8] == -1);  // non-cold miss prioritized to CPU
        for (int i = 0; i < 10; ++i) {
            CHECK(!(gpu_rm[i] >= 0 && cpu_id[i] >= 0));  // never double-computed!
        }

        // #629 fused mmvq_glu pair reconciliation: up misses at {4, 8}, gate misses at {1, 8} -> union {1, 4, 8} = 3!
        int32_t up_gpu[10]   = { 0, 11, -1, 3, -1, 555, 566, 7, -1, 599 };
        int32_t up_cpu[10]   = { -1, -1, -1, -1, 44, -1, -1, -1, 88, -1 };
        int32_t gate_gpu[10] = { 0, -1, -1, 3, 24, 555, 566, 7, -1, 599 };
        int32_t gate_cpu[10] = { -1, 12, -1, -1, -1, -1, -1, -1, 88, -1 };
        int32_t pair_cpu[10];
        const int n_pair = moe_cpu_pool_glu_pair_reconcile(up_cpu, gate_cpu, up_gpu, gate_gpu, pair_cpu, 10, 6);
        CHECK(n_pair == 3);
        CHECK(up_gpu[1] == -1 && gate_gpu[1] == -1 && pair_cpu[1] == 12);
        CHECK(up_gpu[4] == -1 && gate_gpu[4] == -1 && pair_cpu[4] == 44);
        CHECK(up_gpu[8] == -1 && gate_gpu[8] == -1 && pair_cpu[8] == 88);
        CHECK(up_gpu[2] == -1 && gate_gpu[2] == -1 && pair_cpu[2] == -1);
        CHECK(up_gpu[0] == 0  && gate_gpu[0] == 0  && pair_cpu[0] == -1);

        // Page capacity guarantee for gate+up pair vs down.
        const int cap_gu_640  = moe_cpu_pool_max_jobs_for_shape(2560, 640, 4, true, true);
        const int cap_tot_640 = moe_cpu_pool_max_jobs_for_shape(2560, 640, 4, true, false);
        CHECK(cap_gu_640 > 0 && cap_gu_640 * 2 <= cap_tot_640);
        const int cap_dn_2560 = moe_cpu_pool_max_jobs_for_shape(512, 2560, 4, false, false);
        CHECK(cap_dn_2560 == 3);  // 3 * 2560 = 7680 <= 8192 floats
        CHECK(moe_cpu_pool_max_jobs_for_shape(512, 16384, 1, false, false) == 0);  // > 32 KiB safely declined

        // P1-4: Broadcast MUL_MAT_ID (nchannels_y > 1) planner vs publisher cap invariant.
        // Conservative planner uses shared_x_across_slots=false (since nchannels_y is unknown at
        // partition time), so for ncols_x=4096, nrows_x=256, n_tok=1, n_used=8, nchannels_y=4:
        // x_row_bytes = (4096/32)*36 = 4608 B -> max unique X rows in 24576 B = 5.
        // Planner cap (conservative, per-lane GLU) = 2 (union <= 4) <= publisher cap (5)!
        const int planner_bcast_gu = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/false, /*for_glu_pair_lane=*/true);
        const int planner_bcast_dn = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/false, /*for_glu_pair_lane=*/false);
        const int pub_bcast_cap    = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/(4 <= 1), /*for_glu_pair_lane=*/false);
        CHECK(pub_bcast_cap == 5);
        CHECK(planner_bcast_dn == 5 && planner_bcast_dn <= pub_bcast_cap);
        CHECK(planner_bcast_gu == 2 && planner_bcast_gu * 2 <= pub_bcast_cap);

        // P2-1: glu_pair_reconcile rejects mismatched raw ids (ue != ge) and overflow (> max_pair_jobs).
        int32_t bad_up_cpu[4]   = { 10, -1, -1, -1 };
        int32_t bad_gate_cpu[4] = { 11, -1, -1, -1 };
        int32_t bad_up_gpu[4]   = { -1, 1, 2, 3 };
        int32_t bad_gate_gpu[4] = { -1, 1, 2, 3 };
        int32_t bad_pair[4]     = {};
        CHECK(moe_cpu_pool_glu_pair_reconcile(bad_up_cpu, bad_gate_cpu, bad_up_gpu, bad_gate_gpu, bad_pair, 4, 4) == -1);
    }

    // P3-1: Env parser trailing whitespace trimming & malformed suffix rejection.
    {
        const moe_cpu_pool_config c_off1 = moe_cpu_pool_parse_config("off ", "auto\t", " 12 \n", " 4096 \t", 16);
        CHECK(c_off1.mode == MOE_CPU_POOL_OFF);
        CHECK(!c_off1.pcie_frac_explicit);
        CHECK(c_off1.threads == 12 && c_off1.threads_explicit);
        CHECK(c_off1.min_commit_mib == 4096);

        const moe_cpu_pool_config c_off2 = moe_cpu_pool_parse_config("0\t", " 0.35 \r\n", "8  ", " 0 ", 16);
        CHECK(c_off2.mode == MOE_CPU_POOL_OFF);
        CHECK(c_off2.pcie_frac_explicit && std::fabs(c_off2.explicit_pcie_frac - 0.35) < 1e-9);
        CHECK(c_off2.threads == 8 && c_off2.threads_explicit);
        CHECK(c_off2.min_commit_mib == 0);

        const moe_cpu_pool_config c_on = moe_cpu_pool_parse_config("  1 \r\n", "  auto  ", "4abc", "1024x", 16);
        CHECK(c_on.mode == MOE_CPU_POOL_FORCE);
        CHECK(!c_on.pcie_frac_explicit);
        CHECK(!c_on.threads_explicit && c_on.threads == 12);
        CHECK(c_on.min_commit_mib == 2048);

        const moe_cpu_pool_config c_auto = moe_cpu_pool_parse_config(" AUTO\t\n", nullptr, nullptr, nullptr, 16);
        CHECK(c_auto.mode == MOE_CPU_POOL_AUTO);
    }

    // P2-4: Commit headroom boundary check (below / exact / above min_commit_mib).
    {
        moe_cpu_pool_activation_input in{};
        in.cfg                 = moe_cpu_pool_parse_config("auto", nullptr, nullptr, "2048", 16);
        in.n_overflow_tables   = 24;
        in.vram_residency_frac = 0.50;
        in.link_gbs            = 25.0;
        in.discrete_gpu        = true;
        in.qtype               = MOE_CPU_QTYPE_Q4_K;

        in.commit_headroom_bytes = (int64_t) (2048LL << 20) - 1;
        CHECK(moe_cpu_pool_plan_activation(in).dormant);

        in.commit_headroom_bytes = (int64_t) (2048LL << 20);
        CHECK(!moe_cpu_pool_plan_activation(in).dormant);
        CHECK(moe_cpu_pool_plan_activation(in).enabled);
    }

    // P3-3: Wide-batch calibrator guard (active_rows > batch_dma_max_rows never drops CPU to DMA-only).
    {
        moe_cpu_pool_activation_plan plan{};
        plan.dormant           = false;
        plan.enabled           = true;
        plan.self_calibrate    = true;
        plan.initial_pcie_frac = 0.25;
        plan.worker_threads    = 15;

        const moe_cpu_pool_thresholds thr_local{};
        moe_cpu_pool_calibrator cal_wide;
        cal_wide.configure(plan, /*link_gbs=*/30.0, /*force_cpu_on=*/false, thr_local);
        for (int w = 0; w < 12; ++w) {
            // Slow CPU (10 GB/s) vs fast link (30 GB/s), but active_rows=8 > batch_dma_max_rows(4):
            // must stay hybrid (NOT jump to DMA-only)!
            (void) cal_wide.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/10.0e6, /*jobs=*/4, /*active_rows=*/8);
        }
        CHECK(!cal_wide.dma_won());
        CHECK(cal_wide.enabled());
        CHECK(cal_wide.current_pcie_frac() < 1.0);

        moe_cpu_pool_calibrator cal_narrow;
        cal_narrow.configure(plan, /*link_gbs=*/30.0, /*force_cpu_on=*/false);
        for (int w = 0; w < 12; ++w) {
            // Same speed, but narrow decode active_rows=1 <= batch_dma_max_rows(4): DMA wins!
            (void) cal_narrow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/10.0e6, /*jobs=*/4, /*active_rows=*/1);
        }
        CHECK(cal_narrow.dma_won());
        CHECK(!cal_narrow.enabled());
        CHECK(cal_narrow.current_pcie_frac() == 1.0);
    }

    // R3 P1-1 & P2-1: Runtime dormancy threshold-crossing pass with pr.n_cpu_misses > 0 AND
    // GPU-side doorbell fault must NOT commit -1 GPU masks!
    {
        const moe_cpu_pool_thresholds thr{};
        // Just below min_hit_samples (999/999) -> still active, partition commits.
        CHECK(!moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, 999, 999, thr));

        // Threshold-crossing pass: 993 hits before + (7 hits + 1 CPU miss) = 1000 hits / 1001 acc (99.9% >= 99%).
        // Partition produced pr.n_cpu_misses == 1, dormancy flips -> still_active == false -> MUST NOT commit!
        const bool enters_dormant = moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, 1000, 1001, thr);
        CHECK(enters_dormant);
        const bool still_active_after_flip = !enters_dormant;
        CHECK(!moe_cpu_pool_should_commit_partition_plan(still_active_after_flip, /*device_faulted=*/false, /*n_cpu_misses=*/1));

        // FORCE mode ignores runtime hit-rate dormancy and keeps committing.
        CHECK(!moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_FORCE, 1000, 1001, thr));
        CHECK(moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/false, /*n_cpu_misses=*/1));

        // P2-1: Visible GPU-side doorbell fault (failed_flag == 1) prevents committing any next-pass mask.
        CHECK(!moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/true, /*n_cpu_misses=*/2));
        // Zero CPU misses also never commits.
        CHECK(!moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/false, /*n_cpu_misses=*/0));
    }

    // R4 Bug #1: Verify HIP host-pass (__CUDA_ARCH__=1300 + __HIP_PLATFORM_AMD__=1) compiled AVX2+FMA.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
    const volatile int compiled_avx2 = MOE_CPU_POOL_COMPILED_AVX2;
    CHECK(compiled_avx2 == 1);
#endif

    // R4 Bug #2: Calibrator with initial link_gbs == 0.0 must not burn updates_ or stop calibrating,
    // and must calibrate cleanly once set_link_gbs(16.9) is called.
    {
        moe_cpu_pool_activation_plan plan{};
        plan.dormant           = false;
        plan.enabled           = true;
        plan.self_calibrate    = true;
        plan.initial_pcie_frac = 0.25;
        plan.worker_threads    = 15;

        // Case A: slow CPU (9.5 GB/s < 16.9 GB/s link) -> dma_won() == true, pcie_frac == 1.0.
        moe_cpu_pool_calibrator cal_slow;
        cal_slow.configure(plan, /*link_gbs=*/0.0, /*force_cpu_on=*/false);
        CHECK(cal_slow.link_gbs() == 0.0);
        for (int w = 0; w < 72; ++w) {
            const double u = cal_slow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/9.5e6, /*jobs=*/4, /*active_rows=*/1);
            CHECK(u < 0.0);
        }
        CHECK(cal_slow.updates() == 0);
        CHECK(cal_slow.calibrating());
        CHECK(!cal_slow.dma_won());
        CHECK(cal_slow.enabled());
        CHECK(std::fabs(cal_slow.current_pcie_frac() - 0.25) < 1e-9);

        cal_slow.set_link_gbs(16.9);
        CHECK(std::fabs(cal_slow.link_gbs() - 16.9) < 1e-9);
        double u_slow = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_slow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/9.5e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                u_slow = u;
            }
        }
        CHECK(u_slow == 1.0);
        CHECK(cal_slow.updates() == 1);
        CHECK(cal_slow.dma_won());
        CHECK(!cal_slow.enabled());
        CHECK(!cal_slow.calibrating());
        CHECK(cal_slow.current_pcie_frac() == 1.0);

        // Case B: fast CPU (50.0 GB/s > 16.9 GB/s link) -> dma_won() == false, pcie_frac < 0.35.
        moe_cpu_pool_calibrator cal_fast;
        cal_fast.configure(plan, /*link_gbs=*/0.0, /*force_cpu_on=*/false);
        for (int w = 0; w < 60; ++w) {
            const double u = cal_fast.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            CHECK(u < 0.0);
        }
        CHECK(cal_fast.updates() == 0);
        CHECK(cal_fast.calibrating());

        cal_fast.set_link_gbs(16.9);
        for (int w = 0; w < 12; ++w) {
            (void) cal_fast.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
        }
        CHECK(cal_fast.updates() == 1);
        CHECK(!cal_fast.dma_won());
        CHECK(cal_fast.enabled());
        CHECK(cal_fast.calibrating());
        CHECK(cal_fast.current_pcie_frac() < 0.35);
    }

    // Phase 2b: Packed 31-bit cpu_ids encode/decode round-trips, overflow fallback, and negative preservation.
    {
        CHECK(!moe_cpu_id_has_pool(-1));
        CHECK(moe_cpu_id_raw_expert(-1) == -1);
        CHECK(moe_cpu_id_pool_slot(-1) == -1);
        CHECK(moe_cpu_id_encode_pool(-1, 5) == -1);
        CHECK(moe_cpu_id_encode_pool(7, -1) == 7);
        CHECK(!moe_cpu_id_has_pool(7));
        CHECK(moe_cpu_id_raw_expert(7) == 7);
        CHECK(moe_cpu_id_pool_slot(7) == -1);

        const int32_t sample_ids[]   = { 0, 1, 42, 1023, 16384, 32767 };
        const int32_t sample_slots[] = { 0, 1, 99, 4096, 16384, 32767 };
        for (int32_t raw_e : sample_ids) {
            for (int32_t ps : sample_slots) {
                const int32_t enc = moe_cpu_id_encode_pool(raw_e, ps);
                CHECK(enc >= 0);
                CHECK(moe_cpu_id_has_pool(enc));
                CHECK(moe_cpu_id_raw_expert(enc) == raw_e);
                CHECK(moe_cpu_id_pool_slot(enc) == ps);
            }
        }

        // Overflow >= 32768 falls back cleanly to plain raw expert id without pool bit.
        const int32_t ov_raw = moe_cpu_id_encode_pool(32768, 10);
        CHECK(ov_raw == 32768 && !moe_cpu_id_has_pool(ov_raw) && moe_cpu_id_raw_expert(ov_raw) == 32768 && moe_cpu_id_pool_slot(ov_raw) == -1);
        const int32_t ov_slot = moe_cpu_id_encode_pool(42, 32768);
        CHECK(ov_slot == 42 && !moe_cpu_id_has_pool(ov_slot) && moe_cpu_id_raw_expert(ov_slot) == 42 && moe_cpu_id_pool_slot(ov_slot) == -1);
    }

    // Phase 2b: MOE_CPU_MISS_POOL_L2_ONLY env parsing.
    {
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16).l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr).l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "0").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, " off ").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "FALSE").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "no").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "1").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "on").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "true").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, " yes ").l2_only == true);
    }

    // Phase 2b: moe_cpu_pool_partition_misses with ram_only=true vs false.
    {
        // 10 slots: 2 VRAM hits (0,3), 1 neg (2), 3 disk-only misses (1,4,8), 4 L2-resident misses (5,6,7,9).
        const int32_t raw[10]  = { 10, 11, -1, 13, 14, 15, 16, 17, 18, 19 };
        const int32_t vram[10] = {  0, -1, -1,  3, -1, -1, -1, -1, -1, -1 };
        const int32_t cold[10] = { -1, -1, -1, -1, -1, 50, 51, 52, -1, 53 };
        int32_t gpu_rm[10];
        int32_t cpu_id[10];

        // ram_only=true, pcie_frac=0.0: ALL 4 L2 misses -> CPU, ALL 3 disk-only misses -> GPU (need_gpu_fill=true).
        const auto r0 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.0, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r0.n_vram_hits == 2);
        CHECK(r0.n_neg_ids == 1);
        CHECK(r0.n_cpu_misses == 4);
        CHECK(r0.n_pcie_misses == 0);
        CHECK(r0.need_gpu_fill);
        CHECK(cpu_id[1] == -1 && gpu_rm[1] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[4] == -1 && gpu_rm[4] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[8] == -1 && gpu_rm[8] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[5] == 15 && gpu_rm[5] == -1);
        CHECK(cpu_id[6] == 16 && gpu_rm[6] == -1);
        CHECK(cpu_id[7] == 17 && gpu_rm[7] == -1);
        CHECK(cpu_id[9] == 19 && gpu_rm[9] == -1);

        // ram_only=true, pcie_frac=0.5: 4 L2 misses split 50/50 -> 2 CPU + 2 GPU PCIe, 3 disk-only -> GPU.
        const auto r5 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.5, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r5.n_cpu_misses == 2);
        CHECK(r5.n_pcie_misses == 2);
        CHECK(r5.need_gpu_fill);
        CHECK(cpu_id[1] == -1 && cpu_id[4] == -1 && cpu_id[8] == -1);
        for (int i = 0; i < 10; ++i) {
            CHECK(!(gpu_rm[i] >= 0 && cpu_id[i] >= 0));
        }

        // ram_only=true, pcie_frac=1.0: 0 CPU, 4 GPU PCIe, 3 disk-only -> GPU.
        const auto r1 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 1.0, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r1.n_cpu_misses == 0);
        CHECK(r1.n_pcie_misses == 4);
        CHECK(r1.need_gpu_fill);

        // ram_only=false, pcie_frac=0.0: disk-only misses ARE delegated to CPU.
        const auto rf = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.0, 8, gpu_rm, cpu_id, /*ram_only=*/false);
        CHECK(rf.n_cpu_misses == 7);
        CHECK(rf.n_pcie_misses == 0);
        CHECK(!rf.need_gpu_fill);
        CHECK(cpu_id[1] == 11 && cpu_id[4] == 14 && cpu_id[8] == 18);
    }

    // Phase 2b: Fused GLU independent L2 slot resolution (asymmetric slots, one-sided fallback, mismatch fail-closed).
    {
        int32_t out_up = -1, out_gt = -1;
        const int32_t up_p = moe_cpu_id_encode_pool(25, 111);
        const int32_t gt_p = moe_cpu_id_encode_pool(25, 222);
        CHECK(moe_cpu_id_resolve_glu_job(up_p, gt_p, true, &out_up, &out_gt));
        CHECK(out_up == up_p && moe_cpu_id_raw_expert(out_up) == 25 && moe_cpu_id_pool_slot(out_up) == 111);
        CHECK(out_gt == gt_p && moe_cpu_id_raw_expert(out_gt) == 25 && moe_cpu_id_pool_slot(out_gt) == 222);

        // Only up delegated (ge < 0): up keeps its L2 slot 111, gate falls back to plain raw 25 (NO pool bit!).
        CHECK(moe_cpu_id_resolve_glu_job(up_p, -1, true, &out_up, &out_gt));
        CHECK(out_up == up_p && moe_cpu_id_pool_slot(out_up) == 111);
        CHECK(out_gt == 25 && !moe_cpu_id_has_pool(out_gt) && moe_cpu_id_pool_slot(out_gt) == -1);

        // Only gate delegated (ue < 0): gate keeps its L2 slot 222, up falls back to plain raw 25 (NO pool bit!).
        CHECK(moe_cpu_id_resolve_glu_job(-1, gt_p, true, &out_up, &out_gt));
        CHECK(out_up == 25 && !moe_cpu_id_has_pool(out_up) && moe_cpu_id_pool_slot(out_up) == -1);
        CHECK(out_gt == gt_p && moe_cpu_id_pool_slot(out_gt) == 222);

        // Mismatched logical expert IDs (25 vs 26) fail closed.
        const int32_t bad_gt = moe_cpu_id_encode_pool(26, 222);
        CHECK(!moe_cpu_id_resolve_glu_job(up_p, bad_gt, true, &out_up, &out_gt));

        // Packed IDs also reconcile cleanly in moe_cpu_pool_glu_pair_reconcile.
        int32_t up_cpu[2]   = { up_p, -1 };
        int32_t gate_cpu[2] = { gt_p, gt_p };
        int32_t up_gpu[2]   = { -1, 4 };
        int32_t gate_gpu[2] = { -1, -1 };
        int32_t pair_out[2] = { -1, -1 };
        CHECK(moe_cpu_pool_glu_pair_reconcile(up_cpu, gate_cpu, up_gpu, gate_gpu, pair_out, 2, 4) == 2);
        CHECK(pair_out[0] == 25 && pair_out[1] == 25 && up_gpu[1] == -1 && gate_gpu[1] == -1);
    }

    // Phase 3: MOE_CPU_MISS_POOL_DEVREMAP env parsing.
    {
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16).devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, nullptr).devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "0").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, " off ").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "FALSE").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "no").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "1").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "on").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "true").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, " yes ").devremap == true);
    }

    // Phase 3: moe_cpu_pool_target_cpu_from_q16 exact boundary & rounding parity with partition_misses(ram_only=true).
    {
        const uint32_t q16_vals[]  = { 0u, 16384u, 32768u, 49152u, 65536u };
        const double   frac_vals[] = { 0.0, 0.25, 0.5, 0.75, 1.0 };
        for (int qi = 0; qi < 5; ++qi) {
            CHECK(moe_cpu_pool_pcie_frac_to_q16(frac_vals[qi]) == q16_vals[qi]);
            for (int n_cold = 0; n_cold <= 16; ++n_cold) {
                for (int max_cpu = 0; max_cpu <= 16; ++max_cpu) {
                    const int got = moe_cpu_pool_target_cpu_from_q16(n_cold, max_cpu, q16_vals[qi]);
                    int32_t raw[16], vram[16], cold[16], gpu_rm[16], cpu_id[16];
                    for (int i = 0; i < n_cold; ++i) {
                        raw[i]  = i;
                        vram[i] = -1;
                        cold[i] = 100 + i;
                    }
                    const auto pr = moe_cpu_pool_partition_misses(
                            raw, vram, cold, n_cold, true, MOE_CPU_QTYPE_Q4_K,
                            frac_vals[qi], max_cpu, gpu_rm, cpu_id, /*ram_only=*/true);
                    CHECK(got == pr.n_cpu_misses);
                    CHECK(got >= 0 && got <= std::min(n_cold, max_cpu));
                }
            }
        }
    }

    // Phase 3: Simulated GPU devremap_kernel deterministic partition parity between gate and up sibling tables.
    {
        constexpr int kN         = 8;
        constexpr int kVramSlots = 64;
        const int32_t raw_ids[kN] = { 3, 12, 19, 27, 31, 45, 58, 72 };
        // Experts {3, 19, 45} in VRAM (< 64); experts {12, 27, 31, 58, 72} in L2 pool (>= 64) with independent pool slots.
        const int32_t up_map_slots[kN]   = {  5, kVramSlots + 101, 17, kVramSlots + 102, kVramSlots + 103, 42, kVramSlots + 104, kVramSlots + 105 };
        const int32_t gate_map_slots[kN] = {  9, kVramSlots + 211, 21, kVramSlots + 222, kVramSlots + 233, 51, kVramSlots + 244, kVramSlots + 255 };

        auto sim_devremap = [&](const int32_t * map_slots, int max_cpu, uint32_t pcie_q16,
                                int32_t * out_remap, int32_t * out_cpu) {
            int n_cold = 0;
            for (int k = 0; k < kN; ++k) {
                if (map_slots[k] >= kVramSlots) {
                    ++n_cold;
                }
            }
            const int target_cpu = moe_cpu_pool_target_cpu_from_q16(n_cold, max_cpu, pcie_q16);
            int taken = 0;
            for (int k = 0; k < kN; ++k) {
                const int32_t orig_slot = map_slots[k];
                if (orig_slot >= kVramSlots && taken < target_cpu) {
                    out_remap[k] = -1;
                    out_cpu[k]   = moe_cpu_id_encode_pool(raw_ids[k], orig_slot - kVramSlots);
                    ++taken;
                } else {
                    out_remap[k] = orig_slot;
                    out_cpu[k]   = -1;
                }
            }
            return taken;
        };

        int32_t up_remap[kN], up_cpu[kN], gt_remap[kN], gt_cpu[kN];
        const int n_up = sim_devremap(up_map_slots,   /*max_cpu=*/4, /*pcie_q16=*/32768u, up_remap, up_cpu);
        const int n_gt = sim_devremap(gate_map_slots, /*max_cpu=*/4, /*pcie_q16=*/32768u, gt_remap, gt_cpu);
        // 5 cold misses at pcie_frac=0.5 -> target_cpu = 3 (indices 1, 3, 4).
        CHECK(n_up == 3 && n_gt == 3);
        for (int k = 0; k < kN; ++k) {
            CHECK((up_remap[k] < 0) == (gt_remap[k] < 0));
            CHECK((up_cpu[k] >= 0) == (gt_cpu[k] >= 0));
            CHECK(!(up_remap[k] >= 0 && up_cpu[k] >= 0));
            CHECK(!(gt_remap[k] >= 0 && gt_cpu[k] >= 0));
            if (up_cpu[k] >= 0) {
                int32_t r_up = -1, r_gt = -1;
                CHECK(moe_cpu_id_resolve_glu_job(up_cpu[k], gt_cpu[k], true, &r_up, &r_gt));
                CHECK(moe_cpu_id_raw_expert(r_up) == raw_ids[k]);
                CHECK(moe_cpu_id_raw_expert(r_gt) == raw_ids[k]);
                CHECK(moe_cpu_id_pool_slot(r_up) == up_map_slots[k] - kVramSlots);
                CHECK(moe_cpu_id_pool_slot(r_gt) == gate_map_slots[k] - kVramSlots);
                CHECK(moe_cpu_id_pool_slot(r_up) != moe_cpu_id_pool_slot(r_gt));
            }
        }
    }
    std::printf("[PASS] test_planner_and_calibrator\n");
}

// =================================================================================================
// Test 2: Exactness (Q8_0, Q4_K, Q6_K, IQ3_S, IQ2_S x Q8_1) - AVX2+FMA vs Scalar vs GPU vecdotq.cuh
// =================================================================================================

static void test_quant_exactness(bool falsify) {
    std::mt19937 rng(0xC0FFEE42u);
    std::uniform_int_distribution<int> dist_i8(-128, 127);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_real_distribution<float> dist_sc(-1.75f, 1.75f);

    const bool can_avx2 = moe_cpu_host_has_avx2_fma();
    uint32_t max_ulp_avx2_q8   = 0, max_ulp_avx2_q4k = 0, max_ulp_avx2_q6k = 0;
    uint32_t max_ulp_avx2_iq3s = 0, max_ulp_avx2_iq2s = 0;
    uint32_t max_ulp_gpu_q8_1  = 0;
    double   max_rel_gpu_q8    = 0.0, max_rel_gpu_q4k = 0.0, max_rel_gpu_q6k = 0.0;
    double   max_rel_gpu_iq3s  = 0.0, max_rel_gpu_iq2s = 0.0;

    // 2A. Q8_0 x Q8_1 (randomized + edge cases: zero, all -128 * -128 sign-wrap torture, subnormal, large scales)
    {
        const int dims[] = { 1, 2, 3, 5, 16, 17, 80 };
        for (int nb : dims) {
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<moe_cpu_block_q8_0> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb);
                for (int b = 0; b < nb; ++b) {
                    if (mode == 0) {  // all zeros
                        bx[(size_t) b].d = f32_to_f16(0.0f);
                        by[(size_t) b].d = f32_to_f16(0.0f);
                        by[(size_t) b].s = f32_to_f16(0.0f);
                        std::memset(bx[(size_t) b].qs, 0, 32);
                        std::memset(by[(size_t) b].qs, 0, 32);
                    } else if (mode == 1) {  // -128 * -128 sign-wrap torture test!
                        bx[(size_t) b].d = f32_to_f16(0.25f);
                        by[(size_t) b].d = f32_to_f16(-0.5f);
                        by[(size_t) b].s = f32_to_f16(0.0f);
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) -128;
                            by[(size_t) b].qs[k] = (int8_t) -128;
                        }
                    } else if (mode == 2) {  // subnormal scales
                        bx[(size_t) b].d = 0x0007u;  // positive subnormal f16
                        by[(size_t) b].d = 0x800Du;  // negative subnormal f16
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    } else if (mode == 3) {  // large scales
                        bx[(size_t) b].d = f32_to_f16(128.0f);
                        by[(size_t) b].d = f32_to_f16(64.0f);
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    } else {  // general randomized
                        bx[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        by[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q8_0_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q8_0_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q8_0, bx.data(), by.data(), nb * 32, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q8) { max_ulp_avx2_q8 = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                if (nb == 1) {
                    const uint32_t ulp1 = float_ulp_diff(r_sc, r_gpu);
                    if (ulp1 > max_ulp_gpu_q8_1) { max_ulp_gpu_q8_1 = ulp1; }
                    CHECK(ulp1 == 0u);  // strict 0-ULP single-block match vs GPU vec_dot_q8_0_q8_1_moe!
                } else {
                    const double denom = std::max<double>(1.0, std::max(std::fabs((double) r_sc), std::fabs((double) r_gpu)));
                    const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                    if (rel > max_rel_gpu_q8) { max_rel_gpu_q8 = rel; }
                    CHECK(rel <= 1e-6);
                }
            }
        }
    }

    // 2B. Q4_K x Q8_1
    {
        const int dims[] = { 1, 2, 3, 5, 10 };
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_q4_K> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    if (trial == 0) {
                        std::memset(&bx[(size_t) b], 0, sizeof(moe_cpu_block_q4_K));
                    } else if (trial == 1) {
                        bx[(size_t) b].d    = 0x0015u;  // subnormal
                        bx[(size_t) b].dmin = 0x800Au;  // neg subnormal
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = 0xFFu; }
                    } else if (trial == 2) {
                        bx[(size_t) b].d    = f32_to_f16(12.5f);
                        bx[(size_t) b].dmin = f32_to_f16(-7.25f);
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = 0xFFu; }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = (uint8_t) dist_u8(rng); }
                    } else {
                        bx[(size_t) b].d    = f32_to_f16(dist_sc(rng));
                        bx[(size_t) b].dmin = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y to prove kernel does NOT rely on fp16 ds.y!
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 1) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q4_K_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q4_K_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q4_K, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q4k) { max_ulp_avx2_q4k = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                const double denom = std::max<double>(1.0, std::max(std::fabs((double) r_sc), std::fabs((double) r_gpu)));
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_q4k) { max_rel_gpu_q4k = rel; }
                CHECK(rel <= 5e-6);
            }
        }
    }

    // 2C. Q6_K x Q8_1
    {
        const int dims[] = { 1, 2, 3, 5, 10 };
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_q6_K> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    if (trial == 0) {
                        std::memset(&bx[(size_t) b], 0, sizeof(moe_cpu_block_q6_K));
                    } else if (trial == 1) {  // worst-case -32 * -128 * -128
                        bx[(size_t) b].d = f32_to_f16(0.5f);
                        std::memset(bx[(size_t) b].ql, 0, 128);
                        std::memset(bx[(size_t) b].qh, 0, 64);
                        for (int k = 0; k < 16; ++k) { bx[(size_t) b].scales[k] = (int8_t) -128; }
                    } else if (trial == 2) {  // worst-case +31 * -128 * +127
                        bx[(size_t) b].d = f32_to_f16(-4.0f);
                        std::memset(bx[(size_t) b].ql, 0xFF, 128);
                        std::memset(bx[(size_t) b].qh, 0xFF, 64);
                        for (int k = 0; k < 16; ++k) { bx[(size_t) b].scales[k] = (int8_t) 127; }
                    } else {
                        bx[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].ql[k]     = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 64;  ++k) { bx[(size_t) b].qh[k]     = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 16;  ++k) { bx[(size_t) b].scales[k] = (int8_t)  dist_i8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 1 || trial == 2) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q6_K_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q6_K_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q6_K, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q6k) { max_ulp_avx2_q6k = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                // Compute L1 norm of sub-block contributions so catastrophic cancellation of random
                // alternating-sign terms is measured accurately against FP32 machine epsilon.
                double l1_norm = 0.0;
                double f64_ref = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t * ql_h = bx[(size_t) b].ql + 64 * h;
                        const uint8_t * qh_h = bx[(size_t) b].qh + 32 * h;
                        const int8_t  * sc_h = bx[(size_t) b].scales + 8 * h;
                        for (int q = 0; q < 4; ++q) {
                            const auto & yb = by[(size_t) (b * 8 + 4 * h + q)];
                            const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                            const uint8_t * qlp = ql_h + ((q & 1) ? 32 : 0);
                            const int qls = (q >= 2) ? 4 : 0;
                            const int qhs = 2 * q;
                            int32_t dlo = 0, dhi = 0;
                            for (int l = 0; l < 16; ++l) {
                                const int32_t wlo = (int32_t) (((qlp[l] >> qls) & 0x0Fu) | (((qh_h[l] >> qhs) & 3u) << 4)) - 32;
                                const int32_t whi = (int32_t) (((qlp[l + 16] >> qls) & 0x0Fu) | (((qh_h[l + 16] >> qhs) & 3u) << 4)) - 32;
                                dlo += wlo * (int32_t) yb.qs[l];
                                dhi += whi * (int32_t) yb.qs[l + 16];
                            }
                            const double t0 = dw * d8 * (double) (dlo * (int32_t) sc_h[2 * q + 0]);
                            const double t1 = dw * d8 * (double) (dhi * (int32_t) sc_h[2 * q + 1]);
                            f64_ref += t0 + t1;
                            l1_norm += std::fabs(t0) + std::fabs(t1);
                        }
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                const double rel64 = std::fabs((double) r_sc - f64_ref) / denom;
                if (rel > max_rel_gpu_q6k) { max_rel_gpu_q6k = rel; }
                CHECK(rel <= 1e-6);
                CHECK(rel64 <= 1e-6);
            }
        }
    }

    // 2D. Strided -sm tensor GEMV + Fused GLU (SWIGLU, GEGLU, SWIGLU_OAI, SWIGLU_CLAMP).
    {
        const int nrows = 37;  // non-multiple of 32
        const int ncols = 512; // 2 Q4_K blocks
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, ncols);
        const size_t stride = row_b * 2u;  // simulated 2-GPU axis-0 split pitch
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_q4_K *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_q4_K));
                auto * bg = (moe_cpu_block_q4_K *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_q4_K));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bu->dmin = f32_to_f16(0.02f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->dmin = f32_to_f16(0.02f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }

        const moe_cpu_glu_op ops[] = {
            MOE_CPU_GLU_SWIGLU, MOE_CPU_GLU_GEGLU, MOE_CPU_GLU_SWIGLU_OAI, MOE_CPU_GLU_SWIGLU_CLAMP
        };
        for (moe_cpu_glu_op op : ops) {
            std::vector<float> out_sc((size_t) nrows, 0.0f);
            std::vector<float> out_ax((size_t) nrows, 0.0f);
            moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_Q4_K, up_buf.data(), stride, gt_buf.data(), stride,
                                  y.data(), ncols, op, 6.0f, out_sc.data(), 0, nrows, false);
            moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_Q4_K, up_buf.data(), stride, gt_buf.data(), stride,
                                  y.data(), ncols, op, 6.0f, out_ax.data(), 0, nrows, can_avx2);
            for (int r = 0; r < nrows; ++r) {
                CHECK(float_ulp_diff(out_sc[(size_t) r], out_ax[(size_t) r]) == 0u);
            }
        }

        // P3-2: NaN clamp parity for SWIGLU_OAI and SWIGLU_CLAMP (matches GPU unary.cuh fminf/fmaxf).
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float oai_nan_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 1.5f, qnan, 7.0f);
        const float oai_ref_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 1.5f, 7.0f, 7.0f);
        CHECK(!std::isnan(oai_nan_up));
        CHECK(float_ulp_diff(oai_nan_up, oai_ref_up) == 0u);

        const float oai_nan_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, qnan, 2.0f, 7.0f);
        const float oai_ref_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 7.0f, 2.0f, 7.0f);
        CHECK(!std::isnan(oai_nan_gt));
        CHECK(float_ulp_diff(oai_nan_gt, oai_ref_gt) == 0u);

        const float clp_nan_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 1.5f, qnan, 6.0f);
        const float clp_ref_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 1.5f, 6.0f, 6.0f);
        CHECK(!std::isnan(clp_nan_up));
        CHECK(float_ulp_diff(clp_nan_up, clp_ref_up) == 0u);

        const float clp_nan_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, qnan, -2.5f, 6.0f);
        const float clp_ref_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 6.0f, -2.5f, 6.0f);
        CHECK(!std::isnan(clp_nan_gt));
        CHECK(float_ulp_diff(clp_nan_gt, clp_ref_gt) == 0u);
    }

    // 2E. IQ3_S x Q8_1 (all 512 grid indices, all sign bits, scales 0..15, pos/neg/zero/subnormal d, ncols 256..4096)
    {
        const int dims[] = { 1, 2, 8, 16 };  // ncols = 256, 512, 2048, 4096
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_iq3_s> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1>  by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    auto & blk = bx[(size_t) b];
                    if (trial == 0) {  // zero d
                        std::memset(&blk, 0, sizeof(blk));
                    } else if (trial == 1) {  // exhaustive grid 0..511 + all signs + all scales 0..15, positive d
                        blk.d = f32_to_f16(0.375f);
                        for (int g = 0; g < 8; ++g) {
                            uint8_t qh_byte = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int idx0 = (b * 64 + g * 8 + 2 * l + 0) & 511;
                                const int idx1 = (b * 64 + g * 8 + 2 * l + 1) & 511;
                                blk.qs[8 * g + 2 * l + 0] = (uint8_t) (idx0 & 0xFF);
                                blk.qs[8 * g + 2 * l + 1] = (uint8_t) (idx1 & 0xFF);
                                if (idx0 & 0x100) { qh_byte |= (uint8_t) (1u << (2 * l + 0)); }
                                if (idx1 & 0x100) { qh_byte |= (uint8_t) (1u << (2 * l + 1)); }
                                blk.signs[4 * g + l] = (uint8_t) ((b * 32 + g * 4 + l) & 0xFF);
                            }
                            blk.qh[g] = qh_byte;
                        }
                        for (int s = 0; s < 4; ++s) {
                            const uint8_t lo = (uint8_t) ((b * 8 + 2 * s + 0) & 0x0F);
                            const uint8_t hi = (uint8_t) ((b * 8 + 2 * s + 1) & 0x0F);
                            blk.scales[s] = (uint8_t) (lo | (hi << 4));
                        }
                    } else if (trial == 2) {  // worst-case negative d, all signs=0xFF, max scales=0xFF, y=-128
                        blk.d = f32_to_f16(-2.5f);
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = 0xFFu; }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = 0xFFu; }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = 0xFFu; }
                    } else if (trial == 3) {  // subnormal d
                        blk.d = 0x8013u;
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    } else {  // general randomized
                        blk.d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 2) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_iq3_s_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_iq3_s_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_IQ3_S, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_iq3s) { max_ulp_avx2_iq3s = ulp; }
                    CHECK(ulp == 0u);
                }
                double l1_norm = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int g = 0; g < 8; ++g) {
                        const auto & yb = by[(size_t) (b * 8 + g)];
                        const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                        const int32_t ls = 1 + 2 * (int32_t) ((bx[(size_t) b].scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
                        int32_t sumi = 0;
                        const uint32_t qh = bx[(size_t) b].qh[g];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx0 = (uint32_t) bx[(size_t) b].qs[8 * g + 2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100u);
                            const uint32_t idx1 = (uint32_t) bx[(size_t) b].qs[8 * g + 2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
                            const uint8_t  sg   = bx[(size_t) b].signs[4 * g + l];
                            const uint32_t v0   = ref_apply_ksigns(moe_cpu_iq3s_grid[idx0], (uint8_t) (sg & 0x0Fu));
                            const uint32_t v1   = ref_apply_ksigns(moe_cpu_iq3s_grid[idx1], (uint8_t) (sg >> 4));
                            sumi = ref_dp4a_s8(v0, ref_ld32(yb.qs, 2 * l + 0), sumi);
                            sumi = ref_dp4a_s8(v1, ref_ld32(yb.qs, 2 * l + 1), sumi);
                        }
                        l1_norm += std::fabs(dw * d8 * (double) (sumi * ls));
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_iq3s) { max_rel_gpu_iq3s = rel; }
                CHECK(rel < 2e-6);
            }
        }

        // Standalone GEMV + Fused SwiGLU for IQ3_S (strided, non-multiple-of-32 rows)
        const int nrows = 37;
        const int ncols = 512;
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ3_S, ncols);
        const size_t stride = row_b * 2u;
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_iq3_s *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq3_s));
                auto * bg = (moe_cpu_block_iq3_s *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq3_s));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }
        std::vector<float> gemv_sc((size_t) nrows), gemv_ax((size_t) nrows);
        std::vector<float> glu_sc((size_t) nrows),  glu_ax((size_t) nrows);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, y.data(), ncols, gemv_sc.data(), 0, nrows, false);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, y.data(), ncols, gemv_ax.data(), 0, nrows, can_avx2);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_sc.data(), 0, nrows, false);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_ax.data(), 0, nrows, can_avx2);
        for (int r = 0; r < nrows; ++r) {
            CHECK(float_ulp_diff(gemv_sc[(size_t) r], gemv_ax[(size_t) r]) == 0u);
            CHECK(float_ulp_diff(glu_sc[(size_t) r],  glu_ax[(size_t) r])  == 0u);
        }
    }

    // 2F. IQ2_S x Q8_1 (all 1024 grid indices, all sign bits, scales 0..15, pos/neg/zero/subnormal d, ncols 256..4096)
    {
        const int dims[] = { 1, 2, 8, 16 };  // ncols = 256, 512, 2048, 4096
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_iq2_s> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1>  by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    auto & blk = bx[(size_t) b];
                    if (trial == 0) {  // zero d
                        std::memset(&blk, 0, sizeof(blk));
                    } else if (trial == 1 || trial == 2) {  // exhaustive grid sweep covering all 0..1023 + all signs/scales
                        const int base_idx = (trial == 1) ? 0 : 512;
                        blk.d = f32_to_f16((trial == 1) ? 0.5f : -0.75f);
                        for (int g = 0; g < 8; ++g) {
                            uint8_t qh_byte = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int idx = (base_idx + b * 32 + g * 4 + l) & 1023;
                                blk.qs[4 * g + l]      = (uint8_t) (idx & 0xFF);
                                qh_byte               |= (uint8_t) (((idx >> 8) & 3) << (2 * l));
                                blk.qs[32 + 4 * g + l] = (uint8_t) ((b * 32 + g * 4 + l) & 0xFF);
                            }
                            blk.qh[g]     = qh_byte;
                            blk.scales[g] = (uint8_t) (((b * 8 + g) & 0x0F) | (((b * 8 + g + 7) & 0x0F) << 4));
                        }
                    } else if (trial == 3) {  // worst-case max grid/signs/scales, y=-128
                        blk.d = f32_to_f16(-3.25f);
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = 0xFFu; }
                    } else if (trial == 4) {  // subnormal d
                        blk.d = 0x001Du;
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    } else {  // general randomized
                        blk.d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 3) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_iq2_s_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_iq2_s_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_IQ2_S, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_iq2s) { max_ulp_avx2_iq2s = ulp; }
                    CHECK(ulp == 0u);
                }
                double l1_norm = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int g = 0; g < 8; ++g) {
                        const auto & yb = by[(size_t) (b * 8 + g)];
                        const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                        const uint32_t qh = bx[(size_t) b].qh[g];
                        int32_t sumi0 = 0, sumi1 = 0;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = (uint32_t) bx[(size_t) b].qs[4 * g + l] | ((qh << (8 - 2 * l)) & 0x300u);
                            const uint64_t g64 = moe_cpu_iq2s_grid[idx];
                            const uint8_t  sg  = bx[(size_t) b].qs[32 + 4 * g + l];
                            const uint32_t v0  = ref_apply_ksigns((uint32_t) (g64 & 0xFFFFFFFFull), (uint8_t) (sg & 0x0Fu));
                            const uint32_t v1  = ref_apply_ksigns((uint32_t) (g64 >> 32),           (uint8_t) (sg >> 4));
                            int32_t dp = ref_dp4a_s8(v0, ref_ld32(yb.qs, 2 * l + 0), 0);
                            dp         = ref_dp4a_s8(v1, ref_ld32(yb.qs, 2 * l + 1), dp);
                            if (l < 2) { sumi0 += dp; } else { sumi1 += dp; }
                        }
                        const int32_t ls0  = (int32_t) (bx[(size_t) b].scales[g] & 0x0Fu);
                        const int32_t ls1  = (int32_t) (bx[(size_t) b].scales[g] >> 4);
                        const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                        l1_norm += std::fabs(dw * d8 * (double) sumi);
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_iq2s) { max_rel_gpu_iq2s = rel; }
                CHECK(rel < 2e-6);
            }
        }

        // Standalone GEMV + Fused SwiGLU for IQ2_S (strided, non-multiple-of-32 rows)
        const int nrows = 37;
        const int ncols = 512;
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ2_S, ncols);
        const size_t stride = row_b * 2u;
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_iq2_s *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq2_s));
                auto * bg = (moe_cpu_block_iq2_s *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq2_s));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }
        std::vector<float> gemv_sc((size_t) nrows), gemv_ax((size_t) nrows);
        std::vector<float> glu_sc((size_t) nrows),  glu_ax((size_t) nrows);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, y.data(), ncols, gemv_sc.data(), 0, nrows, false);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, y.data(), ncols, gemv_ax.data(), 0, nrows, can_avx2);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_sc.data(), 0, nrows, false);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_ax.data(), 0, nrows, can_avx2);
        for (int r = 0; r < nrows; ++r) {
            CHECK(float_ulp_diff(gemv_sc[(size_t) r], gemv_ax[(size_t) r]) == 0u);
            CHECK(float_ulp_diff(glu_sc[(size_t) r],  glu_ax[(size_t) r])  == 0u);
        }
    }

    if (falsify) {
        // Intentional Release-active invariant break to prove non-vacuity under -DNDEBUG.
        const float broken = 1.0f;
        const float expect = 2.0f;
        CHECK(float_ulp_diff(broken, expect) == 0u);
    }

    std::printf("[PASS] test_quant_exactness (avx2=%s | avx2_vs_scalar max_ulp: Q8_0=%u Q4_K=%u Q6_K=%u IQ3_S=%u IQ2_S=%u | "
                "vs_gpu_ref: Q8_0_1blk=%u ULP, max_rel Q8_0=%.2e Q4_K=%.2e Q6_K=%.2e IQ3_S=%.2e IQ2_S=%.2e)\n",
                can_avx2 ? "ON" : "SCALAR",
                max_ulp_avx2_q8, max_ulp_avx2_q4k, max_ulp_avx2_q6k, max_ulp_avx2_iq3s, max_ulp_avx2_iq2s,
                max_ulp_gpu_q8_1, max_rel_gpu_q8, max_rel_gpu_q4k, max_rel_gpu_q6k, max_rel_gpu_iq3s, max_rel_gpu_iq2s);
}

// =================================================================================================
// Test 3: Mock End-to-End Multi-Device Doorbell + Worker Pool Concurrency & Clean Teardown (128x)
// =================================================================================================

static void test_mock_doorbell_and_pool() {
    constexpr int kRows = 128;
    constexpr int kCols = 512;
    constexpr int kIter = 128;
    const size_t row_b = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, kCols);

    std::mt19937 rng(0x12345678u);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<uint8_t> weights((size_t) kRows * row_b);
    for (size_t i = 0; i < weights.size(); ++i) { weights[i] = (uint8_t) dist_u8(rng); }
    for (int r = 0; r < kRows; ++r) {
        for (int b = 0; b < kCols / 256; ++b) {
            auto * blk = (moe_cpu_block_q4_K *) (weights.data() + (size_t) r * row_b + (size_t) b * sizeof(moe_cpu_block_q4_K));
            blk->d    = f32_to_f16(0.03f);
            blk->dmin = f32_to_f16(0.01f);
        }
    }
    std::vector<moe_cpu_block_q8_1> x((size_t) (kCols / 32));
    for (auto & yb : x) {
        yb.d = f32_to_f16(0.125f);
        yb.s = 0u;
        for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
    }

    std::vector<float> ref_out((size_t) kRows, 0.0f);
    moe_cpu_gemv_rows(MOE_CPU_QTYPE_Q4_K, weights.data(), row_b, x.data(), kCols, ref_out.data(), 0, kRows, false);

    moe_cpu_worker_pool pool;
    pool.configure_threads(4);
    CHECK(!pool.is_started());  // strictly lazy until first real batch

    // Simulate 2 independent device doorbells running 128 back-to-back iterations concurrently.
    struct mock_doorbell {
        std::atomic<uint32_t> req_seq{0};
        std::atomic<uint32_t> done_seq{0};
        std::atomic<bool>     stop{false};
        std::vector<float>    out;
    };
    mock_doorbell db[2];
    db[0].out.resize((size_t) kRows, 0.0f);
    db[1].out.resize((size_t) kRows, 0.0f);

    const bool use_avx2 = moe_cpu_host_has_avx2_fma();
    std::thread dispatchers[2];
    for (int d = 0; d < 2; ++d) {
        dispatchers[d] = std::thread([&, d]() {
            uint32_t seen = 0u;
            while (!db[d].stop.load(std::memory_order_acquire)) {
                const uint32_t rq = db[d].req_seq.load(std::memory_order_acquire);
                if (rq == seen) {
                    std::this_thread::yield();
                    continue;
                }
                seen = rq;
                moe_cpu_gemv_task tk{};
                tk.qtype         = MOE_CPU_QTYPE_Q4_K;
                tk.up_base       = weights.data();
                tk.up_row_stride = row_b;
                tk.x_q8_1        = x.data();
                tk.out           = db[d].out.data();
                tk.ncols_x       = kCols;
                tk.nrows_x       = kRows;
                pool.run_batch(&tk, 1, use_avx2);
                db[d].done_seq.store(rq, std::memory_order_release);
            }
        });
    }

    for (int it = 1; it <= kIter; ++it) {
        for (int d = 0; d < 2; ++d) {
            std::fill(db[d].out.begin(), db[d].out.end(), 0.0f);
            db[d].req_seq.store((uint32_t) it, std::memory_order_release);
        }
        for (int d = 0; d < 2; ++d) {
            while (db[d].done_seq.load(std::memory_order_acquire) < (uint32_t) it) {
                std::this_thread::yield();
            }
            for (int r = 0; r < kRows; ++r) {
                CHECK(float_ulp_diff(db[d].out[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
        }
    }

    CHECK(pool.is_started());
    for (int d = 0; d < 2; ++d) {
        db[d].stop.store(true, std::memory_order_release);
        dispatchers[d].join();
    }
    pool.shutdown();
    CHECK(!pool.is_started());

    // Verify clean restart after shutdown (model reload lifecycle).
    std::vector<float> out2((size_t) kRows, 0.0f);
    moe_cpu_gemv_task tk2{};
    tk2.qtype         = MOE_CPU_QTYPE_Q4_K;
    tk2.up_base       = weights.data();
    tk2.up_row_stride = row_b;
    tk2.x_q8_1        = x.data();
    tk2.out           = out2.data();
    tk2.ncols_x       = kCols;
    tk2.nrows_x       = kRows;
    pool.run_batch(&tk2, 1, use_avx2);
    for (int r = 0; r < kRows; ++r) {
        CHECK(float_ulp_diff(out2[(size_t) r], ref_out[(size_t) r]) == 0u);
    }
    pool.shutdown();
    CHECK(!pool.is_started());

    // Phase 2b: 2,000-iteration rapid hot-window tiny-batch stress (1..4 experts, >250 ring wraps).
    // Stack-local task structs are immediately overwritten with invalid sentinels upon run_batch()
    // return to prove zero use-after-free under non-straggler done_tiles completion.
    {
        constexpr int kTinyRows = 2 * moe_cpu_worker_pool::kRowTile;  // 2 tiles -> wakes helpers
        constexpr int kStressIt = 2000;
        moe_cpu_worker_pool stress_pool;
        stress_pool.configure_threads(6);
        std::vector<float> tiny_out((size_t) 4 * (size_t) kTinyRows, 0.0f);

        for (int it = 0; it < kStressIt; ++it) {
            const int n_exp = (it % 4) + 1;
            std::fill(tiny_out.begin(), tiny_out.begin() + (ptrdiff_t) n_exp * kTinyRows, 0.0f);
            {
                moe_cpu_gemv_task stack_tasks[4]{};
                for (int e = 0; e < n_exp; ++e) {
                    stack_tasks[e].qtype         = MOE_CPU_QTYPE_Q4_K;
                    stack_tasks[e].up_base       = weights.data();
                    stack_tasks[e].up_row_stride = row_b;
                    stack_tasks[e].x_q8_1        = x.data();
                    stack_tasks[e].out           = tiny_out.data() + (size_t) e * (size_t) kTinyRows;
                    stack_tasks[e].ncols_x       = kCols;
                    stack_tasks[e].nrows_x       = kTinyRows;
                }
                stress_pool.run_batch(stack_tasks, n_exp, use_avx2);
                std::memset(stack_tasks, 0xCC, sizeof(stack_tasks));
            }
            for (int e = 0; e < n_exp; ++e) {
                for (int r = 0; r < kTinyRows; ++r) {
                    CHECK(float_ulp_diff(tiny_out[(size_t) e * (size_t) kTinyRows + (size_t) r], ref_out[(size_t) r]) == 0u);
                }
            }
        }
        CHECK(stress_pool.batch_epochs() == (uint64_t) kStressIt);
        stress_pool.shutdown();
        CHECK(!stress_pool.is_started());
    }

    // Phase 2b: 200x hot->sleep->wake transitions (sleeping >4 ms across cycles to verify Dekker seq_cst zero lost wakeups).
    {
        constexpr int kWakeRows = 2 * moe_cpu_worker_pool::kRowTile;
        constexpr int kWakeCycles = 200;
        moe_cpu_worker_pool wake_pool;
        wake_pool.configure_threads(4);
        std::vector<float> wake_out((size_t) kWakeRows, 0.0f);
        moe_cpu_gemv_task tk{};
        tk.qtype         = MOE_CPU_QTYPE_Q4_K;
        tk.up_base       = weights.data();
        tk.up_row_stride = row_b;
        tk.x_q8_1        = x.data();
        tk.out           = wake_out.data();
        tk.ncols_x       = kCols;
        tk.nrows_x       = kWakeRows;

        for (int c = 0; c < kWakeCycles; ++c) {
            std::fill(wake_out.begin(), wake_out.end(), 0.0f);
            wake_pool.run_batch(&tk, 1, use_avx2);
            for (int r = 0; r < kWakeRows; ++r) {
                CHECK(float_ulp_diff(wake_out[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
            // Sleep >4 ms periodically (exceeding 3 ms worker hot window) to force full park/wake cycles.
            if ((c % 4) == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(wake_pool.batch_epochs() == (uint64_t) kWakeCycles);
        wake_pool.shutdown();
        CHECK(!wake_pool.is_started());
    }

    // R5 Part 1: Single-tile (n_tiles == 1) caller-direct fast path vs multi-tile (n_tiles > 1) wakeup.
    {
        constexpr int kOneTileRows = moe_cpu_worker_pool::kRowTile;
        constexpr int kTwoTileRows = 2 * moe_cpu_worker_pool::kRowTile;
        moe_cpu_worker_pool fast_pool;
        fast_pool.configure_threads(4);
        CHECK(!fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 0u);

        std::vector<float> out1((size_t) kOneTileRows, 0.0f);
        moe_cpu_gemv_task tk1{};
        tk1.qtype         = MOE_CPU_QTYPE_Q4_K;
        tk1.up_base       = weights.data();
        tk1.up_row_stride = row_b;
        tk1.x_q8_1        = x.data();
        tk1.out           = out1.data();
        tk1.ncols_x       = kCols;
        tk1.nrows_x       = kOneTileRows;
        for (int it = 0; it < 16; ++it) {
            std::fill(out1.begin(), out1.end(), 0.0f);
            fast_pool.run_batch(&tk1, 1, use_avx2);
            for (int r = 0; r < kOneTileRows; ++r) {
                CHECK(float_ulp_diff(out1[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
        }
        // Single tile must execute directly on caller without starting or waking helpers.
        CHECK(!fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 0u);

        // Multi-tile (2 tiles) starts and wakes helpers exactly once per batch.
        std::vector<float> out2t((size_t) kTwoTileRows, 0.0f);
        moe_cpu_gemv_task tk2t = tk1;
        tk2t.out     = out2t.data();
        tk2t.nrows_x = kTwoTileRows;
        fast_pool.run_batch(&tk2t, 1, use_avx2);
        CHECK(fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 1u);
        for (int r = 0; r < kTwoTileRows; ++r) {
            CHECK(float_ulp_diff(out2t[(size_t) r], ref_out[(size_t) r]) == 0u);
        }

        // Subsequent single-tile call must still take caller-direct fast path (no extra epoch wakeup).
        std::fill(out1.begin(), out1.end(), 0.0f);
        fast_pool.run_batch(&tk1, 1, use_avx2);
        CHECK(fast_pool.batch_epochs() == 1u);
        for (int r = 0; r < kOneTileRows; ++r) {
            CHECK(float_ulp_diff(out1[(size_t) r], ref_out[(size_t) r]) == 0u);
        }
        fast_pool.shutdown();
        CHECK(!fast_pool.is_started());
    }

    std::printf("[PASS] test_mock_doorbell_and_pool (%d iters x 2 mock devices + 2000x hot ring stress + 200x sleep/wake + single-tile fast-path + teardown/restart)\n", kIter);
}

// =================================================================================================
// Optional --bench: In-RAM 64 MiB Weight Buffer Throughput Probe (Q4_K & IQ3_S)
// =================================================================================================

static void run_in_ram_benchmark() {
    constexpr int kRows = 2048;
    constexpr int kCols = 4096;
    const bool use_avx2 = moe_cpu_host_has_avx2_fma();
    const int thread_counts[] = { 1, 8, 12, 15, 16 };
    const int batch_sizes[]   = { 1, 2, 4, 8 };

    std::mt19937 rng(0xB34C4001u);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<moe_cpu_block_q8_1> x((size_t) (kCols / 32));
    for (auto & yb : x) {
        yb.d = f32_to_f16(0.0625f);
        yb.s = 0u;
        for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
    }

    const moe_cpu_qtype qtypes[] = { MOE_CPU_QTYPE_Q4_K, MOE_CPU_QTYPE_IQ3_S };
    const char * qnames[]        = { "Q4_K", "IQ3_S" };

    std::printf("=== MOE CPU POOL --bench (avx2=%s, nrows=%d, ncols=%d, ~64 MiB DRAM working set) ===\n",
                use_avx2 ? "ON" : "SCALAR", kRows, kCols);

    for (int qi = 0; qi < 2; ++qi) {
        const moe_cpu_qtype qt    = qtypes[qi];
        const size_t row_b        = moe_cpu_row_bytes_for_qtype(qt, kCols);
        const size_t expert_bytes = (size_t) kRows * row_b;
        const int    n_experts    = (int) (((size_t) (64u << 20) + expert_bytes - 1u) / expert_bytes);
        const size_t total_buf    = (size_t) n_experts * expert_bytes;

        std::vector<uint8_t> weights(total_buf);
        for (size_t i = 0; i < total_buf; ++i) {
            weights[i] = (uint8_t) (dist_u8(rng) & 0x7Fu);
        }
        // Stamp finite fp16 block scales so there are zero NaN/Inf traps.
        const uint16_t d_f16 = f32_to_f16(0.02f);
        const size_t blk_sz  = (qt == MOE_CPU_QTYPE_Q4_K) ? sizeof(moe_cpu_block_q4_K) : sizeof(moe_cpu_block_iq3_s);
        for (size_t off = 0; off + blk_sz <= total_buf; off += blk_sz) {
            std::memcpy(weights.data() + off, &d_f16, sizeof(d_f16));
            if (qt == MOE_CPU_QTYPE_Q4_K) {
                std::memcpy(weights.data() + off + 2u, &d_f16, sizeof(d_f16));
            }
        }

        std::vector<float> out((size_t) 8 * (size_t) kRows, 0.0f);
        std::printf("\n[%s] expert=%.2f MiB, experts=%d, buf=%.1f MiB\n",
                    qnames[qi], (double) expert_bytes / (1024.0 * 1024.0), n_experts, (double) total_buf / (1024.0 * 1024.0));
        std::printf("  %-8s %-6s %-10s %-10s %-10s\n", "threads", "batch", "GB/s", "us/batch", "us/job");

        for (int nt : thread_counts) {
            moe_cpu_worker_pool pool;
            pool.configure_threads(nt);
            for (int bs : batch_sizes) {
                moe_cpu_gemv_task tasks[8] = {};
                // Warmup 2 batches.
                for (int w = 0; w < 2; ++w) {
                    for (int j = 0; j < bs; ++j) {
                        const int e = (w * bs + j) % n_experts;
                        tasks[j].qtype         = qt;
                        tasks[j].up_base       = weights.data() + (size_t) e * expert_bytes;
                        tasks[j].up_row_stride = row_b;
                        tasks[j].x_q8_1        = x.data();
                        tasks[j].out           = out.data() + (size_t) j * (size_t) kRows;
                        tasks[j].ncols_x       = kCols;
                        tasks[j].nrows_x       = kRows;
                    }
                    pool.run_batch(tasks, bs, use_avx2);
                }
                // Timed pass: stream >= 128 MiB across experts.
                const int n_batches = std::max(4, (int) (((size_t) (128u << 20)) / ((size_t) bs * expert_bytes)));
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_batches; ++it) {
                    for (int j = 0; j < bs; ++j) {
                        const int e = (it * bs + j) % n_experts;
                        tasks[j].up_base = weights.data() + (size_t) e * expert_bytes;
                    }
                    pool.run_batch(tasks, bs, use_avx2);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double elapsed_us   = std::chrono::duration<double, std::micro>(t1 - t0).count();
                const double total_jobs   = (double) n_batches * (double) bs;
                const double total_bytes  = total_jobs * (double) expert_bytes;
                const double gbs          = (elapsed_us > 0.0) ? (total_bytes / (elapsed_us * 1e3)) : 0.0;
                const double us_per_batch = (n_batches > 0) ? (elapsed_us / (double) n_batches) : 0.0;
                const double us_per_job   = (total_jobs > 0.0) ? (elapsed_us / total_jobs) : 0.0;
                std::printf("  %-8d %-6d %-10.2f %-10.1f %-10.1f\n", nt, bs, gbs, us_per_batch, us_per_job);
            }
            pool.shutdown();
        }
    }
}

int main(int argc, char ** argv) {
    bool falsify = false;
    bool bench   = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify") == 0) {
            falsify = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        }
    }
    if (read_env_flag("TEST_MOE_CPU_POOL_FALSIFY")) {
        falsify = true;
    }

    // Deferred pass-boundary dormancy state machine contract (multi-table split consistency):
    // Table B crossing the 99% AUTO threshold mid-split latches dormant_pending without
    // flipping active synchronously, so Table A and Table C in the same split remain consistent;
    // pass_end() commits the dormancy flip atomically for subsequent passes.
    {
        struct mock_dormancy_state {
            std::atomic<bool> active{true};
            std::atomic<bool> dormant_pending{false};
            int64_t hits = 0;
            int64_t acc  = 0;

            bool observe(int64_t h, int64_t a, const moe_cpu_pool_thresholds & thr) {
                if (!active.load(std::memory_order_acquire)) {
                    return false;
                }
                hits += h;
                acc  += a;
                if (moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, hits, acc, thr)) {
                    dormant_pending.store(true, std::memory_order_release);
                }
                return active.load(std::memory_order_acquire);
            }

            void pass_end() {
                if (dormant_pending.exchange(false, std::memory_order_acq_rel)) {
                    active.store(false, std::memory_order_release);
                }
            }
        };

        mock_dormancy_state ds;
        const moe_cpu_pool_thresholds thr{};
        // Table A: cumulative hit rate below min_hit_samples -> stays active, nothing pending
        CHECK(ds.observe(100, 100, thr) == true);
        CHECK(ds.dormant_pending.load() == false);
        // Table B: crosses 99% over >= 1000 samples -> latches pending, stays active in this split
        CHECK(ds.observe(995, 1000, thr) == true);
        CHECK(ds.dormant_pending.load() == true);
        // Table C in the same split still observes active == true
        CHECK(ds.observe(50, 50, thr) == true);
        // Pass boundary commits dormancy atomically
        ds.pass_end();
        CHECK(ds.active.load() == false);
        CHECK(ds.dormant_pending.load() == false);
        // Next pass observes active == false
        CHECK(ds.observe(10, 10, thr) == false);
    }

    test_planner_and_calibrator();
    test_quant_exactness(falsify);
    test_mock_doorbell_and_pool();
    std::printf("ALL MOE CPU POOL TESTS PASSED\n");
    if (bench) {
        run_in_ram_benchmark();
    }
    return 0;
}
