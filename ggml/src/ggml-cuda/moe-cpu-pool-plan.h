#pragma once

// Pure-C++17 deterministic planner, dynamic pcie_frac calibrator, thread-count policy,
// pageable-RAM commit headroom guard, and miss partitioner for the Phase 1 Pageable-RAM
// AVX2/AVX-512 CPU-Miss Expert Pool (MOE_CPU_MISS_POOL).
//
// Zero CUDA/HIP headers so CPU unit tests exercise the exact production policy offline.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Supported quant type tags (kept decoupled from ggml.h for pure-C++ tests;
// moe-cpu-pool.cu static_asserts/maps ggml_type <-> moe_cpu_qtype).
enum moe_cpu_qtype : int {
    MOE_CPU_QTYPE_UNSUPPORTED = 0,
    MOE_CPU_QTYPE_Q4_K        = 1,
    MOE_CPU_QTYPE_Q6_K        = 2,
    MOE_CPU_QTYPE_Q8_0        = 3,
    MOE_CPU_QTYPE_IQ3_S       = 4,
    MOE_CPU_QTYPE_IQ2_S       = 5,
};

enum moe_cpu_pool_mode : int {
    MOE_CPU_POOL_AUTO  = 0,  // Active on overflow when hit_rate < 99% and commit headroom OK
    MOE_CPU_POOL_OFF   = 1,  // default (unset) and MOE_CPU_MISS_POOL=0: opt-in feature off (zero overhead)
    MOE_CPU_POOL_FORCE = 2,  // MOE_CPU_MISS_POOL=1: force ON on overflow (still dormant at 100% VRAM)
};

// Fixed per-device mapped doorbell control page geometry: strictly < 64 KiB (57.0 KiB total).
static constexpr uint32_t MOE_CPU_POOL_MAX_JOBS       = 16u;
static constexpr uint32_t MOE_CPU_POOL_X_BUF_BYTES    = 24576u;  // 24 KiB (682 block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_OUT_BUF_FLOATS = 8192u;   // 32 KiB (8192 f32)
static constexpr uint32_t MOE_CPU_POOL_Q8_1_BYTES     = 36u;     // sizeof(block_q8_1)
static constexpr uint32_t MOE_CPU_POOL_QK8_1          = 32u;

// 31-bit packed cpu_ids_dev layout: bit 30 indicates a valid L2 pinned RAM pool slot.
static constexpr int32_t MOE_CPU_ID_POOL_BIT   = (1 << 30); // 0x40000000: L2 pinned slot valid
static constexpr int32_t MOE_CPU_ID_RAW_MASK   = 0x7FFF;    // bits [0..14]: logical expert id (0..32767)
static constexpr int32_t MOE_CPU_ID_POOL_SHIFT = 15;
static constexpr int32_t MOE_CPU_ID_POOL_MASK  = 0x7FFF;    // bits [15..29]: L2 pool slot (0..32767)

static inline int32_t moe_cpu_id_encode_pool(int32_t raw_e, int32_t pool_slot) noexcept {
    if (raw_e >= 0 && raw_e <= MOE_CPU_ID_RAW_MASK && pool_slot >= 0 && pool_slot <= MOE_CPU_ID_POOL_MASK) {
        return MOE_CPU_ID_POOL_BIT | ((pool_slot & MOE_CPU_ID_POOL_MASK) << MOE_CPU_ID_POOL_SHIFT) |
               (raw_e & MOE_CPU_ID_RAW_MASK);
    }
    return raw_e;
}

static inline bool moe_cpu_id_has_pool(int32_t v) noexcept {
    return v >= 0 && (v & MOE_CPU_ID_POOL_BIT) != 0;
}

static inline int32_t moe_cpu_id_raw_expert(int32_t v) noexcept {
    if (v < 0) {
        return -1;
    }
    return (v & MOE_CPU_ID_POOL_BIT) != 0 ? (v & MOE_CPU_ID_RAW_MASK) : v;
}

static inline int32_t moe_cpu_id_pool_slot(int32_t v) noexcept {
    return moe_cpu_id_has_pool(v) ? ((v >> MOE_CPU_ID_POOL_SHIFT) & MOE_CPU_ID_POOL_MASK) : -1;
}

// Resolve fused GLU doorbell job IDs from independent up/gate cpu_ids entries.
// Preserves each side's own L2 pool slot when present; falls back to plain raw id when only
// the partner delegated (so up never reads gate's pool slot and vice versa). Returns false
// (fail closed) if both sides are active with disagreeing logical expert IDs.
static inline bool moe_cpu_id_resolve_glu_job(
        int32_t   ue,
        int32_t   ge,
        bool      is_glu,
        int32_t * out_up_id,
        int32_t * out_gate_id) noexcept {
    const int32_t ue_raw = moe_cpu_id_raw_expert(ue);
    const int32_t ge_raw = moe_cpu_id_raw_expert(ge);
    if (ue_raw < 0 && ge_raw < 0) {
        *out_up_id   = -1;
        *out_gate_id = -1;
        return true;
    }
    if (ue_raw >= 0 && ge_raw >= 0 && ue_raw != ge_raw) {
        *out_up_id   = -1;
        *out_gate_id = -1;
        return false;
    }
    *out_up_id   = (ue >= 0) ? ue : ge_raw;
    *out_gate_id = is_glu ? ((ge >= 0) ? ge : ue_raw) : -1;
    return true;
}

struct moe_cpu_pool_config {
    moe_cpu_pool_mode mode               = MOE_CPU_POOL_OFF;
    int               threads            = 1;      // effective worker threads (default min(max_auto, max(1, cores - 1)))
    bool              threads_explicit   = false;
    double            explicit_pcie_frac = -1.0;   // [0.0, 1.0] when pcie_frac_explicit == true
    bool              pcie_frac_explicit = false;
    int64_t           min_commit_mib     = 2048;   // pageable-RAM commit headroom floor (2 GiB)
    bool              l2_only            = true;   // MOE_CPU_MISS_POOL_L2_ONLY (default ON: avoid NVMe page faults)
    bool              devremap           = true;   // MOE_CPU_MISS_POOL_DEVREMAP (default ON: GPU devremap L2-miss split)
};

struct moe_cpu_pool_thresholds {
    double dormant_residency_frac = 0.99;   // dormant when VRAM residency >= 99%
    double dormant_hit_rate       = 0.99;   // dormant when runtime L1 hit rate >= 99%
    int64_t min_hit_samples       = 1000;   // minimum accesses before runtime hit-rate dormancy
    double fast_link_gbs          = 20.0;   // PCIe 4/5 fast-link threshold
    double dma_off_link_gbs       = 10.0;   // minimum link speed to consider DMA-only jump
    double fast_link_ratio        = 0.80;   // jump to pcie_frac=1.0 when link >= ratio * cpu_gbs
    double share_floor            = 0.10;   // lower clamp for hybrid PCIe share
    double share_ceiling          = 0.95;   // upper clamp for hybrid PCIe share
    int    batch_dma_max_rows     = 4;      // never drop CPU on wide batches
};

struct moe_cpu_pool_activation_input {
    moe_cpu_pool_config     cfg{};
    int                     n_overflow_tables = 0;      // non-identity tables (slots < n_experts)
    double                  vram_residency_frac = 1.0;  // total_slots / total_experts in [0.0, 1.0]
    double                  runtime_hit_rate    = 1.0;  // observed L1 hit rate in [0.0, 1.0]
    int64_t                 runtime_accesses    = 0;    // total L1 accesses observed
    double                  link_gbs            = 0.0;  // measured H2D link bandwidth (GB/s; 0 = unprobed)
    int64_t                 commit_headroom_bytes = -1; // OS available pageable commit bytes (-1 = unknown)
    bool                    discrete_gpu        = true; // false on unified APU / GTT arena
    bool                    gtt_arena           = false;
    moe_cpu_qtype           qtype               = MOE_CPU_QTYPE_Q4_K;
    moe_cpu_pool_thresholds thr{};
};

struct moe_cpu_pool_activation_plan {
    bool         dormant          = true;
    bool         enabled          = false;
    bool         self_calibrate   = false;
    double       initial_pcie_frac = 1.0;
    int          worker_threads   = 0;
    const char * reason           = "dormant";
};

static inline void moe_cpu_pool_trim_span(
        const char *  s,
        const char ** out_beg,
        size_t *      out_len) noexcept {
    if (s == nullptr) {
        *out_beg = nullptr;
        *out_len = 0;
        return;
    }
    const char * beg = s;
    while (*beg != '\0' && std::isspace((unsigned char) *beg)) {
        ++beg;
    }
    const char * end = beg + std::strlen(beg);
    while (end > beg && std::isspace((unsigned char) end[-1])) {
        --end;
    }
    *out_beg = beg;
    *out_len = (size_t) (end - beg);
}

static inline bool moe_cpu_pool_ieq_n(const char * a, size_t a_len, const char * b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    size_t i = 0;
    while (i < a_len && b[i] != '\0') {
        if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i])) {
            return false;
        }
        ++i;
    }
    return i == a_len && b[i] == '\0';
}

static inline bool moe_cpu_pool_ieq(const char * a, const char * b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return moe_cpu_pool_ieq_n(a, std::strlen(a), b);
}

static inline double moe_cpu_pool_clamp01(double v) noexcept {
    if (!(v >= 0.0)) {
        return 0.0;
    }
    return v > 1.0 ? 1.0 : v;
}

static inline bool moe_cpu_pool_qtype_supported(moe_cpu_qtype qt) noexcept {
    return qt == MOE_CPU_QTYPE_Q4_K || qt == MOE_CPU_QTYPE_Q6_K || qt == MOE_CPU_QTYPE_Q8_0 ||
           qt == MOE_CPU_QTYPE_IQ3_S || qt == MOE_CPU_QTYPE_IQ2_S;
}

// Default thread count policy: max(1, cores - 1), capped at 12 in auto mode so hybrid/high-core
// hosts leave headroom for llama-server, HIP submission, and MTP draft (explicit env overrides up to 256).
static inline int moe_cpu_pool_default_threads(int detected_cores, int max_auto = 12) noexcept {
    if (detected_cores <= 1) {
        return 1;
    }
    int t = detected_cores - 1;
    if (max_auto > 0 && t > max_auto) {
        t = max_auto;
    }
    return t < 1 ? 1 : t;
}

static inline moe_cpu_pool_config moe_cpu_pool_parse_config(
        const char * env_enable,
        const char * env_pcie_frac,
        const char * env_threads,
        const char * env_min_commit_mib,
        int          detected_cores,
        const char * env_l2_only = nullptr,
        const char * env_devremap = nullptr) noexcept {
    moe_cpu_pool_config cfg{};
    cfg.mode     = MOE_CPU_POOL_OFF;
    cfg.threads  = moe_cpu_pool_default_threads(detected_cores);
    cfg.l2_only  = true;
    cfg.devremap = true;

    if (env_enable != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_enable, &s, &n);
        if (moe_cpu_pool_ieq_n(s, n, "auto") || moe_cpu_pool_ieq_n(s, n, "default")) {
            cfg.mode = MOE_CPU_POOL_AUTO;
        } else if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                   moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
            cfg.mode = MOE_CPU_POOL_OFF;
        } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                   moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
            cfg.mode = MOE_CPU_POOL_FORCE;
        } else {
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s + n) {
                cfg.mode = (v <= 0) ? MOE_CPU_POOL_OFF : MOE_CPU_POOL_FORCE;
            }
        }
    }

    if (env_threads != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_threads, &s, &n);
        if (n > 0) {
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s + n && v >= 1) {
                cfg.threads          = (int) (v > 256 ? 256 : v);
                cfg.threads_explicit = true;
            }
        }
    }

    if (env_pcie_frac != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_pcie_frac, &s, &n);
        if (n > 0 && !moe_cpu_pool_ieq_n(s, n, "auto")) {
            char * end = nullptr;
            const double v = std::strtod(s, &end);
            if (end == s + n && std::isfinite(v)) {
                cfg.explicit_pcie_frac = moe_cpu_pool_clamp01(v);
                cfg.pcie_frac_explicit = true;
            }
        }
    }

    if (env_min_commit_mib != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_min_commit_mib, &s, &n);
        if (n > 0) {
            char * end = nullptr;
            const long long v = std::strtoll(s, &end, 10);
            if (end == s + n && v >= 0) {
                cfg.min_commit_mib = (int64_t) v;
            }
        }
    }

    if (env_l2_only != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_l2_only, &s, &n);
        if (n > 0) {
            if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
                cfg.l2_only = false;
            } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                       moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
                cfg.l2_only = true;
            } else {
                char * end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s + n) {
                    cfg.l2_only = (v > 0);
                }
            }
        }
    }

    if (env_devremap != nullptr) {
        const char * s = nullptr;
        size_t       n = 0;
        moe_cpu_pool_trim_span(env_devremap, &s, &n);
        if (n > 0) {
            if (moe_cpu_pool_ieq_n(s, n, "0") || moe_cpu_pool_ieq_n(s, n, "off") ||
                moe_cpu_pool_ieq_n(s, n, "false") || moe_cpu_pool_ieq_n(s, n, "no")) {
                cfg.devremap = false;
            } else if (moe_cpu_pool_ieq_n(s, n, "1") || moe_cpu_pool_ieq_n(s, n, "on") ||
                       moe_cpu_pool_ieq_n(s, n, "true") || moe_cpu_pool_ieq_n(s, n, "yes")) {
                cfg.devremap = true;
            } else {
                char * end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s + n) {
                    cfg.devremap = (v > 0);
                }
            }
        }
    }

    return cfg;
}

// Share formula matching Strata's calibrated pcie_share_for(link, cpu_gbs):
// k(R) = 1.85 at R >= 30 GB/s (strong pool competing for DRAM BW), falling linearly to 0.8 at R <= 12 GB/s.
static inline double moe_cpu_pool_k_factor(double cpu_gbs) noexcept {
    if (cpu_gbs >= 30.0) {
        return 1.85;
    }
    if (cpu_gbs <= 12.0) {
        return 0.80;
    }
    return 0.80 + (cpu_gbs - 12.0) / 18.0 * (1.85 - 0.80);
}

static inline double moe_cpu_pool_pcie_share(
        double link_gbs,
        double cpu_gbs,
        double floor_v   = 0.10,
        double ceiling_v = 0.95) noexcept {
    if (!(link_gbs > 0.0)) {
        return 0.0;
    }
    if (!(cpu_gbs > 0.0)) {
        return 1.0;
    }
    const double raw     = link_gbs / (link_gbs + moe_cpu_pool_k_factor(cpu_gbs) * cpu_gbs);
    const double rounded = std::round(raw * 20.0) / 20.0;
    if (rounded < floor_v) {
        return floor_v;
    }
    if (rounded > ceiling_v) {
        return ceiling_v;
    }
    return rounded;
}

static inline moe_cpu_pool_activation_plan moe_cpu_pool_plan_activation(
        const moe_cpu_pool_activation_input & in) noexcept {
    moe_cpu_pool_activation_plan p{};

    // 1. Default OFF (unset) and the explicit kill switch MOE_CPU_MISS_POOL=0
    if (in.cfg.mode == MOE_CPU_POOL_OFF) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "MOE_CPU_MISS_POOL off (default / kill switch)";
        return p;
    }

    // 2. Unified/GTT arena or non-discrete GPU: host and device share memory already.
    if (!in.discrete_gpu || in.gtt_arena) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "unified/GTT arena (dormant)";
        return p;
    }

    // 3. Unsupported quant type (supports Q4_K, Q6_K, Q8_0, IQ3_S, IQ2_S).
    if (!moe_cpu_pool_qtype_supported(in.qtype)) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "unsupported quant type (fall through to L2/PCIe)";
        return p;
    }

    // 4. Zero-overhead dormant path on 100%-VRAM / no overflow tables / >= 99% residency.
    const double res_frac = moe_cpu_pool_clamp01(in.vram_residency_frac);
    if (in.n_overflow_tables <= 0 || res_frac >= in.thr.dormant_residency_frac) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "all-resident/no-overflow (dormant, 0 overhead)";
        return p;
    }

    // 5. Runtime hit-rate dormancy in AUTO mode (>= 99% hit rate once warm).
    if (in.cfg.mode == MOE_CPU_POOL_AUTO &&
        in.runtime_accesses >= in.thr.min_hit_samples &&
        in.runtime_hit_rate >= in.thr.dormant_hit_rate) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "runtime hit_rate >= 99% (dormant)";
        return p;
    }

    // 6. Bounded pageable-RAM commit headroom guard (prevents Windows pagefile thrash).
    const int64_t min_commit_bytes = in.cfg.min_commit_mib > 0 ? (in.cfg.min_commit_mib << 20) : 0;
    if (in.commit_headroom_bytes >= 0 && min_commit_bytes > 0 &&
        in.commit_headroom_bytes < min_commit_bytes) {
        p.dormant           = true;
        p.enabled           = false;
        p.self_calibrate    = false;
        p.initial_pcie_frac = 1.0;
        p.worker_threads    = 0;
        p.reason            = "low pageable commit headroom (dormant)";
        return p;
    }

    // Active overflow plan.
    p.dormant        = false;
    p.worker_threads = in.cfg.threads > 0 ? in.cfg.threads : 1;

    if (in.cfg.pcie_frac_explicit) {
        p.initial_pcie_frac = moe_cpu_pool_clamp01(in.cfg.explicit_pcie_frac);
        p.enabled           = p.initial_pcie_frac < 1.0;
        p.self_calibrate    = false;
        p.reason            = p.enabled ? "explicit MOE_CPU_MISS_POOL_PCIE_FRAC"
                                        : "explicit pcie_frac=1.0 (PCIe-only)";
        if (!p.enabled) {
            p.dormant        = true;
            p.worker_threads = 0;
        }
        return p;
    }

    p.enabled        = true;
    p.self_calibrate = true;
    if (in.link_gbs > 0.0) {
        const double r_est = std::min(65.0, std::max(4.0, 3.5 * (double) p.worker_threads));
        p.initial_pcie_frac = moe_cpu_pool_pcie_share(
                in.link_gbs, r_est, in.thr.share_floor, in.thr.share_ceiling);
    } else {
        p.initial_pcie_frac = 0.25;
    }
    p.reason = (in.cfg.mode == MOE_CPU_POOL_FORCE) ? "MOE_CPU_MISS_POOL=1 (forced overflow)"
                                                   : "auto overflow active";
    return p;
}

// Dynamic online pcie_frac calibrator (per-device, reset on moe_cache_forget_all).
class moe_cpu_pool_calibrator {
public:
    void configure(const moe_cpu_pool_activation_plan & plan,
                   double                               link_gbs,
                   bool                                 force_cpu_on,
                   moe_cpu_pool_thresholds              thr = {}) noexcept {
        dormant_        = plan.dormant;
        enabled_        = plan.enabled;
        calib_on_       = plan.self_calibrate;
        force_cpu_on_   = force_cpu_on;
        link_gbs_       = link_gbs > 0.0 ? link_gbs : 0.0;
        cur_pcie_frac_  = moe_cpu_pool_clamp01(plan.initial_pcie_frac);
        thr_            = thr;
        acc_us_         = 0.0;
        acc_bytes_      = 0.0;
        acc_jobs_       = 0;
        acc_rows_       = 0;
        acc_windows_    = 0;
        updates_        = 0;
        last_cpu_gbs_   = 0.0;
        dma_won_        = false;
    }

    void reset() noexcept {
        dormant_        = true;
        enabled_        = false;
        calib_on_       = false;
        force_cpu_on_   = false;
        link_gbs_       = 0.0;
        cur_pcie_frac_  = 1.0;
        acc_us_         = 0.0;
        acc_bytes_      = 0.0;
        acc_jobs_       = 0;
        acc_rows_       = 0;
        acc_windows_    = 0;
        updates_        = 0;
        last_cpu_gbs_   = 0.0;
        dma_won_        = false;
    }

    void force_share(double pcie_frac) noexcept {
        calib_on_      = false;
        cur_pcie_frac_ = moe_cpu_pool_clamp01(pcie_frac);
        if (cur_pcie_frac_ >= 1.0) {
            enabled_ = false;
        }
    }

    void set_link_gbs(double gbs) noexcept {
        if (gbs > 0.0) {
            link_gbs_ = gbs;
        }
    }

    bool   dormant()           const noexcept { return dormant_; }
    bool   enabled()           const noexcept { return enabled_; }
    bool   calibrating()       const noexcept { return calib_on_; }
    bool   dma_won()           const noexcept { return dma_won_; }
    double current_pcie_frac() const noexcept { return cur_pcie_frac_; }
    double last_cpu_gbs()      const noexcept { return last_cpu_gbs_; }
    double link_gbs()          const noexcept { return link_gbs_; }
    int    updates()           const noexcept { return updates_; }

    // Record one completed CPU-miss batch (elapsed microseconds, expert weight bytes read, job count, n_tok).
    // Returns updated pcie_frac in [0.0, 1.0] if the split changed by >= 0.025, or -1.0 if unchanged.
    double observe(double elapsed_us, double expert_bytes, int64_t jobs, int active_rows = 1) noexcept {
        if (!calib_on_ || jobs <= 0 || !(elapsed_us > 0.0) || !(expert_bytes > 0.0)) {
            return -1.0;
        }
        acc_us_      += elapsed_us;
        acc_bytes_   += expert_bytes;
        acc_jobs_    += jobs;
        acc_rows_    += (active_rows > 0 ? active_rows : 1);
        acc_windows_ += 1;

        const int need_win  = (updates_ == 0) ? 12 : 32;
        const int need_jobs = (updates_ == 0) ? 48 : 128;
        if (acc_windows_ < need_win || acc_jobs_ < need_jobs) {
            return -1.0;
        }

        const double avg_rows = (double) acc_rows_ / (double) acc_windows_;
        const double cpu_gbs  = (acc_bytes_ / (acc_us_ * 1e-6)) / 1e9;
        last_cpu_gbs_         = cpu_gbs;

        acc_us_      = 0.0;
        acc_bytes_   = 0.0;
        acc_jobs_    = 0;
        acc_rows_    = 0;
        acc_windows_ = 0;

        if (!(link_gbs_ > 0.0) || !(cpu_gbs > 0.0)) {
            return -1.0;
        }
        if (++updates_ >= 4) {
            calib_on_ = false;
        }

        const bool link_beats_cpu = (link_gbs_ >= thr_.fast_link_gbs)
            ? (link_gbs_ >= thr_.fast_link_ratio * cpu_gbs && (cpu_gbs < 18.0 || link_gbs_ >= 1.35 * cpu_gbs))
            : (link_gbs_ >= cpu_gbs);
        const bool fast_dma_wins = !force_cpu_on_ &&
                                   link_gbs_ >= thr_.dma_off_link_gbs &&
                                   avg_rows <= (double) thr_.batch_dma_max_rows &&
                                   link_beats_cpu;

        double next_frac = cur_pcie_frac_;
        if (fast_dma_wins) {
            next_frac = 1.0;
            calib_on_ = false;
            dma_won_  = true;
            enabled_  = false;
        } else {
            next_frac = moe_cpu_pool_pcie_share(link_gbs_, cpu_gbs, thr_.share_floor, thr_.share_ceiling);
        }

        const double prev = cur_pcie_frac_;
        cur_pcie_frac_    = next_frac;
        return std::fabs(next_frac - prev) >= 0.025 ? next_frac : -1.0;
    }

private:
    bool                    dormant_       = true;
    bool                    enabled_       = false;
    bool                    calib_on_      = false;
    bool                    force_cpu_on_  = false;
    bool                    dma_won_       = false;
    double                  link_gbs_      = 0.0;
    double                  cur_pcie_frac_ = 1.0;
    double                  last_cpu_gbs_  = 0.0;
    moe_cpu_pool_thresholds thr_{};

    double  acc_us_      = 0.0;
    double  acc_bytes_   = 0.0;
    int64_t acc_jobs_    = 0;
    int64_t acc_rows_    = 0;
    int     acc_windows_ = 0;
    int     updates_     = 0;
};

// Maximum number of CPU-delegated miss jobs that fit inside the < 64 KiB doorbell control page
// for a single op launch.  For gate/up tables that may fuse under #629 mmvq_glu, callers pass
// `for_glu_pair_lane = true`, halving the per-table cap so the disjoint union (gate U up) is
// mathematically guaranteed to fit inside the control page without overflow.
// `shared_x_across_slots` MUST ONLY be true when `nchannels_y == 1` is proven; when `nchannels_y`
// is unknown or > 1 (broadcast MUL_MAT_ID or down projection), callers pass `false` so planner cap
// never exceeds what `moe_cpu_pool_publish_kernel` can copy into `x_buf`.
static inline int moe_cpu_pool_max_jobs_for_shape(
        int64_t ncols_x,
        int64_t nrows_x,
        int64_t n_tok,
        bool    shared_x_across_slots,
        bool    for_glu_pair_lane) noexcept {
    if (ncols_x <= 0 || nrows_x <= 0 || n_tok <= 0 || (ncols_x % MOE_CPU_POOL_QK8_1) != 0) {
        return 0;
    }
    const uint64_t x_row_bytes = (uint64_t) (ncols_x / MOE_CPU_POOL_QK8_1) * MOE_CPU_POOL_Q8_1_BYTES;
    if (x_row_bytes == 0 || x_row_bytes > MOE_CPU_POOL_X_BUF_BYTES) {
        return 0;
    }
    if ((uint64_t) nrows_x > MOE_CPU_POOL_OUT_BUF_FLOATS) {
        return 0;
    }
    int max_by_out = (int) (MOE_CPU_POOL_OUT_BUF_FLOATS / (uint64_t) nrows_x);
    int max_by_x   = shared_x_across_slots
        ? (((uint64_t) n_tok * x_row_bytes <= MOE_CPU_POOL_X_BUF_BYTES)
               ? (int) MOE_CPU_POOL_MAX_JOBS
               : (int) (MOE_CPU_POOL_X_BUF_BYTES / x_row_bytes))
        : (int) (MOE_CPU_POOL_X_BUF_BYTES / x_row_bytes);

    int cap = max_by_out < max_by_x ? max_by_out : max_by_x;
    if (cap > (int) MOE_CPU_POOL_MAX_JOBS) {
        cap = (int) MOE_CPU_POOL_MAX_JOBS;
    }
    if (for_glu_pair_lane) {
        cap /= 2;
    }
    return cap;
}

// Fixed-point Q16 conversion for pcie_frac in [0.0, 1.0] -> [0, 65536].
static inline uint32_t moe_cpu_pool_pcie_frac_to_q16(double pcie_frac) noexcept {
    const double clamped = moe_cpu_pool_clamp01(pcie_frac);
    const long long q = std::llround(clamped * 65536.0);
    if (q <= 0) {
        return 0u;
    }
    return q >= 65536 ? 65536u : (uint32_t) q;
}

// Fixed-point target CPU miss count matching moe_cpu_pool_partition_misses(..., ram_only=true)
// and mirrored identically in moe_cache_remap_kernel on device.
static inline int moe_cpu_pool_target_cpu_from_q16(int n_cold, int max_cpu, uint32_t pcie_q16) noexcept {
    if (n_cold <= 0 || max_cpu <= 0 || pcie_q16 >= 65536u) {
        return 0;
    }
    const int cap = n_cold < max_cpu ? n_cold : max_cpu;
    if (pcie_q16 == 0u) {
        return cap;
    }
    int want = (int) (((uint64_t) (65536u - pcie_q16) * (uint64_t) n_cold + 32768u) >> 16);
    if (want == 0) {
        want = 1;
    }
    return want > cap ? cap : want;
}

struct moe_cpu_pool_partition_result {
    int  n_vram_hits    = 0;
    int  n_cpu_misses   = 0;
    int  n_pcie_misses  = 0;
    int  n_neg_ids      = 0;
    bool need_gpu_fill  = false;  // true if an unservable miss lacked both CPU capacity and cold_id
};

// Partition a single table's routing [n_used * n_tok] between GPU (VRAM hit + PCIe cold share)
// and CPU-miss execution:
//   - raw_ids[i] < 0             -> gpu_remap[i] = -1, cpu_ids[i] = -1 (skipped slot)
//   - vram_slots[i] >= 0         -> gpu_remap[i] = vram_slots[i], cpu_ids[i] = -1 (VRAM hit)
//   - miss delegated to CPU      -> gpu_remap[i] = -1, cpu_ids[i] = raw_ids[i]
//   - miss kept on GPU PCIe/L2   -> gpu_remap[i] = cold_ids[i], cpu_ids[i] = -1
//
// Guarantees:
//   - When !cpu_enabled || !type_supported || max_cpu_jobs <= 0 || pcie_frac >= 1.0:
//     n_cpu_misses == 0, every cpu_ids[i] == -1, and gpu_remap is unchanged from legacy L1/L2.
//   - Never double-computes any slot: !(gpu_remap[i] >= 0 && cpu_ids[i] >= 0).
//   - Never silently drops a miss: if a miss cannot go to CPU AND cold_ids[i] < 0, sets need_gpu_fill = true.
static inline moe_cpu_pool_partition_result moe_cpu_pool_partition_misses(
        const int32_t * raw_ids,
        const int32_t * vram_slots,
        const int32_t * cold_ids,
        int             n,
        bool            cpu_enabled,
        moe_cpu_qtype   qtype,
        double          pcie_frac,
        int             max_cpu_jobs,
        int32_t *       gpu_remap_out,
        int32_t *       cpu_ids_out,
        bool            ram_only = false) noexcept {
    moe_cpu_pool_partition_result r{};
    if (n <= 0 || raw_ids == nullptr || vram_slots == nullptr ||
        gpu_remap_out == nullptr || cpu_ids_out == nullptr) {
        return r;
    }

    const bool can_cpu = cpu_enabled && moe_cpu_pool_qtype_supported(qtype) &&
                         max_cpu_jobs > 0 && pcie_frac < 1.0;

    // Count eligible misses first to compute the target CPU share cleanly.
    // When ram_only is true, only misses already resident in L2/pinned RAM (cold_ids[i] >= 0)
    // are eligible for CPU delegation; disk-only misses stay on GPU Pass 1.
    int eligible_misses = 0;
    for (int i = 0; i < n; ++i) {
        if (raw_ids[i] < 0 || vram_slots[i] >= 0) {
            continue;
        }
        if (!ram_only || (cold_ids != nullptr && cold_ids[i] >= 0)) {
            ++eligible_misses;
        }
    }

    int target_cpu = 0;
    if (can_cpu && eligible_misses > 0) {
        const double cpu_frac = moe_cpu_pool_clamp01(1.0 - moe_cpu_pool_clamp01(pcie_frac));
        target_cpu = (int) std::llround((double) eligible_misses * cpu_frac);
        if (target_cpu == 0 && cpu_frac > 0.0 && eligible_misses > 0) {
            target_cpu = 1;
        }
        if (target_cpu > max_cpu_jobs) {
            target_cpu = max_cpu_jobs;
        }
    }

    for (int i = 0; i < n; ++i) {
        const int32_t e = raw_ids[i];
        if (e < 0) {
            gpu_remap_out[i] = -1;
            cpu_ids_out[i]   = -1;
            ++r.n_neg_ids;
            continue;
        }
        if (vram_slots[i] >= 0) {
            gpu_remap_out[i] = vram_slots[i];
            cpu_ids_out[i]   = -1;
            ++r.n_vram_hits;
            continue;
        }
        // Miss: provisionally mark as PCIe if cold_id exists, or GPU fill / CPU candidate if not.
        gpu_remap_out[i] = (cold_ids != nullptr && cold_ids[i] >= 0) ? cold_ids[i] : -1;
        cpu_ids_out[i]   = -1;
    }

    if (can_cpu && eligible_misses > 0) {
        if (!ram_only) {
            // Priority 1: misses with no cold_id (up to max_cpu_jobs).
            for (int i = 0; i < n && r.n_cpu_misses < max_cpu_jobs; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && gpu_remap_out[i] < 0) {
                    cpu_ids_out[i] = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
            // Priority 2: cold-capable misses up to target_cpu.
            for (int i = 0; i < n && r.n_cpu_misses < target_cpu; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && cpu_ids_out[i] < 0) {
                    gpu_remap_out[i] = -1;
                    cpu_ids_out[i]   = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
        } else {
            // ram_only: delegate ONLY cold-capable (L2/pinned RAM) misses up to target_cpu.
            for (int i = 0; i < n && r.n_cpu_misses < target_cpu; ++i) {
                if (raw_ids[i] >= 0 && vram_slots[i] < 0 && gpu_remap_out[i] >= 0 && cpu_ids_out[i] < 0) {
                    gpu_remap_out[i] = -1;
                    cpu_ids_out[i]   = raw_ids[i];
                    ++r.n_cpu_misses;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (raw_ids[i] >= 0 && vram_slots[i] < 0 && cpu_ids_out[i] < 0) {
            if (gpu_remap_out[i] >= 0) {
                ++r.n_pcie_misses;
            } else {
                r.need_gpu_fill = true;
            }
        }
    }

    return r;
}

// Reconcile a #629 fused mmvq_glu (gate + up) pair so GPU and CPU never diverge or double-compute:
// If EITHER up or gate masks slot i to CPU (cpu_ids >= 0), BOTH up_gpu_remap[i] and gate_gpu_remap[i]
// are masked to -1 and pair_cpu_ids[i] receives the raw expert id.
// Returns the total number of pair CPU jobs, or -1 if the union exceeds max_pair_jobs (caller declines
// fusion or falls back cleanly).
static inline int moe_cpu_pool_glu_pair_reconcile(
        const int32_t * up_cpu_ids,
        const int32_t * gate_cpu_ids,
        int32_t *       up_gpu_remap,
        int32_t *       gate_gpu_remap,
        int32_t *       pair_cpu_ids_out,
        int             n,
        int             max_pair_jobs) noexcept {
    if (n <= 0 || up_gpu_remap == nullptr || gate_gpu_remap == nullptr || pair_cpu_ids_out == nullptr) {
        return 0;
    }
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t ue     = (up_cpu_ids != nullptr) ? up_cpu_ids[i] : -1;
        const int32_t ge     = (gate_cpu_ids != nullptr) ? gate_cpu_ids[i] : -1;
        const int32_t ue_raw = moe_cpu_id_raw_expert(ue);
        const int32_t ge_raw = moe_cpu_id_raw_expert(ge);
        if (ue_raw >= 0 || ge_raw >= 0) {
            if (ue_raw >= 0 && ge_raw >= 0 && ue_raw != ge_raw) {
                return -1;  // corrupted/mismatched routing invariant violation
            }
            const int32_t raw_e = ue_raw >= 0 ? ue_raw : ge_raw;
            up_gpu_remap[i]     = -1;
            gate_gpu_remap[i]   = -1;
            pair_cpu_ids_out[i] = raw_e;
            ++count;
        } else {
            pair_cpu_ids_out[i] = -1;
        }
    }
    if (count > max_pair_jobs) {
        return -1;
    }
    return count;
}

// Pure-C++ runtime dormancy threshold decision (used by moe_cpu_pool_observe_routing_hits
// and host unit tests): returns true iff AUTO mode has accumulated >= min_hit_samples accesses
// with hit rate >= dormant_hit_rate.
static inline bool moe_cpu_pool_should_enter_runtime_dormancy(
        moe_cpu_pool_mode       mode,
        int64_t                 cum_hits,
        int64_t                 cum_accesses,
        moe_cpu_pool_thresholds thr = {}) noexcept {
    if (mode != MOE_CPU_POOL_AUTO || cum_accesses < thr.min_hit_samples || cum_accesses <= 0) {
        return false;
    }
    const double hit_rate = (double) cum_hits / (double) cum_accesses;
    return hit_rate >= thr.dormant_hit_rate;
}

// Pure-C++ partition commit gate: a partitioned CPU-miss plan may ONLY mask GPU slots to -1
// and upload cpu_ids when the device remains active after observing this pass's routing hits,
// has no visible doorbell fault, and has at least one CPU-delegated miss.
static inline bool moe_cpu_pool_should_commit_partition_plan(
        bool device_active_after_observe,
        bool device_faulted,
        int  n_cpu_misses) noexcept {
    return device_active_after_observe && !device_faulted && n_cpu_misses > 0;
}
