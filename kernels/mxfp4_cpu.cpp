// CPU-only M3TISPK4 GEMV. Each component has all packed rows followed by all scale rows.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
struct Job {
    const uint8_t *first, *second, *down;
    uint32_t inter, rows;
    uint32_t row_idx[8], out_slot[8];
    float weight[8];
};

// All 2*E2M1 integers have zero low byte in binary16. Shuffle their high
// bytes so two unpacks and F16C yield sixteen exact floats, including -0 -> 0.
alignas(16) constexpr int8_t e2m1[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr auto make_lut() {
    std::array<uint8_t, 16> hi{};
    for (int i = 0; i < 16; ++i) {
        if (!e2m1[i])
            continue;
        auto bits = std::bit_cast<uint32_t>(float(e2m1[i]));
        hi[i] = ((bits >> 24) & 128) | (((bits >> 13) - (112 << 10)) >> 8 & 127);
    }
    return hi;
}
alignas(16) constexpr auto lut = make_lut();

constexpr auto make_scales() {
    std::array<float, 256> scales{};
    for (unsigned e = 0; e < 256; ++e)
        scales[e] = 0.5f * std::bit_cast<float>(e << 23);
    return scales; // e=0 is zero, e=1 is subnormal after halving.
}
constexpr auto scales = make_scales();

constexpr auto make_ds_scales() {
    std::array<float, 256> s = make_scales();
    // DeepSeek UE8M0 special values: e=0 -> 2^-127 (halved to 2^-128 for 2*E2M1), e=255 -> 0.
    s[0] = 0x1p-128f;
    s[255] = 0.f;
    return s;
}
constexpr auto ds_scales = make_ds_scales();

inline float sum8(__m256 x) {
    auto v = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
}

// Four sequential row streams share the same 32 inputs. Even columns
// precede odd columns within each block in our private FP32 intermediate.
template <class T, bool DsScale = false>
inline void dot4(const T* x, const uint8_t* slab, size_t n, size_t k, size_t row, float* dst) {
    const auto table = _mm_load_si128(reinterpret_cast<const __m128i*>(lut.data()));
    const auto mask = _mm_set1_epi8(15);
    const auto zero = _mm_setzero_si128();
    const auto& scale_lut = DsScale ? ds_scales : scales;
    const auto* data = slab + row * (k / 2);
    const auto* scale = slab + n * (k / 2) + row * (k / 32);
    __m256 sums[4] = {};
    for (size_t c = 0; c < k; c += 32) {
        __m256 x0, x1, x2, x3;
        if constexpr (std::is_same_v<T, uint16_t>) {
            auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + c));
            auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + c + 16));
            x0 = _mm256_castsi256_ps(_mm256_slli_epi32(a, 16));
            x1 = _mm256_castsi256_ps(_mm256_slli_epi32(b, 16));
            x2 = _mm256_castsi256_ps(_mm256_and_si256(a, _mm256_set1_epi32(-65536)));
            x3 = _mm256_castsi256_ps(_mm256_and_si256(b, _mm256_set1_epi32(-65536)));
        } else {
            x0 = _mm256_loadu_ps(x + c);
            x1 = _mm256_loadu_ps(x + c + 8);
            x2 = _mm256_loadu_ps(x + c + 16);
            x3 = _mm256_loadu_ps(x + c + 24);
        }
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r) {
            auto p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + r * (k / 2) + c / 2));
            auto lo = _mm_shuffle_epi8(table, _mm_and_si128(p, mask));
            auto hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(p, 4), mask));
            auto a = _mm256_mul_ps(x0, _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, lo)));
            a = _mm256_fmadd_ps(x1, _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, lo)), a);
            a = _mm256_fmadd_ps(x2, _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi)), a);
            a = _mm256_fmadd_ps(x3, _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi)), a);
            auto s = _mm256_set1_ps(scale_lut[scale[r * (k / 32) + c / 32]]);
            sums[r] = _mm256_fmadd_ps(a, s, sums[r]);
        }
    }
    for (int r = 0; r < 4; ++r)
        dst[r] = sum8(sums[r]);
}

inline float bf16(float x) {
    auto b = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000);
}

void qat_fp8(float* block, size_t count) {
    float peak = 1e-4f;
    for (size_t i = 0; i < count; ++i)
        peak = std::fmax(peak, std::fabs(block[i]));
    auto bits = std::bit_cast<uint32_t>(peak / 448.f);
    float s = std::bit_cast<float>((bits + 0x7fffffu) & 0x7f800000u);
    for (size_t i = 0; i < count; ++i) {
        float x = block[i] / s;
        float a = std::fmin(std::fabs(x), 448.f);
        auto u = std::bit_cast<uint32_t>(a);
        float v = a < 0x1p-6f ? std::nearbyint(a * 512.f) / 512.f
                              : std::bit_cast<float>((u + 0x7ffffu + ((u >> 20) & 1)) & 0xfff00000u);
        block[i] = bf16(std::copysign(v, x) * s);
    }
}

void swiglu_tile(const Job& j, const uint16_t* x, size_t lat, size_t start, float limit, float weight,
                 size_t qat_block, float* mid) {
    for (size_t i = start; i < start + std::max<size_t>(32, qat_block); i += 4) {
        float a[4], b[4];
        dot4<uint16_t, true>(x, j.first, j.inter, lat, i, a);
        dot4<uint16_t, true>(x, j.second, j.inter, lat, i, b);
        for (int t = 0; t < 4; ++t) {
            float g = bf16(a[t]), u = bf16(b[t]);
            if (limit > 0) {
                g = std::fmin(g, limit);
                u = std::fmax(-limit, std::fmin(u, limit));
            }
            float sigmoid = 1.f / (1.f + std::exp(-g));
            // Even/odd packing stays within each 32-column block (and any QAT block >= 32).
            size_t col = i + t;
            size_t blk = col & ~size_t(31);
            size_t off = col & 31;
            mid[blk + (off >> 1) + ((off & 1) << 4)] = bf16((g * sigmoid) * u * weight);
        }
    }
    if (qat_block)
        qat_fp8(mid + start, qat_block);
}

void first_tile(const Job& j, const uint16_t* x, size_t lat, size_t start, float clamp, float* mid) {
    for (size_t i = start; i < start + 32; i += 4) {
        float a[4];
        const size_t half = j.inter / 2;
        dot4(x, i < half ? j.first : j.second, half, lat, i < half ? i : i - half, a);
        for (int t = 0; t < 4; ++t) {
            // clamped_relu2_bf16_val in mistral5_ops.cu rounds twice.
            float v = a[t] > 0.f ? bf16(clamp * std::tanh(a[t] / clamp)) : 0.f;
            mid[start + (i + t - start) / 2 + (t & 1) * 16] = bf16(v * v);
        }
    }
}

// One logical CPU per physical core before SMT siblings, respecting cpusets.
std::vector<int> core_order(size_t& physical) {
    cpu_set_t allowed;
    std::vector<int> first, siblings;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &allowed))
                continue;
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                          i);
            int lead = i;
            if (auto* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%d", &lead) != 1)
                    lead = i;
                std::fclose(f);
            }
            (lead != i && CPU_ISSET(lead, &allowed) ? siblings : first).push_back(i);
        }
    }
    physical = std::max<size_t>(1, first.size());
    first.insert(first.end(), siblings.begin(), siblings.end());
    return first;
}

struct alignas(64) Counter {
    std::atomic<size_t> value{0};
};

class Pool {
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable wake;
    Counter available, remaining, sleeping, done;
    static constexpr size_t stop = SIZE_MAX, prepare = SIZE_MAX - 1;
    bool down;
    const Job* jobs;
    const uint16_t* input;
    float* output;
    size_t lat, num_jobs;
    bool swiglu;
    float clamp;
    size_t qat_block, tile_width;
    struct Offset {
        size_t tiles, rows;
    };
    std::vector<Offset> offsets;
    std::unique_ptr<float[], decltype(&std::free)> mid{nullptr, &std::free};
    size_t capacity = 0;

    void prepare_tiles() {
        offsets.resize(num_jobs + 1);
        offsets[0] = {};
        for (size_t i = 0; i < num_jobs; ++i) {
            offsets[i + 1] = {offsets[i].tiles + size_t(jobs[i].rows) * (jobs[i].inter / tile_width),
                              offsets[i].rows + jobs[i].rows};
        }
        if (size_t need = offsets.back().tiles * tile_width; need > capacity) {
            // Each tile owns a whole QAT block and complete cache lines.
            mid.reset(static_cast<float*>(std::aligned_alloc(64, need * sizeof(float))));
            if (!mid) std::abort();
            capacity = need;
        }
        down = false;
        publish(offsets.back().tiles);
    }

    void run_tile(size_t ticket) {
        // No worker reads batch state until it owns a ticket. Only the last
        // finished tile advances the phase, so an idle worker cannot stall it.
        if (!down) {
            const auto tile = offsets.back().tiles - ticket;
            size_t index = 0;
            while (tile >= offsets[index + 1].tiles)
                ++index;
            const Job& j = jobs[index];
            const size_t pos = (tile - offsets[index].tiles) * tile_width;
            const size_t r = pos / j.inter;
            auto* out = mid.get() + offsets[index].tiles * tile_width + r * j.inter;
            auto* x = input + j.row_idx[r] * lat;
            if (swiglu)
                swiglu_tile(j, x, lat, pos % j.inter, clamp, j.weight[r], qat_block, out);
            else
                first_tile(j, x, lat, pos % j.inter, clamp, out);
        } else {
            const auto pos = offsets.back().rows * lat - ticket * 32;
            const auto row = pos / lat;
            size_t index = 0;
            while (row >= offsets[index + 1].rows)
                ++index;
            const Job& j = jobs[index];
            const auto r = row - offsets[index].rows;
            const float* act = mid.get() + offsets[index].tiles * tile_width + r * j.inter;
            float* dst = output + j.out_slot[r] * lat;
            for (size_t i = pos % lat; i < pos % lat + 32; i += 4) {
                if (swiglu)
                    dot4<float, true>(act, j.down, lat, j.inter, i, dst + i);
                else
                    dot4(act, j.down, lat, j.inter, i, dst + i);
            }
        }
        if (remaining.value.fetch_sub(1, std::memory_order_acq_rel) != 1)
            return;
        if (!down) {
            down = true;
            publish(offsets.back().rows * (lat / 32));
        } else {
            done.value.store(1, std::memory_order_release);
            done.value.notify_one();
        }
    }

    void worker(int cpu) {
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        for (;;) {
            auto left = available.value.load(std::memory_order_relaxed);
            if (!left) {
                for (int i = 0; i < 16000 && !available.value.load(std::memory_order_relaxed); ++i)
                    _mm_pause();
                if (available.value.load(std::memory_order_relaxed))
                    continue;
                std::unique_lock guard(lock);
                sleeping.value.fetch_add(1);
                wake.wait(guard, [&] { return available.value.load() != 0; });
                sleeping.value.fetch_sub(1);
                continue;
            }
            if (left == stop)
                return;
            if (!available.value.compare_exchange_weak(left, left == prepare ? 0 : left - 1,
                                                       std::memory_order_acquire, std::memory_order_relaxed))
                continue;
            if (left == prepare)
                prepare_tiles();
            else
                run_tile(left);
        }
    }

    void publish(size_t tiles) {
        remaining.value.store(tiles, std::memory_order_relaxed);
        available.value.store(tiles);
        if (sleeping.value.load()) {
            std::lock_guard guard(lock);
            wake.notify_all();
        }
    }

  public:
    explicit Pool(size_t requested) {
        size_t physical;
        auto cpus = core_order(physical);
        size_t n = requested ? requested : std::min<size_t>(physical, 8);
        for (size_t i = 0; i < n; ++i) {
            int cpu = i < cpus.size() ? cpus[i] : -1;
            workers.emplace_back([this, cpu] { worker(cpu); });
        }
        done.value.store(1);
    }
    size_t threads() const { return workers.size(); }

    void wait() {
        for (int i = 0; i < 2000; ++i) {
            if (done.value.load(std::memory_order_acquire))
                return;
            _mm_pause();
        }
        done.value.wait(0);
    }

    void submit(const uint16_t* x, size_t width, bool gated, float limit, size_t block,
                const Job* list, size_t count, float* out) {
        wait();
        if (!count)
            return;
        jobs = list;
        input = x;
        output = out;
        lat = width;
        swiglu = gated;
        clamp = limit;
        qat_block = block;
        tile_width = std::max<size_t>(32, block);
        num_jobs = count;
        done.value.store(0, std::memory_order_relaxed);
        // A worker builds the ragged tile offsets, grows scratch and wakes peers.
        // If any worker is still spinning, no system call is needed here.
        available.value.store(prepare);
        if (sleeping.value.load() == workers.size()) {
            std::lock_guard guard(lock);
            wake.notify_one();
        }
    }

    ~Pool() {
        wait();
        publish(stop);
        for (auto& w : workers)
            w.join();
    }
};
} // namespace

extern "C" {
Pool* m3tis_cpu_mxfp4_create(size_t threads) {
    return new Pool(threads);
}
size_t m3tis_cpu_mxfp4_threads(const Pool* p) {
    return p->threads();
}
void m3tis_cpu_mxfp4_destroy(Pool* p) {
    delete p;
}
void m3tis_cpu_mxfp4_submit(Pool* p, const uint16_t* x, size_t lat, bool swiglu, float clamp, size_t block,
                            const Job* jobs, size_t count, float* out) {
    p->submit(x, lat, swiglu, clamp, block, jobs, count, out);
}
void m3tis_cpu_mxfp4_wait(Pool* p) {
    p->wait();
}
}
