// SPDX-License-Identifier: MIT
// GIL-free POSIX C++17 SSD mmap + VMA-invariant MADV_DONTNEED/POSIX_FADV_DONTNEED +
// per-thread /proc/self/task/<tid>/io & RUSAGE_THREAD telemetry + 8 GiB UMA Page-Cache Quota Manager
// for Hy4.1 Native BF16 Engram shards (offset 152, 192B/row) and DS1214 Q8_0 Engram GGUF (offset 192, 272B/row).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t kHyDim = 96;
constexpr size_t kHyRowBytes = kHyDim * sizeof(uint16_t); // 192 bytes
constexpr size_t kDsHeadDim = 256;
constexpr size_t kDsBlocksPerRow = 8;
constexpr size_t kDsBlockBytes = 34; // 2B fp16 scale + 32B int8 quants
constexpr size_t kDsRowBytes = kDsBlocksPerRow * kDsBlockBytes; // 272 bytes

float g_fp16_lut[65536];
size_t g_page_size = 4096;
std::once_flag g_init_once;

float ieee_fp16_to_fp32_scalar(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

void init_globals() {
    for (uint32_t i = 0; i < 65536; ++i) {
        g_fp16_lut[i] = ieee_fp16_to_fp32_scalar(static_cast<uint16_t>(i));
    }
#if !defined(_WIN32)
    long psz = ::sysconf(_SC_PAGESIZE);
    if (psz > 0) g_page_size = static_cast<size_t>(psz);
#endif
}

uint64_t monotonic_ns() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

struct ThreadIoSnap {
    uint64_t tid_read_bytes = 0;
    uint64_t rusage_read_bytes = 0;
    uint64_t majflt = 0;
};

#if !defined(_WIN32)
uint64_t read_tls_task_io_read_bytes() {
    struct TlsProcIo {
        int fd = -1;
        TlsProcIo() {
            pid_t tid = static_cast<pid_t>(::syscall(SYS_gettid));
            char path[64];
            std::snprintf(path, sizeof(path), "/proc/self/task/%d/io", static_cast<int>(tid));
            fd = ::open(path, O_RDONLY | O_CLOEXEC);
        }
        ~TlsProcIo() {
            if (fd >= 0) ::close(fd);
        }
    };
    thread_local TlsProcIo tls_io;
    if (tls_io.fd < 0) return 0;
    char buf[512];
    ssize_t n = ::pread(tls_io.fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) return 0;
    buf[n] = '\0';
    const char* p = std::strstr(buf, "\nread_bytes: ");
    if (!p) {
        if (std::strncmp(buf, "read_bytes: ", 12) == 0) p = buf + 12;
        else return 0;
    } else {
        p += 13;
    }
    return std::strtoull(p, nullptr, 10);
}

ThreadIoSnap take_thread_io_snap() {
    struct rusage ru{};
    ::getrusage(RUSAGE_THREAD, &ru);
    uint64_t tid_rb = read_tls_task_io_read_bytes();
    uint64_t rusage_rb = static_cast<uint64_t>(ru.ru_inblock) * 512ULL;
    return ThreadIoSnap{
        tid_rb > 0 ? tid_rb : rusage_rb,
        rusage_rb,
        static_cast<uint64_t>(ru.ru_majflt),
    };
}
#else
ThreadIoSnap take_thread_io_snap() { return ThreadIoSnap{}; }
#endif

uint64_t shuffle_in_bucket(uint64_t row_id, uint64_t offset, uint64_t prime, uint64_t seed, int slot, int col) {
    uint64_t r = row_id - offset;
    uint64_t salt = seed * 64ULL + static_cast<uint64_t>(slot) * 24ULL + static_cast<uint64_t>(col) + 1ULL;
    uint64_t x = r + (0x9E3779B97F4A7C15ULL * salt);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return offset + (x % prime);
}

#if !defined(_WIN32)
// Sliding 8 GiB UMA Page-Cache Quota Manager with Soft (10 GiB) / Hard (6 GiB) MemAvailable protection.
class UmaPageCacheQuotaManager {
public:
    struct PageRef {
        uint8_t table_id; // 0..3: Hy4, 4: DS
        uint64_t page_idx;
        bool operator<(const PageRef& o) const noexcept {
            return (table_id != o.table_id) ? (table_id < o.table_id) : (page_idx < o.page_idx);
        }
        bool operator==(const PageRef& o) const noexcept {
            return table_id == o.table_id && page_idx == o.page_idx;
        }
    };

    struct TableBinding {
        int fd = -1;
        uint8_t* base = nullptr;
        size_t file_size = 0;
    };

    UmaPageCacheQuotaManager() {
        meminfo_fd_ = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (const char* env_q = std::getenv("HY4_PAGE_CACHE_QUOTA_MIB")) {
            unsigned long long mib = std::strtoull(env_q, nullptr, 10);
            if (mib >= 256ULL && mib <= 65536ULL) {
                quota_bytes_ = static_cast<size_t>(mib) << 20;
            }
        }
        refresh_meminfo_locked();
    }
    ~UmaPageCacheQuotaManager() {
        if (meminfo_fd_ >= 0) ::close(meminfo_fd_);
    }

    void bind_table(uint8_t table_id, int fd, uint8_t* base, size_t file_size) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (table_id < 5) {
            tables_[table_id] = TableBinding{fd, base, file_size};
        }
    }

    void unbind_table(uint8_t table_id) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (table_id < 5) {
            tables_[table_id] = TableBinding{-1, nullptr, 0};
        }
    }

    void record_and_enforce(uint8_t table_id, const std::vector<std::pair<size_t, size_t>>& merged_page_ranges) {
        if (merged_page_ranges.empty()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t psz = g_page_size;
        const size_t max_pages = quota_bytes_ / psz;
        const size_t batch_pages = (64ULL << 20) / psz;  // 64 MiB amortized batch eviction

        for (const auto& pr : merged_page_ranges) {
            for (size_t p = pr.first; p <= pr.second; ++p) {
                ring_.push_back(PageRef{table_id, static_cast<uint64_t>(p)});
            }
        }

        const bool periodic_check = ((++step_counter_ & 63ULL) == 0);
        if (periodic_check) {
            refresh_meminfo_locked();
        }

        // Hard guard: only flush when tracked Engram ring holds > 256 MiB AND (MemAvailable < 6.0 GiB OR MemFree < 1.5 GiB)
        const size_t active_ring_pages = (ring_.size() > head_) ? (ring_.size() - head_) : 0;
        const size_t min_flush_pages = (256ULL << 20) / psz;
        if (periodic_check && active_ring_pages > min_flush_pages && (last_avail_gib_x10_ < 60 || last_free_mib_ < 1536)) {
            flush_all_locked();
            return;
        }

        const size_t eff_max = (last_avail_gib_x10_ < 100) ? (max_pages / 2) : max_pages;
        if (ring_.size() - head_ > eff_max + batch_pages) {
            const size_t to_evict = (ring_.size() - head_) - eff_max;
            evict_oldest_locked(to_evict);
        }
    }

    void reset_ring() {
        std::lock_guard<std::mutex> lk(mtx_);
        ring_.clear();
        head_ = 0;
    }

private:
    int meminfo_fd_ = -1;
    size_t quota_bytes_ = (8ULL << 30);
    uint64_t last_avail_gib_x10_ = 200;
    uint64_t last_free_mib_ = 16384;
    uint64_t step_counter_ = 0;
    size_t head_ = 0;
    TableBinding tables_[5]{};
    std::vector<PageRef> ring_;
    std::mutex mtx_;

    void refresh_meminfo_locked() {
        if (meminfo_fd_ < 0) return;
        char buf[768];
        ssize_t n = ::pread(meminfo_fd_, buf, sizeof(buf) - 1, 0);
        if (n <= 0) return;
        buf[n] = '\0';
        if (const char* pa = std::strstr(buf, "MemAvailable:")) {
            pa += 13;
            while (*pa == ' ' || *pa == '\t') ++pa;
            uint64_t kib = std::strtoull(pa, nullptr, 10);
            last_avail_gib_x10_ = (kib * 10ULL) / (1024ULL * 1024ULL);
        }
        if (const char* pf = std::strstr(buf, "MemFree:")) {
            pf += 8;
            while (*pf == ' ' || *pf == '\t') ++pf;
            uint64_t kib = std::strtoull(pf, nullptr, 10);
            last_free_mib_ = kib / 1024ULL;
        }
    }

    void evict_range(const TableBinding& tb, uint64_t start_p, uint64_t num_p) const {
        if (!tb.base || tb.fd < 0 || num_p == 0) return;
        const size_t psz = g_page_size;
        const size_t off = static_cast<size_t>(start_p) * psz;
        if (off >= tb.file_size) return;
        const size_t len = std::min<size_t>(static_cast<size_t>(num_p) * psz, tb.file_size - off);
        (void)::madvise(tb.base + off, len, MADV_DONTNEED);
        (void)::posix_fadvise(tb.fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }

    void evict_oldest_locked(size_t count) {
        std::vector<PageRef> batch(ring_.begin() + head_, ring_.begin() + head_ + count);
        head_ += count;
        if (head_ >= 131072 && head_ * 2 >= ring_.size()) {
            ring_.erase(ring_.begin(), ring_.begin() + head_);
            head_ = 0;
        }
        std::sort(batch.begin(), batch.end());
        batch.erase(std::unique(batch.begin(), batch.end()), batch.end());
        size_t i = 0;
        while (i < batch.size()) {
            const uint8_t tid = batch[i].table_id;
            const uint64_t sp = batch[i].page_idx;
            uint64_t ep = sp;
            ++i;
            while (i < batch.size() && batch[i].table_id == tid && batch[i].page_idx <= ep + 1) {
                ep = batch[i].page_idx;
                ++i;
            }
            if (tid < 5) evict_range(tables_[tid], sp, ep - sp + 1);
        }
    }

    void flush_all_locked() {
        for (const auto& tb : tables_) {
            if (tb.base && tb.fd >= 0 && tb.file_size > 0) {
                (void)::madvise(tb.base, tb.file_size, MADV_DONTNEED);
                (void)::posix_fadvise(tb.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
        ring_.clear();
        head_ = 0;
    }
};

UmaPageCacheQuotaManager& quota_mgr() {
    static UmaPageCacheQuotaManager inst;
    return inst;
}

uint64_t madvise_and_collect_merged_pages(
    const uint8_t* base,
    size_t file_size,
    const std::vector<std::pair<size_t, size_t>>& byte_spans,
    std::vector<std::pair<size_t, size_t>>& out_page_ranges
) {
    out_page_ranges.clear();
    if (byte_spans.empty()) return 0;
    const size_t psz = g_page_size;
    uint64_t total_pages = 0;
    size_t cur_first = byte_spans[0].first / psz;
    size_t cur_last = (byte_spans[0].second - 1) / psz;
    auto flush_span = [&](size_t p0, size_t p1) {
        size_t off = p0 * psz;
        size_t len = (p1 - p0 + 1) * psz;
        if (off < file_size) {
            if (off + len > file_size) len = file_size - off;
            ::madvise(const_cast<uint8_t*>(base + off), len, MADV_WILLNEED);
            out_page_ranges.emplace_back(p0, p1);
            total_pages += (p1 - p0 + 1);
        }
    };
    for (size_t i = 1; i < byte_spans.size(); ++i) {
        size_t p0 = byte_spans[i].first / psz;
        size_t p1 = (byte_spans[i].second - 1) / psz;
        if (p0 <= cur_last + 1) {
            if (p1 > cur_last) cur_last = p1;
        } else {
            flush_span(cur_first, cur_last);
            cur_first = p0;
            cur_last = p1;
        }
    }
    flush_span(cur_first, cur_last);
    return total_pages;
}

// VMA-invariant cache drop: NEVER calls munmap while mapped; unmaps PTEs via MADV_DONTNEED
// and immediately invalidates clean page-cache folios via POSIX_FADV_DONTNEED under exclusive lock!
int64_t safe_drop_page_cache_locked(int fd, const uint8_t* base, size_t file_size) {
    if (fd < 0 || !base || file_size == 0) return -1;
    const size_t psz = g_page_size;
    if (::madvise(const_cast<uint8_t*>(base), file_size, MADV_DONTNEED) != 0) return -2;
    if (::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) return -3;
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    const size_t num_pages = file_size / psz;
    if (num_pages == 0) return 0;
    const size_t samples = std::min<size_t>(num_pages, 4096);
    const size_t stride = std::max<size_t>(1, num_pages / samples);
    int64_t resident = 0;
    unsigned char vec = 0;
    for (size_t i = 0; i < samples; ++i) {
        size_t off = (i * stride) * psz;
        if (off + psz <= file_size) {
            if (::mincore(const_cast<uint8_t*>(base + off), psz, &vec) == 0 && (vec & 1)) {
                ++resident;
            }
        }
    }
    return resident;
}
#endif

struct HyBf16Table {
    mutable std::shared_mutex rw_mu;
    int fd = -1;
    const uint8_t* map_base = nullptr;
    size_t file_size = 0;
    size_t data_offset = 0;
    int64_t num_rows = 0;
    int table_id = 0;

    size_t cache_slots = 0;
    size_t cache_mask = 0;
    std::vector<uint64_t> cache_tags;
    std::vector<uint16_t> cache_data;
    std::mutex cache_mu;
};

struct DsQ8Table {
    mutable std::shared_mutex rw_mu;
    int fd = -1;
    const uint8_t* map_base = nullptr;
    size_t file_size = 0;
    size_t data_offset = 192;
    int64_t num_rows = 0;

    uint64_t head_offsets[48]{};
    uint64_t head_primes[48]{};
    int num_bucket_cols = 0;
    bool has_bucket_meta = false;

    size_t cache_slots = 0;
    size_t cache_mask = 0;
    std::vector<uint64_t> cache_tags;
    std::vector<float> cache_data;
    std::mutex cache_mu;
};

HyBf16Table g_hy_tables[4];
DsQ8Table g_ds_table;

} // namespace

extern "C" {

struct FetchMetrics {
    uint64_t start_ns;
    uint64_t end_ns;
    int64_t selected_tokens;
    int64_t total_lookups;
    int64_t unique_rows;
    int64_t cache_hits;
    uint64_t madvise_pages;
    uint64_t proc_read_bytes_delta; // Thread-isolated physical read_bytes delta!
};

int hy4_open_bf16_table(int slot_idx, const char* path, int64_t expected_rows, size_t expected_offset, size_t hot_cache_slots) {
    std::call_once(g_init_once, init_globals);
    if (slot_idx < 0 || slot_idx >= 4 || !path) return -1;
    if (hot_cache_slots != 0 && (hot_cache_slots & (hot_cache_slots - 1)) != 0) return -22; // Fail-closed non-power-of-2
#if defined(_WIN32)
    return -99;
#else
    HyBf16Table& t = g_hy_tables[slot_idx];
    std::unique_lock<std::shared_mutex> lk(t.rw_mu);
    quota_mgr().unbind_table(static_cast<uint8_t>(slot_idx));
    if (t.map_base) {
        ::munmap(const_cast<uint8_t*>(t.map_base), t.file_size);
        t.map_base = nullptr;
    }
    if (t.fd >= 0) {
        ::close(t.fd);
        t.fd = -1;
    }
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -2;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return -3;
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    if (fsize < 16) {
        ::close(fd);
        return -4;
    }
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8) {
        ::close(fd);
        return -5;
    }
    size_t data_start = 8 + static_cast<size_t>(hdr_len);
    if (data_start != expected_offset) {
        ::close(fd);
        return -6;
    }
    size_t expected_fsize = data_start + static_cast<size_t>(expected_rows) * kHyRowBytes;
    if (fsize != expected_fsize) {
        ::close(fd);
        return -7;
    }
    void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        return -8;
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    t.fd = fd;
    t.map_base = static_cast<const uint8_t*>(ptr);
    t.file_size = fsize;
    t.data_offset = data_start;
    t.num_rows = expected_rows;
    t.table_id = slot_idx + 1;
    t.cache_slots = hot_cache_slots;
    t.cache_mask = hot_cache_slots > 0 ? (hot_cache_slots - 1) : 0;
    if (hot_cache_slots > 0) {
        t.cache_tags.assign(hot_cache_slots, UINT64_MAX);
        t.cache_data.assign(hot_cache_slots * kHyDim, 0);
    } else {
        t.cache_tags.clear();
        t.cache_data.clear();
    }
    quota_mgr().bind_table(static_cast<uint8_t>(slot_idx), fd, static_cast<uint8_t*>(ptr), fsize);
    return 0;
#endif
}

int hy4_close_bf16_table(int slot_idx, int drop_cache) {
    if (slot_idx < 0 || slot_idx >= 4) return -1;
#if !defined(_WIN32)
    HyBf16Table& t = g_hy_tables[slot_idx];
    std::unique_lock<std::shared_mutex> lk(t.rw_mu);
    quota_mgr().unbind_table(static_cast<uint8_t>(slot_idx));
    if (t.map_base && drop_cache) {
        (void)::madvise(const_cast<uint8_t*>(t.map_base), t.file_size, MADV_DONTNEED);
    }
    if (t.fd >= 0 && drop_cache) {
        (void)::posix_fadvise(t.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (t.map_base) {
        ::munmap(const_cast<uint8_t*>(t.map_base), t.file_size);
        t.map_base = nullptr;
    }
    if (t.fd >= 0) {
        ::close(t.fd);
        t.fd = -1;
    }
    t.cache_tags.clear();
    t.cache_data.clear();
    t.cache_slots = 0;
    t.cache_mask = 0;
#endif
    return 0;
}

int64_t hy4_drop_cache_bf16(int slot_idx) {
    if (slot_idx < 0 || slot_idx >= 4) return -1;
#if !defined(_WIN32)
    HyBf16Table& t = g_hy_tables[slot_idx];
    std::unique_lock<std::shared_mutex> lk(t.rw_mu);
    {
        std::lock_guard<std::mutex> clk(t.cache_mu);
        if (t.cache_slots > 0) std::fill(t.cache_tags.begin(), t.cache_tags.end(), UINT64_MAX);
    }
    quota_mgr().reset_ring();
    return safe_drop_page_cache_locked(t.fd, t.map_base, t.file_size);
#else
    return -1;
#endif
}

int hy4_fetch_bf16_dedup(
    int slot_idx,
    const int32_t* hashes_in,
    int64_t num_tokens,
    int num_heads,
    int32_t* local_ids_out,
    uint16_t* unique_bf16_out,
    FetchMetrics* metrics_out
) {
    if (slot_idx < 0 || slot_idx >= 4) return -1;
    HyBf16Table& t = g_hy_tables[slot_idx];
    std::shared_lock<std::shared_mutex> rlk(t.rw_mu);
    if (!t.map_base || t.fd < 0) return -2;

    ThreadIoSnap io0 = take_thread_io_snap();
    uint64_t t0 = monotonic_ns();
    int64_t total_cells = num_tokens * num_heads;
    if (total_cells <= 0) {
        if (metrics_out) *metrics_out = FetchMetrics{t0, monotonic_ns(), num_tokens, 0, 0, 0, 0, 0};
        return 0;
    }

    std::vector<int64_t> valid_ids;
    valid_ids.reserve(static_cast<size_t>(total_cells));
    for (int64_t i = 0; i < total_cells; ++i) {
        int64_t rid = hashes_in[i];
        if (rid < -1 || rid >= t.num_rows) return -10;
        if (rid >= 0) valid_ids.push_back(rid);
    }
    int64_t total_lookups = static_cast<int64_t>(valid_ids.size());
    if (valid_ids.empty()) {
        for (int64_t i = 0; i < total_cells; ++i) local_ids_out[i] = -1;
        if (metrics_out) *metrics_out = FetchMetrics{t0, monotonic_ns(), num_tokens, 0, 0, 0, 0, 0};
        return 0;
    }

    std::sort(valid_ids.begin(), valid_ids.end());
    valid_ids.erase(std::unique(valid_ids.begin(), valid_ids.end()), valid_ids.end());
    int64_t U = static_cast<int64_t>(valid_ids.size());

    for (int64_t i = 0; i < total_cells; ++i) {
        int64_t rid = hashes_in[i];
        if (rid < 0) {
            local_ids_out[i] = -1;
        } else {
            auto it = std::lower_bound(valid_ids.begin(), valid_ids.end(), rid);
            local_ids_out[i] = static_cast<int32_t>(it - valid_ids.begin());
        }
    }

    int64_t cache_hits = 0;
    std::vector<int64_t> miss_u_indices;
    miss_u_indices.reserve(static_cast<size_t>(U));
    std::vector<std::pair<size_t, size_t>> miss_spans;
    miss_spans.reserve(static_cast<size_t>(U));

    if (t.cache_slots > 0) {
        std::lock_guard<std::mutex> clk(t.cache_mu);
        const size_t mask = t.cache_mask;
        for (int64_t u = 0; u < U; ++u) {
            uint64_t rid = static_cast<uint64_t>(valid_ids[u]);
            uint64_t tag = (static_cast<uint64_t>(t.table_id) << 40) | rid;
            size_t slot = (rid * 0x9E3779B97F4A7C15ULL) & mask;
            if (t.cache_tags[slot] == tag) {
                std::memcpy(unique_bf16_out + u * kHyDim, &t.cache_data[slot * kHyDim], kHyRowBytes);
                ++cache_hits;
            } else {
                miss_u_indices.push_back(u);
                size_t off = t.data_offset + static_cast<size_t>(rid) * kHyRowBytes;
                miss_spans.emplace_back(off, off + kHyRowBytes);
            }
        }
    } else {
        for (int64_t u = 0; u < U; ++u) {
            miss_u_indices.push_back(u);
            size_t off = t.data_offset + static_cast<size_t>(valid_ids[u]) * kHyRowBytes;
            miss_spans.emplace_back(off, off + kHyRowBytes);
        }
    }

    uint64_t madv_pages = 0;
#if !defined(_WIN32)
    if (!miss_spans.empty()) {
        std::vector<std::pair<size_t, size_t>> page_ranges;
        page_ranges.reserve(miss_spans.size());
        madv_pages = madvise_and_collect_merged_pages(t.map_base, t.file_size, miss_spans, page_ranges);
        for (size_t m = 0; m < miss_u_indices.size(); ++m) {
            int64_t u = miss_u_indices[m];
            size_t off = miss_spans[m].first;
            std::memcpy(unique_bf16_out + u * kHyDim, t.map_base + off, kHyRowBytes);
        }
        if (t.cache_slots > 0) {
            std::lock_guard<std::mutex> clk(t.cache_mu);
            const size_t mask = t.cache_mask;
            for (int64_t u : miss_u_indices) {
                uint64_t rid = static_cast<uint64_t>(valid_ids[u]);
                uint64_t tag = (static_cast<uint64_t>(t.table_id) << 40) | rid;
                size_t slot = (rid * 0x9E3779B97F4A7C15ULL) & mask;
                t.cache_tags[slot] = tag;
                std::memcpy(&t.cache_data[slot * kHyDim], unique_bf16_out + u * kHyDim, kHyRowBytes);
            }
        }
        quota_mgr().record_and_enforce(static_cast<uint8_t>(slot_idx), page_ranges);
    }
#endif

    uint64_t t1 = monotonic_ns();
    ThreadIoSnap io1 = take_thread_io_snap();
    uint64_t rb_delta = (io1.tid_read_bytes >= io0.tid_read_bytes) ? (io1.tid_read_bytes - io0.tid_read_bytes) : 0;
    if (metrics_out) {
        *metrics_out = FetchMetrics{t0, t1, num_tokens, total_lookups, U, cache_hits, madv_pages, rb_delta};
    }
    return static_cast<int>(U);
}

int ds_open_q8_table_v2(
    const char* path,
    int64_t expected_rows,
    size_t data_offset,
    const int64_t* head_offsets,
    const int64_t* head_primes,
    int num_bucket_cols,
    size_t hot_cache_slots
) {
    std::call_once(g_init_once, init_globals);
    if (!path) return -1;
    if (hot_cache_slots != 0 && (hot_cache_slots & (hot_cache_slots - 1)) != 0) return -22;
    if (num_bucket_cols != 0 && num_bucket_cols != 24 && num_bucket_cols != 48) return -23;
#if defined(_WIN32)
    return -99;
#else
    std::unique_lock<std::shared_mutex> lk(g_ds_table.rw_mu);
    quota_mgr().unbind_table(4);
    if (g_ds_table.map_base) {
        ::munmap(const_cast<uint8_t*>(g_ds_table.map_base), g_ds_table.file_size);
        g_ds_table.map_base = nullptr;
    }
    if (g_ds_table.fd >= 0) {
        ::close(g_ds_table.fd);
        g_ds_table.fd = -1;
    }
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -2;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return -3;
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    char magic[4]{};
    if (::pread(fd, magic, 4, 0) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        ::close(fd);
        return -4;
    }
    size_t expected_fsize = data_offset + static_cast<size_t>(expected_rows) * kDsRowBytes;
    if (fsize != expected_fsize) {
        ::close(fd);
        return -5;
    }
    void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        return -6;
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    g_ds_table.fd = fd;
    g_ds_table.map_base = static_cast<const uint8_t*>(ptr);
    g_ds_table.file_size = fsize;
    g_ds_table.data_offset = data_offset;
    g_ds_table.num_rows = expected_rows;
    std::memset(g_ds_table.head_offsets, 0, sizeof(g_ds_table.head_offsets));
    std::memset(g_ds_table.head_primes, 0, sizeof(g_ds_table.head_primes));
    if (head_offsets && head_primes && num_bucket_cols > 0) {
        for (int c = 0; c < num_bucket_cols; ++c) {
            g_ds_table.head_offsets[c] = static_cast<uint64_t>(head_offsets[c]);
            g_ds_table.head_primes[c] = static_cast<uint64_t>(head_primes[c]);
        }
        g_ds_table.num_bucket_cols = num_bucket_cols;
        g_ds_table.has_bucket_meta = true;
    } else {
        g_ds_table.num_bucket_cols = 0;
        g_ds_table.has_bucket_meta = false;
    }
    g_ds_table.cache_slots = hot_cache_slots;
    g_ds_table.cache_mask = hot_cache_slots > 0 ? (hot_cache_slots - 1) : 0;
    if (hot_cache_slots > 0) {
        g_ds_table.cache_tags.assign(hot_cache_slots, UINT64_MAX);
        g_ds_table.cache_data.assign(hot_cache_slots * kDsHeadDim, 0.0f);
    } else {
        g_ds_table.cache_tags.clear();
        g_ds_table.cache_data.clear();
    }
    quota_mgr().bind_table(4, fd, static_cast<uint8_t*>(ptr), fsize);
    return 0;
#endif
}

int ds_open_q8_table(
    const char* path,
    int64_t expected_rows,
    size_t data_offset,
    const int64_t* head_offsets24,
    const int64_t* head_primes24,
    size_t hot_cache_slots
) {
    int ncols = (head_offsets24 && head_primes24) ? 24 : 0;
    return ds_open_q8_table_v2(path, expected_rows, data_offset, head_offsets24, head_primes24, ncols, hot_cache_slots);
}

int ds_close_q8_table(int drop_cache) {
#if !defined(_WIN32)
    std::unique_lock<std::shared_mutex> lk(g_ds_table.rw_mu);
    quota_mgr().unbind_table(4);
    if (g_ds_table.map_base && drop_cache) {
        (void)::madvise(const_cast<uint8_t*>(g_ds_table.map_base), g_ds_table.file_size, MADV_DONTNEED);
    }
    if (g_ds_table.fd >= 0 && drop_cache) {
        (void)::posix_fadvise(g_ds_table.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (g_ds_table.map_base) {
        ::munmap(const_cast<uint8_t*>(g_ds_table.map_base), g_ds_table.file_size);
        g_ds_table.map_base = nullptr;
    }
    if (g_ds_table.fd >= 0) {
        ::close(g_ds_table.fd);
        g_ds_table.fd = -1;
    }
    g_ds_table.cache_tags.clear();
    g_ds_table.cache_data.clear();
    g_ds_table.cache_slots = 0;
    g_ds_table.cache_mask = 0;
#endif
    return 0;
}

int64_t ds_drop_cache_q8() {
#if !defined(_WIN32)
    std::unique_lock<std::shared_mutex> lk(g_ds_table.rw_mu);
    {
        std::lock_guard<std::mutex> clk(g_ds_table.cache_mu);
        if (g_ds_table.cache_slots > 0) {
            std::fill(g_ds_table.cache_tags.begin(), g_ds_table.cache_tags.end(), UINT64_MAX);
        }
    }
    quota_mgr().reset_ring();
    return safe_drop_page_cache_locked(g_ds_table.fd, g_ds_table.map_base, g_ds_table.file_size);
#else
    return -1;
#endif
}

int ds_fetch_q8_slot_dequant(
    int ds_slot,
    const int64_t* row_ids_in,
    int64_t num_tokens,
    int shuffled_mode,
    uint64_t shuffle_seed,
    float* out_f32,
    FetchMetrics* metrics_out
) {
    if (ds_slot < 0 || ds_slot > 1) return -25;
    std::shared_lock<std::shared_mutex> rlk(g_ds_table.rw_mu);
    if (!g_ds_table.map_base || g_ds_table.fd < 0) return -2;
    const int base_col = ds_slot * 24;
    if (g_ds_table.has_bucket_meta && (base_col + 24 > g_ds_table.num_bucket_cols)) {
        return -24;
    }
    if (shuffled_mode && !g_ds_table.has_bucket_meta) {
        return -26;
    }
    ThreadIoSnap io0 = take_thread_io_snap();
    uint64_t t0 = monotonic_ns();
    if (num_tokens <= 0) {
        if (metrics_out) *metrics_out = FetchMetrics{t0, monotonic_ns(), 0, 0, 0, 0, 0, 0};
        return 0;
    }

    int64_t total_cells = num_tokens * 24;
    std::vector<int64_t> eff_ids(static_cast<size_t>(total_cells), -1);
    std::vector<int64_t> valid_ids;
    valid_ids.reserve(static_cast<size_t>(total_cells));

    for (int64_t t = 0; t < num_tokens; ++t) {
        for (int c = 0; c < 24; ++c) {
            int64_t rid = row_ids_in[t * 24 + c];
            if (rid < -1 || rid >= g_ds_table.num_rows) return -10;
            if (rid >= 0) {
                if (g_ds_table.has_bucket_meta) {
                    const uint64_t off_c = g_ds_table.head_offsets[base_col + c];
                    const uint64_t prm_c = g_ds_table.head_primes[base_col + c];
                    const uint64_t urid = static_cast<uint64_t>(rid);
                    if (urid < off_c || urid >= off_c + prm_c) {
                        // Fail-closed physical table-region & prime-bucket boundary guard!
                        return -11;
                    }
                    if (shuffled_mode) {
                        rid = static_cast<int64_t>(shuffle_in_bucket(
                            urid,
                            off_c,
                            prm_c,
                            shuffle_seed,
                            static_cast<uint64_t>(ds_slot),
                            static_cast<uint64_t>(c)
                        ));
                    }
                }
                eff_ids[t * 24 + c] = rid;
                valid_ids.push_back(rid);
            }
        }
    }

    int64_t total_lookups = static_cast<int64_t>(valid_ids.size());
    if (valid_ids.empty()) {
        std::memset(out_f32, 0, static_cast<size_t>(num_tokens) * 6144 * sizeof(float));
        if (metrics_out) *metrics_out = FetchMetrics{t0, monotonic_ns(), num_tokens, 0, 0, 0, 0, 0};
        return 0;
    }

    std::sort(valid_ids.begin(), valid_ids.end());
    valid_ids.erase(std::unique(valid_ids.begin(), valid_ids.end()), valid_ids.end());
    int64_t U = static_cast<int64_t>(valid_ids.size());

    std::vector<float> unique_decoded(static_cast<size_t>(U) * kDsHeadDim);
    int64_t cache_hits = 0;
    std::vector<int64_t> miss_u;
    miss_u.reserve(static_cast<size_t>(U));
    std::vector<std::pair<size_t, size_t>> miss_spans;
    miss_spans.reserve(static_cast<size_t>(U));

    if (g_ds_table.cache_slots > 0) {
        std::lock_guard<std::mutex> clk(g_ds_table.cache_mu);
        const size_t mask = g_ds_table.cache_mask;
        for (int64_t u = 0; u < U; ++u) {
            uint64_t rid = static_cast<uint64_t>(valid_ids[u]);
            uint64_t tag = (5ULL << 40) | rid;
            size_t slot = (rid * 0x9E3779B97F4A7C15ULL) & mask;
            if (g_ds_table.cache_tags[slot] == tag) {
                std::memcpy(&unique_decoded[u * kDsHeadDim], &g_ds_table.cache_data[slot * kDsHeadDim], kDsHeadDim * sizeof(float));
                ++cache_hits;
            } else {
                miss_u.push_back(u);
                size_t off = g_ds_table.data_offset + static_cast<size_t>(rid) * kDsRowBytes;
                miss_spans.emplace_back(off, off + kDsRowBytes);
            }
        }
    } else {
        for (int64_t u = 0; u < U; ++u) {
            miss_u.push_back(u);
            size_t off = g_ds_table.data_offset + static_cast<size_t>(valid_ids[u]) * kDsRowBytes;
            miss_spans.emplace_back(off, off + kDsRowBytes);
        }
    }

    uint64_t madv_pages = 0;
#if !defined(_WIN32)
    if (!miss_spans.empty()) {
        std::vector<std::pair<size_t, size_t>> page_ranges;
        page_ranges.reserve(miss_spans.size());
        madv_pages = madvise_and_collect_merged_pages(g_ds_table.map_base, g_ds_table.file_size, miss_spans, page_ranges);
        for (size_t m = 0; m < miss_u.size(); ++m) {
            int64_t u = miss_u[m];
            const uint8_t* row_ptr = g_ds_table.map_base + miss_spans[m].first;
            float* dst = &unique_decoded[u * kDsHeadDim];
            for (size_t b = 0; b < kDsBlocksPerRow; ++b) {
                const uint8_t* blk = row_ptr + b * kDsBlockBytes;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, sizeof(uint16_t));
                float scale = g_fp16_lut[d_bits];
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* dblk = dst + b * 32;
                for (int j = 0; j < 32; ++j) {
                    dblk[j] = scale * static_cast<float>(qs[j]);
                }
            }
        }
        if (g_ds_table.cache_slots > 0) {
            std::lock_guard<std::mutex> clk(g_ds_table.cache_mu);
            const size_t mask = g_ds_table.cache_mask;
            for (int64_t u : miss_u) {
                uint64_t rid = static_cast<uint64_t>(valid_ids[u]);
                uint64_t tag = (5ULL << 40) | rid;
                size_t slot = (rid * 0x9E3779B97F4A7C15ULL) & mask;
                g_ds_table.cache_tags[slot] = tag;
                std::memcpy(&g_ds_table.cache_data[slot * kDsHeadDim], &unique_decoded[u * kDsHeadDim], kDsHeadDim * sizeof(float));
            }
        }
        quota_mgr().record_and_enforce(4, page_ranges);
    }
#endif

    for (int64_t t = 0; t < num_tokens; ++t) {
        float* t_dst = out_f32 + t * 6144;
        for (int c = 0; c < 24; ++c) {
            int64_t rid = eff_ids[t * 24 + c];
            float* c_dst = t_dst + c * kDsHeadDim;
            if (rid < 0) {
                std::memset(c_dst, 0, kDsHeadDim * sizeof(float));
            } else {
                auto it = std::lower_bound(valid_ids.begin(), valid_ids.end(), rid);
                int64_t u = static_cast<int64_t>(it - valid_ids.begin());
                std::memcpy(c_dst, &unique_decoded[u * kDsHeadDim], kDsHeadDim * sizeof(float));
            }
        }
    }

    uint64_t t1 = monotonic_ns();
    ThreadIoSnap io1 = take_thread_io_snap();
    uint64_t rb_delta = (io1.tid_read_bytes >= io0.tid_read_bytes) ? (io1.tid_read_bytes - io0.tid_read_bytes) : 0;
    if (metrics_out) {
        *metrics_out = FetchMetrics{t0, t1, num_tokens, total_lookups, U, cache_hits, madv_pages, rb_delta};
    }
    return static_cast<int>(U);
}

int ds_fetch_q8_dequant(
    const int64_t* row_ids_in,
    int64_t num_tokens,
    int shuffled_mode,
    uint64_t shuffle_seed,
    float* out_f32,
    FetchMetrics* metrics_out
) {
    return ds_fetch_q8_slot_dequant(0, row_ids_in, num_tokens, shuffled_mode, shuffle_seed, out_f32, metrics_out);
}

int fetch_layer1_dual(
    int serial_mode,
    const int32_t* hy_l1_hashes,
    int64_t hy_num_tokens,
    int hy_num_heads,
    int32_t* hy_local_ids_out,
    uint16_t* hy_unique_bf16_out,
    FetchMetrics* hy_metrics_out,
    const int64_t* ds_row_ids,
    int64_t ds_num_tokens,
    int ds_shuffled_mode,
    uint64_t ds_shuffle_seed,
    float* ds_out_f32,
    FetchMetrics* ds_metrics_out,
    int* hy_rc_out,
    int* ds_rc_out
) {
    int rc_hy = 0;
    int rc_ds = 0;
    if (serial_mode == 0) {
        // Persistent worker thread avoids per-token clone3() + /proc/self/task/<tid>/io open/close storm!
        struct PersistentHyWorker {
            std::mutex m;
            std::condition_variable cv_req;
            std::condition_variable cv_done;
            std::function<void()> fn;
            bool has_work = false;
            bool stop = false;
            std::thread th;
            PersistentHyWorker() {
                th = std::thread([this]() {
                    for (;;) {
                        std::function<void()> job;
                        {
                            std::unique_lock<std::mutex> lk(m);
                            cv_req.wait(lk, [this]() { return has_work || stop; });
                            if (stop && !has_work) return;
                            job = std::move(fn);
                        }
                        job();
                        {
                            std::lock_guard<std::mutex> lk(m);
                            has_work = false;
                        }
                        cv_done.notify_one();
                    }
                });
            }
            ~PersistentHyWorker() {
                {
                    std::lock_guard<std::mutex> lk(m);
                    stop = true;
                }
                cv_req.notify_one();
                if (th.joinable()) th.join();
            }
            void run_async(std::function<void()> job) {
                std::lock_guard<std::mutex> lk(m);
                fn = std::move(job);
                has_work = true;
                cv_req.notify_one();
            }
            void wait_done() {
                std::unique_lock<std::mutex> lk(m);
                cv_done.wait(lk, [this]() { return !has_work; });
            }
        };
        static PersistentHyWorker s_worker;
        static std::mutex s_call_mtx;
        std::lock_guard<std::mutex> call_lk(s_call_mtx);
        s_worker.run_async([&]() {
            rc_hy = hy4_fetch_bf16_dedup(
                0, hy_l1_hashes, hy_num_tokens, hy_num_heads, hy_local_ids_out, hy_unique_bf16_out, hy_metrics_out
            );
        });
        rc_ds = ds_fetch_q8_dequant(
            ds_row_ids, ds_num_tokens, ds_shuffled_mode, ds_shuffle_seed, ds_out_f32, ds_metrics_out
        );
        s_worker.wait_done();
    } else {
        rc_hy = hy4_fetch_bf16_dedup(
            0, hy_l1_hashes, hy_num_tokens, hy_num_heads, hy_local_ids_out, hy_unique_bf16_out, hy_metrics_out
        );
        rc_ds = ds_fetch_q8_dequant(
            ds_row_ids, ds_num_tokens, ds_shuffled_mode, ds_shuffle_seed, ds_out_f32, ds_metrics_out
        );
    }
    if (hy_rc_out) *hy_rc_out = rc_hy;
    if (ds_rc_out) *ds_rc_out = rc_ds;
    return (rc_hy < 0 || rc_ds < 0) ? -1 : 0;
}

} // extern "C"
