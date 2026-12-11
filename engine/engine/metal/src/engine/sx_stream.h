#pragma once
// metal/src/engine/sx_stream.h - Hot-expert resident GPU arena + Exclusive Tier-2 CPU RAM Victim Cache
// + multi-threaded F_NOCACHE SSD streaming for Qwen4 .strata files (Compact / Balanced / Ultra).
// v13 Hyper:
//   - Tier-1 GPU Metal Arena (greedy freq/stride knapsack, cyclic-scan-proof MRU prefill)
//   - Tier-2 CPU RAM Exclusive Victim Cache (STRATA_METAL_SX_RAM_GB, zero-sudo posix_memalign outside
//     macOS 10.67 GiB Metal cap; pre-warmed from .sxhot ranks N_gpu+1..N_gpu+N_ram; prefill gets
//     free 0.03 ms RAM read hits without ever polluting L2; decode evictions swap L1<->L2!)
//   - Priority worker queues: RAM hits (0.03 ms memcpy) > SSD demand > async l+1/l+2 prefetch.

#include "mtl_rt.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata::metal_engine {

struct SxDescHost {
    uint64_t off;
    int32_t gu, dn, dn_off, body;
};

class SxStream {
public:
    ~SxStream() { close(); }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        if (fd_dec_ >= 0) { ::close(fd_dec_); fd_dec_ = -1; }
        if (l2_ptr_) { std::free(l2_ptr_); l2_ptr_ = nullptr; l2_bytes_ = 0; }
    }

    int pre_k2() const { return pre_k2_; }

    bool init(const std::string& path, uint64_t fo4, const std::vector<SxDescHost>& orig,
              int layers, int n_exp, uint64_t budget_bytes, mtl::Context& cx,
              mtl::Buffer& sx4_out, mtl::Buffer& sxd_out, std::string& err) {
        layers_ = layers;
        n_exp_ = n_exp;
        fo4_ = fo4;
        orig_ = orig;
        const size_t total_exps = orig_.size();

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "sx_stream: cannot open " + path; return false; }
        ::fcntl(fd_, F_NOCACHE, 1);
        decode_cache_ = (std::getenv("STRATA_METAL_SX_DECODE_CACHE") && std::atoi(std::getenv("STRATA_METAL_SX_DECODE_CACHE")) != 0);
        if (decode_cache_) {
            fd_dec_ = ::open(path.c_str(), O_RDONLY);
            if (fd_dec_ < 0) decode_cache_ = false;
        }

        // Group experts by exact body size into size classes (zero arena waste!)
        std::map<uint32_t, std::vector<int>> by_size;
        uint64_t total_file_bytes = 0;
        max_body_ = 0;
        for (size_t i = 0; i < total_exps; ++i) {
            by_size[(uint32_t)orig_[i].body].push_back((int)i);
            total_file_bytes += (uint64_t)orig_[i].body;
            max_body_ = std::max<size_t>(max_body_, (size_t)orig_[i].body);
        }

        exp_cls_.assign(total_exps, -1);
        cls_.clear();
        std::vector<std::vector<int>> cls_ids;
        for (auto& [body, ids] : by_size) {
            SizeClass sc;
            sc.body = body;
            sc.stride = ((uint64_t)body + 4095ull) & ~4095ull;
            sc.total_exps = (int)ids.size();
            const int cid = (int)cls_.size();
            for (int id : ids) exp_cls_[(size_t)id] = cid;
            cls_.push_back(std::move(sc));
            cls_ids.push_back(ids);
        }

        // Load hot-expert frequency profile BEFORE sizing classes so we can run greedy freq/stride knapsack!
        freq_.assign(total_exps, 0);
        if (const char* eh = std::getenv("STRATA_METAL_SX_HOT_CACHE")) hot_path_ = eh;
        else hot_path_ = path + ".sxhot";
        bool loaded_hot = false;
        if (!hot_path_.empty()) {
            std::FILE* hf = std::fopen(hot_path_.c_str(), "rb");
            if (hf) {
                uint32_t magic = 0, cnt = 0;
                if (std::fread(&magic, 4, 1, hf) == 1 && std::fread(&cnt, 4, 1, hf) == 1 &&
                    magic == 0x53584831u && cnt == (uint32_t)total_exps &&
                    std::fread(freq_.data(), sizeof(uint32_t), total_exps, hf) == total_exps) {
                    loaded_hot = true;
                }
                std::fclose(hf);
            }
        }

        if (const char* ep = std::getenv("STRATA_METAL_SX_PREFETCH")) pre_k_ = std::max(0, std::min(32, std::atoi(ep)));
        else pre_k_ = 10;
        if (const char* ep2 = std::getenv("STRATA_METAL_SX_PRE2")) pre_k2_ = std::max(0, std::min(32, std::atoi(ep2)));
        else pre_k2_ = 0;
        if (const char* epm = std::getenv("STRATA_METAL_SX_PRE_MAX")) pre_max_ = std::max(0, std::min(32, std::atoi(epm)));
        else pre_max_ = 8;
        if (const char* ehf = std::getenv("STRATA_METAL_SX_HOT_FRAC")) hot_frac_ = std::max(0.0, std::min(0.95, std::atof(ehf)));
        else hot_frac_ = 0.0;
        pre_pertok_ = (std::getenv("STRATA_METAL_SX_PRE_PERTOK") && std::atoi(std::getenv("STRATA_METAL_SX_PRE_PERTOK")) != 0);
        post_pre_ = (std::getenv("STRATA_METAL_SX_POST_PRE") && std::atoi(std::getenv("STRATA_METAL_SX_POST_PRE")) != 0);
        slru_ = (std::getenv("STRATA_METAL_SX_SLRU") && std::atoi(std::getenv("STRATA_METAL_SX_SLRU")) != 0);
        if (const char* epf = std::getenv("STRATA_METAL_SX_PROB_FRAC")) prob_frac_ = std::max(0.05, std::min(0.50, std::atof(epf)));
        else prob_frac_ = 0.20;
        pmru_ = !(std::getenv("STRATA_METAL_SX_PMRU") && std::atoi(std::getenv("STRATA_METAL_SX_PMRU")) == 0);
        const bool use_knapsack = !(std::getenv("STRATA_METAL_SX_KNAPSACK") && std::atoi(std::getenv("STRATA_METAL_SX_KNAPSACK")) == 0);
        double ram_gb = 0.0;
        if (const char* er = std::getenv("STRATA_METAL_SX_RAM_GB")) ram_gb = std::max(0.0, std::atof(er));
        const uint64_t l2_budget = (uint64_t)(ram_gb * 1073741824.0);

        // Allocate Tier-1 GPU L1 slots per size class
        uint64_t used_bytes = 0;
        for (auto& sc : cls_) {
            sc.n_slots = std::min(sc.total_exps, std::max(32, std::min(sc.total_exps, n_exp_)));
            used_bytes += (uint64_t)sc.n_slots * sc.stride;
        }
        std::vector<std::vector<int>> cls_sorted(cls_.size());
        for (size_t ci = 0; ci < cls_.size(); ++ci) {
            cls_sorted[ci] = cls_ids[ci];
            if (loaded_hot) {
                std::sort(cls_sorted[ci].begin(), cls_sorted[ci].end(), [&](int a, int b) {
                    if (freq_[(size_t)a] != freq_[(size_t)b]) return freq_[(size_t)a] > freq_[(size_t)b];
                    return a < b;
                });
            }
        }
        if (used_bytes > budget_bytes) {
            used_bytes = 0;
            for (auto& sc : cls_) {
                double frac = (double)((uint64_t)sc.total_exps * sc.stride) / std::max<double>(1.0, (double)total_file_bytes);
                int want = (int)(frac * (double)budget_bytes / (double)sc.stride);
                sc.n_slots = std::min(sc.total_exps, std::max(std::min(sc.total_exps, 64), want));
                used_bytes += (uint64_t)sc.n_slots * sc.stride;
            }
        } else if (budget_bytes > used_bytes) {
            if (loaded_hot && use_knapsack) {
                struct Cand { double ratio; int cid; uint64_t stride; };
                std::vector<Cand> cands;
                cands.reserve(total_exps);
                for (size_t ci = 0; ci < cls_.size(); ++ci) {
                    const uint64_t st = cls_[ci].stride;
                    for (size_t k = (size_t)cls_[ci].n_slots; k < cls_sorted[ci].size(); ++k) {
                        cands.push_back({(double)freq_[(size_t)cls_sorted[ci][k]] / (double)st, (int)ci, st});
                    }
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.ratio > b.ratio; });
                for (const auto& c : cands) {
                    if (used_bytes + c.stride <= budget_bytes) {
                        cls_[(size_t)c.cid].n_slots += 1;
                        used_bytes += c.stride;
                    }
                }
            } else {
                const uint64_t rem = budget_bytes - used_bytes;
                uint64_t rem_demand = 0;
                for (auto& sc : cls_) rem_demand += (uint64_t)(sc.total_exps - sc.n_slots) * sc.stride;
                if (rem_demand > 0) {
                    for (auto& sc : cls_) {
                        const uint64_t d = (uint64_t)(sc.total_exps - sc.n_slots) * sc.stride;
                        const uint64_t add_b = (uint64_t)((double)rem * ((double)d / (double)rem_demand));
                        const int add_s = std::min(sc.total_exps - sc.n_slots, (int)(add_b / sc.stride));
                        sc.n_slots += add_s;
                        used_bytes += (uint64_t)add_s * sc.stride;
                    }
                }
            }
        }

        // Allocate Tier-2 CPU RAM L2 slots across remaining non-L1 experts via greedy freq/stride knapsack!
        int total_l2_slots = 0;
        uint64_t l2_used = 0;
        if (l2_budget > 0) {
            if (loaded_hot && use_knapsack) {
                struct Cand { double ratio; int cid; uint64_t stride; };
                std::vector<Cand> cands;
                cands.reserve(total_exps);
                for (size_t ci = 0; ci < cls_.size(); ++ci) {
                    const uint64_t st = cls_[ci].stride;
                    for (size_t k = (size_t)cls_[ci].n_slots; k < cls_sorted[ci].size(); ++k) {
                        cands.push_back({(double)(freq_[(size_t)cls_sorted[ci][k]] + 1u) / (double)st, (int)ci, st});
                    }
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.ratio > b.ratio; });
                for (const auto& c : cands) {
                    auto& sc = cls_[(size_t)c.cid];
                    if (sc.n_slots + sc.l2_slots < sc.total_exps && l2_used + c.stride <= l2_budget) {
                        sc.l2_slots += 1;
                        l2_used += c.stride;
                        ++total_l2_slots;
                    }
                }
            } else {
                uint64_t rem_demand = 0;
                for (auto& sc : cls_) rem_demand += (uint64_t)(sc.total_exps - sc.n_slots) * sc.stride;
                if (rem_demand > 0) {
                    for (auto& sc : cls_) {
                        const uint64_t d = (uint64_t)(sc.total_exps - sc.n_slots) * sc.stride;
                        const uint64_t add_b = (uint64_t)((double)l2_budget * ((double)d / (double)rem_demand));
                        const int add_s = std::min(sc.total_exps - sc.n_slots, (int)(add_b / sc.stride));
                        sc.l2_slots = add_s;
                        l2_used += (uint64_t)add_s * sc.stride;
                        total_l2_slots += add_s;
                    }
                }
            }
        }

        for (size_t ci = 0; ci < cls_.size(); ++ci) {
            std::fprintf(stderr, "strata metal sx_stream: class[%zu] %llu KiB -> L1 %d + L2 %d / %d (%.0f%% RAM)\n",
                         ci, (unsigned long long)(cls_[ci].stride / 1024ull),
                         cls_[ci].n_slots, cls_[ci].l2_slots, cls_[ci].total_exps,
                         100.0 * (double)(cls_[ci].n_slots + cls_[ci].l2_slots) / std::max(1, cls_[ci].total_exps));
        }

        uint64_t cur_off = 0, cur_l2_off = 0;
        int total_slots = 0;
        for (auto& sc : cls_) {
            sc.base_off = cur_off;
            cur_off += (uint64_t)sc.n_slots * sc.stride;
            sc.owner.assign((size_t)sc.n_slots, -1);
            sc.stamp.assign((size_t)sc.n_slots, 0);
            sc.pinned.assign((size_t)sc.n_slots, 0);
            sc.from_prompt.assign((size_t)sc.n_slots, 0);
            sc.pstamp.assign((size_t)sc.n_slots, 0);
            sc.pref_layer.assign((size_t)sc.n_slots, -1);
            sc.prot.assign((size_t)sc.n_slots, 0);
            sc.prot_cnt = 0;
            sc.prot_cap = std::max(0, sc.n_slots - std::max(16, (int)(sc.n_slots * prob_frac_)));
            total_slots += sc.n_slots;

            sc.l2_base_off = cur_l2_off;
            cur_l2_off += (uint64_t)sc.l2_slots * sc.stride;
            sc.l2_owner.assign((size_t)sc.l2_slots, -1);
            sc.l2_stamp.assign((size_t)sc.l2_slots, 0);
        }
        arena_bytes_ = (cur_off + 16383ull) & ~16383ull;

        sx4_out = cx.alloc(arena_bytes_);
        if (!sx4_out.handle) { err = "sx_stream: failed to allocate Metal arena"; return false; }
        arena_ptr_ = sx4_out.as<uint8_t>();

        if (cur_l2_off > 0) {
            l2_bytes_ = (cur_l2_off + 16383ull) & ~16383ull;
            void* p = nullptr;
            if (::posix_memalign(&p, 16384, (size_t)l2_bytes_) == 0 && p) {
                l2_ptr_ = static_cast<uint8_t*>(p);
            } else {
                std::fprintf(stderr, "strata metal sx_stream: WARNING failed to alloc %.2f GiB L2 CPU RAM, disabling L2\n",
                             l2_bytes_ / 1073741824.0);
                l2_bytes_ = 0;
                total_l2_slots = 0;
                for (auto& sc : cls_) { sc.l2_slots = 0; sc.l2_owner.clear(); sc.l2_stamp.clear(); }
            }
        }

        sxd_out = cx.alloc(total_exps * sizeof(SxDescHost));
        if (!sxd_out.handle) { err = "sx_stream: failed to allocate sxd buffer"; return false; }
        sxd_ptr_ = sxd_out.as<SxDescHost>();
        for (size_t i = 0; i < total_exps; ++i) {
            sxd_ptr_[i] = orig_[i];
            sxd_ptr_[i].off = 0;
        }

        where_.assign(total_exps, -1);
        inflight_.assign(total_exps, 0);
        prefetched_.assign(total_exps, 0);
        l2_where_.assign(total_exps, -1);
        l2_inflight_.assign(total_exps, 0);

        // Initial warm fill: top experts -> GPU L1; next hottest -> CPU L2!
        const double t0 = now_ms();
        struct FillJob { int id; int slot; bool is_l2; };
        std::vector<FillJob> fill_jobs;
        std::vector<int> order(total_exps);
        if (loaded_hot) {
            for (size_t i = 0; i < total_exps; ++i) order[i] = (int)i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (freq_[(size_t)a] != freq_[(size_t)b]) return freq_[(size_t)a] > freq_[(size_t)b];
                return a < b;
            });
        } else {
            size_t k = 0;
            for (int e = 0; e < n_exp_; ++e)
                for (int l = 0; l < layers_; ++l)
                    order[k++] = l * n_exp_ + e;
        }
        double ubc_prewarm_gb = 0.0;
        if (const char* eup = std::getenv("STRATA_METAL_SX_UBC_PREWARM_GB")) ubc_prewarm_gb = std::max(0.0, std::atof(eup));
        std::vector<int> ubc_jobs;
        uint64_t ubc_bytes = 0;
        const uint64_t ubc_budget = (decode_cache_ && ubc_prewarm_gb > 0.0) ? (uint64_t)(ubc_prewarm_gb * 1073741824.0) : 0;
        for (int id : order) {
            const int cid = exp_cls_[(size_t)id];
            auto& sc = cls_[(size_t)cid];
            if (sc.fill_cursor < sc.n_slots) {
                const int s = sc.fill_cursor++;
                sc.owner[(size_t)s] = id;
                sc.stamp[(size_t)s] = ++tick_;
                sc.from_prompt[(size_t)s] = 0;
                sc.pref_layer[(size_t)s] = -1;
                if (slru_ && sc.prot_cnt < sc.prot_cap) {
                    sc.prot[(size_t)s] = 1;
                    ++sc.prot_cnt;
                } else {
                    sc.prot[(size_t)s] = 0;
                }
                where_[(size_t)id] = s;
                sxd_ptr_[id].off = sc.base_off + (uint64_t)s * sc.stride;
                fill_jobs.push_back({id, s, false});
            } else if (l2_ptr_ && sc.l2_fill_cursor < sc.l2_slots) {
                const int s = sc.l2_fill_cursor++;
                sc.l2_owner[(size_t)s] = id;
                sc.l2_stamp[(size_t)s] = ++l2_tick_;
                l2_where_[(size_t)id] = s;
                fill_jobs.push_back({id, s, true});
            } else if (ubc_budget > 0 && ubc_bytes + (uint64_t)orig_[(size_t)id].body <= ubc_budget) {
                ubc_jobs.push_back(id);
                ubc_bytes += (uint64_t)orig_[(size_t)id].body;
            }
        }
        if (loaded_hot && hot_frac_ > 0.0) {
            for (auto& sc : cls_) {
                if (sc.fill_cursor > 0) {
                    const int idx = std::min(sc.fill_cursor - 1, std::max(0, (int)(sc.fill_cursor * hot_frac_)));
                    const int id = sc.owner[(size_t)idx];
                    sc.hot_thresh = (id >= 0) ? freq_[(size_t)id] : 0;
                }
            }
        }
        if (loaded_hot) {
            std::fprintf(stderr, "strata metal sx_stream: loaded hot-expert profile from %s (hot_frac=%.2f)\n",
                         hot_path_.c_str(), hot_frac_);
        }
        std::atomic<size_t> fidx{0};
        const int nfill = 8;
        std::vector<std::thread> fth;
        for (int k = 0; k < nfill; ++k) {
            fth.emplace_back([&] {
                for (;;) {
                    size_t j = fidx.fetch_add(1);
                    if (j >= fill_jobs.size()) break;
                    const auto& fj = fill_jobs[j];
                    const auto& sc = cls_[(size_t)exp_cls_[(size_t)fj.id]];
                    uint8_t* dst = fj.is_l2
                        ? (l2_ptr_ + sc.l2_base_off + (uint64_t)fj.slot * sc.stride)
                        : (arena_ptr_ + sc.base_off + (uint64_t)fj.slot * sc.stride);
                    pread_all(dst, (size_t)orig_[(size_t)fj.id].body, fo4_ + orig_[(size_t)fj.id].off);
                }
            });
        }
        for (auto& t : fth) t.join();

        if (!ubc_jobs.empty() && fd_dec_ >= 0) {
            const double tu0 = now_ms();
            std::atomic<size_t> uidx{0};
            std::vector<std::thread> uth;
            for (int k = 0; k < 4; ++k) {
                uth.emplace_back([&] {
                    std::vector<uint8_t> scratch(max_body_);
                    for (;;) {
                        size_t j = uidx.fetch_add(1);
                        if (j >= ubc_jobs.size()) break;
                        const auto& od = orig_[(size_t)ubc_jobs[j]];
                        pread_all_fd(fd_dec_, scratch.data(), (size_t)od.body, fo4_ + od.off);
                    }
                });
            }
            for (auto& t : uth) t.join();
            std::fprintf(stderr, "strata metal sx_stream: pre-warmed clean UBC page cache with %zu experts (%.2f GiB) in %.0f ms\n",
                         ubc_jobs.size(), ubc_bytes / 1073741824.0, now_ms() - tu0);
        }

        stop_ = false;
        static const int n_workers = [] {
            const char* e = std::getenv("STRATA_METAL_SX_THREADS");
            const int v = e ? std::atoi(e) : 8;
            return v < 1 ? 1 : (v > 32 ? 32 : v);
        }();
        for (int k = 0; k < n_workers; ++k) {
            workers_.emplace_back([this] { worker_loop(); });
        }

        const double fill_ms = now_ms() - t0;
        const uint64_t total_filled = arena_bytes_ + l2_bytes_;
        std::fprintf(stderr,
                     "strata metal sx_stream: arena %.2f GiB (%d/%zu L1) + L2 CPU RAM %.2f GiB (%d L2 -> %.1f%% total in RAM, pre1=%d pre2=%d, dec_cache=%d) filled in %.0f ms (%.2f GB/s)\n",
                     arena_bytes_ / 1073741824.0, total_slots, total_exps,
                     l2_bytes_ / 1073741824.0, total_l2_slots,
                     100.0 * (double)(total_slots + total_l2_slots) / std::max<size_t>(1, total_exps),
                     pre_k_, pre_k2_, (int)decode_cache_, fill_ms, (double)total_filled / std::max(1.0, fill_ms * 1e6));
        return true;
    }

    void at_layer(int l, int n_tok, int topk, const int32_t* ids, const float* pred_next,
                  const float* pred_next2 = nullptr, bool is_prompt = false,
                  std::atomic<int>* fill_want = nullptr) {
        const double t0 = now_ms();
        uint8_t seen[512] = {};
        int uniq[512];
        int n_uniq = 0;
        const int total = n_tok * topk;
        for (int k = 0; k < total; ++k) {
            const int e = ids[k];
            if (e >= 0 && e < n_exp_ && !seen[e]) {
                seen[e] = 1;
                uniq[n_uniq++] = e;
            }
        }

        int wait_ids[512];
        int n_wait = 0;
        int layer_hits = 0, layer_pre_hits = 0, layer_l2_hits = 0, layer_ssd_misses = 0;
        uint64_t layer_ssd_bytes = 0;
        {   // STRATA_METAL_SX_TRACE=<file>: decode-step expert accesses for offline cache-policy simulation (off by default)
            static std::FILE* trf = [] { const char* e = std::getenv("STRATA_METAL_SX_TRACE"); return e ? std::fopen(e, "wb") : nullptr; }();
            if (trf && !is_prompt) {
                uint16_t hdr[2] = {(uint16_t) l, (uint16_t) n_uniq};
                std::fwrite(hdr, 2, 2, trf);
                uint16_t rec[512];
                for (int u = 0; u < n_uniq; ++u) {
                    const int id = l * n_exp_ + uniq[u];
                    rec[u] = (uint16_t) ((exp_cls_[(size_t) id] << 12) | (uniq[u] & 0xFFF));
                }
                std::fwrite(rec, 2, (size_t) n_uniq, trf);
                if (l == layers_ - 1) std::fflush(trf);
            }
        }

        {
            std::unique_lock<std::mutex> lk(mu_);
            const uint64_t g = ++gen_;
            // Pass 1: pin all already-resident (or inflight) L1 experts FIRST so misses cannot evict them!
            int miss_exps[512];
            int n_miss = 0;
            for (int u = 0; u < n_uniq; ++u) {
                const int id = l * n_exp_ + uniq[u];
                if (!is_prompt && freq_[(size_t)id] < 0x7fffffffu) ++freq_[(size_t)id];
                const int s = where_[(size_t)id];
                if (s >= 0) {
                    auto& sc = cls_[(size_t)exp_cls_[(size_t)id]];
                    sc.pinned[(size_t)s] = g;
                    const bool was_pref = (prefetched_[(size_t)id] != 0);
                    if (!is_prompt || !pmru_) {
                        sc.stamp[(size_t)s] = ++tick_;
                        sc.from_prompt[(size_t)s] = 0;
                        sc.pref_layer[(size_t)s] = -1;
                        if (slru_ && !is_prompt && !was_pref && !sc.prot[(size_t)s] && sc.prot_cap > 0) {
                            // 2nd+ decode hit -> promote from Probationary to Protected!
                            if (sc.prot_cnt >= sc.prot_cap) {
                                int dem = -1;
                                uint64_t dem_st = UINT64_MAX;
                                for (int k = 0; k < sc.n_slots; ++k) {
                                    if (!sc.prot[(size_t)k] || sc.pinned[(size_t)k] == g) continue;
                                    const int ow = sc.owner[(size_t)k];
                                    if (ow >= 0 && inflight_[(size_t)ow]) continue;
                                    if (sc.stamp[(size_t)k] < dem_st) { dem_st = sc.stamp[(size_t)k]; dem = k; }
                                }
                                if (dem >= 0) {
                                    sc.prot[(size_t)dem] = 0;
                                    sc.stamp[(size_t)dem] = ++tick_;
                                    --sc.prot_cnt;
                                }
                            }
                            if (sc.prot_cnt < sc.prot_cap) {
                                sc.prot[(size_t)s] = 1;
                                ++sc.prot_cnt;
                            }
                        }
                    } else if (sc.from_prompt[(size_t)s]) {
                        sc.pstamp[(size_t)s] = ++ptick_;
                    }
                    if (inflight_[(size_t)id]) {
                        wait_ids[n_wait++] = id;
                    }
                    if (was_pref) {
                        prefetched_[(size_t)id] = 0;
                        ++layer_pre_hits;
                    } else {
                        ++layer_hits;
                    }
                } else {
                    miss_exps[n_miss++] = id;
                }
            }

            // Pass 2: handle GPU L1 misses — check Tier-2 CPU RAM first (0.03 ms memcpy), else NVMe SSD pread!
            bool any_work = false;
            for (int mi = 0; mi < n_miss; ++mi) {
                const int id = miss_exps[mi];
                // If `id` is currently mid-memcpy into L2 (< 0.03 ms), wait cleanly before reading L2
                if (l2_ptr_ && l2_inflight_[(size_t)id]) {
                    cv_done_.wait(lk, [&] { return !l2_inflight_[(size_t)id]; });
                }
                const int cid = exp_cls_[(size_t)id];
                int v = pick_victim_locked(cid, g, l, is_prompt, lk);
                auto& sc = cls_[(size_t)cid];
                const int old = sc.owner[(size_t)v];
                const bool old_was_prompt = (old >= 0) ? (sc.from_prompt[(size_t)v] != 0) : true;
                const bool old_was_pref = (old >= 0) ? (sc.pref_layer[(size_t)v] >= 0) : true;
                if (old >= 0) { where_[(size_t)old] = -1; prefetched_[(size_t)old] = 0; }
                if (sc.prot[(size_t)v]) { sc.prot[(size_t)v] = 0; --sc.prot_cnt; }

                sc.owner[(size_t)v] = id;
                sc.pinned[(size_t)v] = g;
                if (is_prompt && pmru_) {
                    sc.from_prompt[(size_t)v] = 1;
                    sc.pstamp[(size_t)v] = ++ptick_;
                    sc.stamp[(size_t)v] = 0;
                } else {
                    sc.from_prompt[(size_t)v] = 0;
                    sc.stamp[(size_t)v] = ++tick_;
                }
                sc.pref_layer[(size_t)v] = -1;
                where_[(size_t)id] = v;
                inflight_[(size_t)id] = 1;
                prefetched_[(size_t)id] = 0;
                sxd_ptr_[id].off = sc.base_off + (uint64_t)v * sc.stride;

                const bool want_demote = (l2_ptr_ && sc.l2_slots > 0 && !is_prompt && old >= 0 &&
                                          !old_was_prompt && !old_was_pref &&
                                          l2_where_[(size_t)old] < 0 && !l2_inflight_[(size_t)old]);
                const int l2_s = l2_ptr_ ? l2_where_[(size_t)id] : -1;

                if (l2_s >= 0) {
                    // TIER-2 CPU RAM HIT! (0.03 ms memcpy instead of NVMe SSD!)
                    if (want_demote) {
                        // Exclusive L1 <-> L2 swap: detach `id` from L2, attach `old` directly into `l2_s`
                        l2_where_[(size_t)id] = -1;
                        sc.l2_owner[(size_t)l2_s] = old;
                        sc.l2_stamp[(size_t)l2_s] = ++l2_tick_;
                        l2_where_[(size_t)old] = l2_s;
                        l2_inflight_[(size_t)old] = 1;
                        ram_q_.push_back({id, v, l, dec_steps_, JobKind::RAM_SWAP, l2_s, old, is_prompt});
                    } else {
                        // Read-only promote (e.g. prefill hit or transient L1 victim): keep `id` resident in L2!
                        sc.l2_stamp[(size_t)l2_s] = ++l2_tick_;
                        l2_inflight_[(size_t)id] = 1;
                        ram_q_.push_back({id, v, l, dec_steps_, JobKind::RAM_PROMOTE, l2_s, -1, is_prompt});
                    }
                    ++layer_l2_hits;
                } else {
                    // TIER-2 MISS -> NVMe SSD pread (optionally stashing decode victim `old` into L2 LRU first!)
                    int l2_v = want_demote ? try_pick_l2_victim_locked(cid) : -1;
                    if (l2_v >= 0) {
                        const int l2_old = sc.l2_owner[(size_t)l2_v];
                        if (l2_old >= 0) l2_where_[(size_t)l2_old] = -1;
                        sc.l2_owner[(size_t)l2_v] = old;
                        sc.l2_stamp[(size_t)l2_v] = ++l2_tick_;
                        l2_where_[(size_t)old] = l2_v;
                        l2_inflight_[(size_t)old] = 1;
                        demand_q_.push_back({id, v, l, dec_steps_, JobKind::SSD_WITH_DEMOTE, l2_v, old, is_prompt});
                    } else {
                        demand_q_.push_back({id, v, l, dec_steps_, JobKind::SSD_READ, -1, -1, is_prompt});
                    }
                    ++layer_ssd_misses;
                    layer_ssd_bytes += (uint64_t)orig_[(size_t)id].body;
                }
                wait_ids[n_wait++] = id;
                any_work = true;
            }
            if (any_work) cv_work_.notify_all();
            last_gen_ = g;
            last_pre_done_ = false;

            if (n_wait > 0) {
                if (fill_want && layer_ssd_misses > 0) fill_want->fetch_add(1, std::memory_order_release);
                cv_done_.wait(lk, [&] {
                    for (int wi = 0; wi < n_wait; ++wi) if (inflight_[(size_t)wait_ids[wi]]) return false;
                    return true;
                });
                if (fill_want && layer_ssd_misses > 0) fill_want->fetch_sub(1, std::memory_order_release);
            }

            if (!post_pre_ || is_prompt) {
                if (!last_pre_done_) {
                    cancel_and_prefetch_locked(l, n_tok, g, pred_next, pred_next2, is_prompt);
                    last_pre_done_ = true;
                }
            }
        }

        const double dt = now_ms() - t0;
        if (!is_prompt) {
            dec_hits_ += (uint64_t)layer_hits;
            dec_pre_hits_ += (uint64_t)layer_pre_hits;
            dec_l2_hits_ += (uint64_t)layer_l2_hits;
            dec_misses_ += (uint64_t)layer_ssd_misses;
            dec_miss_bytes_ += layer_ssd_bytes;
            dec_wait_ms_ += dt;
            if (l == layers_ - 1) {
                ++dec_steps_;
                if (dec_steps_ % 100 == 0) {
                    const uint64_t tot = dec_hits_ + dec_pre_hits_ + dec_l2_hits_ + dec_misses_;
                    const double ram_hr = tot ? 100.0 * (double)(dec_hits_ + dec_pre_hits_ + dec_l2_hits_) / (double)tot : 0.0;
                    const double l2_hr = tot ? 100.0 * (double)dec_l2_hits_ / (double)tot : 0.0;
                    const double phr = tot ? 100.0 * (double)dec_pre_hits_ / (double)tot : 0.0;
                    std::fprintf(stderr,
                                 "strata metal sx_stream: %llu decode steps: hit %.1f%% (l2 %.1f%%, pref %.1f%%), miss %.1f/step (%.1f MB/step), cut wait %.2f ms/step\n",
                                 (unsigned long long)dec_steps_, ram_hr, l2_hr, phr,
                                 (double)dec_misses_ / (double)dec_steps_,
                                 (double)dec_miss_bytes_ / (double)dec_steps_ / 1e6,
                                 dec_wait_ms_ / (double)dec_steps_);
                }
                if (dec_steps_ % 300 == 0 && !hot_path_.empty()) {
                    const std::string tmp = hot_path_ + ".tmp";
                    if (std::FILE* hf = std::fopen(tmp.c_str(), "wb")) {
                        const uint32_t magic = 0x53584831u, cnt = (uint32_t)freq_.size();
                        std::fwrite(&magic, 4, 1, hf);
                        std::fwrite(&cnt, 4, 1, hf);
                        std::fwrite(freq_.data(), sizeof(uint32_t), freq_.size(), hf);
                        std::fclose(hf);
                        std::rename(tmp.c_str(), hot_path_.c_str());
                    }
                }
            }
        }
    }

    // Runs AFTER GPU event signal (post_cut): cancels stale prefetches + schedules l+1 prefetch in parallel with GPU layer-l MoE!
    void at_layer_post(int l, int n_tok, const float* pred_next, const float* pred_next2 = nullptr) {
        if (!post_pre_ || last_pre_done_) return;
        std::unique_lock<std::mutex> lk(mu_);
        cancel_and_prefetch_locked(l, n_tok, last_gen_, pred_next, pred_next2, false);
        last_pre_done_ = true;
    }

private:
    void cancel_and_prefetch_locked(int l, int n_tok, uint64_t g, const float* pred_next, const float* pred_next2, bool is_prompt) {
        if (!pref_q_.empty()) {
            Job kept[64];
            int n_kept = 0;
            while (!pref_q_.empty()) {
                const auto job = pref_q_.front();
                pref_q_.pop_front();
                if (!is_prompt && pre_k2_ > 0 && job.step == dec_steps_ && job.layer > l && n_kept < 64) {
                    kept[n_kept++] = job;
                } else {
                    const int cid = exp_cls_[(size_t)job.id];
                    auto& sc = cls_[(size_t)cid];
                    if (sc.owner[(size_t)job.slot] == job.id) {
                        sc.owner[(size_t)job.slot] = -1;
                        sc.pref_layer[(size_t)job.slot] = -1;
                        sc.free_hint = job.slot;
                        if (sc.prot[(size_t)job.slot]) { sc.prot[(size_t)job.slot] = 0; --sc.prot_cnt; }
                    }
                    where_[(size_t)job.id] = -1;
                    inflight_[(size_t)job.id] = 0;
                    prefetched_[(size_t)job.id] = 0;
                    if (job.kind == JobKind::RAM_PROMOTE) l2_inflight_[(size_t)job.id] = 0;
                }
            }
            for (int ki = 0; ki < n_kept; ++ki) pref_q_.push_back(kept[ki]);
        }

        bool any_pre = false;
        if (!is_prompt && pre_max_ > 0 && ((pred_next && pre_k_ > 0 && l + 1 < layers_) || (pred_next2 && pre_k2_ > 0 && l + 2 < layers_))) {
            int queued = 0;
            auto enqueue_pred = [&](int target_l, const float* pred, int max_k) {
                if (!pred || max_k <= 0 || target_l >= layers_ || queued >= pre_max_) return;
                int p_ids[64];
                float p_val[64];
                int nk = 0;
                if (pre_pertok_ && n_tok > 1) {
                    float best_score[512];
                    uint8_t picked[512] = {};
                    const int kt = std::min(std::max(1, max_k), 12);
                    for (int t = 0; t < n_tok; ++t) {
                        const float* pr = pred + t * 512;
                        int tidx[12]; float tval[12]; int tn = 0;
                        for (int e = 0; e < n_exp_; ++e) {
                            const float v = pr[e];
                            if (tn < kt) { tidx[tn] = e; tval[tn] = v; ++tn; }
                            else {
                                int mi = 0;
                                for (int j = 1; j < kt; ++j) if (tval[j] < tval[mi]) mi = j;
                                if (v > tval[mi]) { tidx[mi] = e; tval[mi] = v; }
                            }
                        }
                        float floor_v = tval[0];
                        for (int j = 1; j < tn; ++j) floor_v = std::min(floor_v, tval[j]);
                        for (int j = 0; j < tn; ++j) {
                            const int e = tidx[j];
                            const float sc_v = (tval[j] - floor_v) + 1.0f;
                            if (!picked[e]) { picked[e] = 1; best_score[e] = sc_v; }
                            else best_score[e] += sc_v;
                        }
                    }
                    for (int e = 0; e < n_exp_ && nk < 64; ++e) {
                        if (picked[e] && where_[(size_t)(target_l * n_exp_ + e)] < 0) {
                            p_ids[nk] = e; p_val[nk] = best_score[e]; ++nk;
                        }
                    }
                } else {
                    const int K = std::min(max_k, 32);
                    for (int e = 0; e < n_exp_; ++e) {
                        float best_v = pred[e];
                        for (int t = 1; t < n_tok; ++t) best_v = std::max(best_v, pred[t * 512 + e]);
                        if (nk < K) {
                            p_ids[nk] = e; p_val[nk] = best_v; ++nk;
                        } else {
                            int mi = 0;
                            for (int j = 1; j < K; ++j) if (p_val[j] < p_val[mi]) mi = j;
                            if (best_v > p_val[mi]) { p_ids[mi] = e; p_val[mi] = best_v; }
                        }
                    }
                }
                for (int i = 0; i < nk; ++i) {
                    for (int j = i + 1; j < nk; ++j) {
                        if (p_val[j] > p_val[i]) {
                            std::swap(p_val[i], p_val[j]);
                            std::swap(p_ids[i], p_ids[j]);
                        }
                    }
                }
                for (int j = 0; j < nk && queued < pre_max_; ++j) {
                    const int id = target_l * n_exp_ + p_ids[j];
                    if (where_[(size_t)id] >= 0) continue;
                    if (l2_ptr_ && l2_inflight_[(size_t)id]) continue;
                    const int cid = exp_cls_[(size_t)id];
                    int v = try_pick_victim_locked(cid, g, l, /*is_prompt=*/false, /*allow_hot=*/(!slru_ && hot_frac_ <= 0.0));
                    if (v < 0) continue;
                    auto& sc = cls_[(size_t)cid];
                    const int old = sc.owner[(size_t)v];
                    if (old >= 0) { where_[(size_t)old] = -1; prefetched_[(size_t)old] = 0; }
                    if (sc.prot[(size_t)v]) { sc.prot[(size_t)v] = 0; --sc.prot_cnt; }
                    sc.owner[(size_t)v] = id;
                    sc.stamp[(size_t)v] = ++tick_;
                    sc.from_prompt[(size_t)v] = 0;
                    sc.pref_layer[(size_t)v] = (int16_t)target_l;
                    where_[(size_t)id] = v;
                    inflight_[(size_t)id] = 1;
                    prefetched_[(size_t)id] = 1;
                    sxd_ptr_[id].off = sc.base_off + (uint64_t)v * sc.stride;
                    const int l2_s = l2_ptr_ ? l2_where_[(size_t)id] : -1;
                    if (l2_s >= 0) {
                        l2_inflight_[(size_t)id] = 1;
                        pref_q_.push_back({id, v, target_l, dec_steps_, JobKind::RAM_PROMOTE, l2_s, -1, false});
                    } else {
                        pref_q_.push_back({id, v, target_l, dec_steps_, JobKind::SSD_READ, -1, -1, false});
                    }
                    any_pre = true;
                    ++queued;
                }
            };
            enqueue_pred(l + 1, pred_next, pre_k_);
            enqueue_pred(l + 2, pred_next2, pre_k2_);
            if (any_pre) cv_work_.notify_all();
        }
    }

    enum class JobKind : uint8_t { SSD_READ = 0, RAM_PROMOTE = 1, RAM_SWAP = 2, SSD_WITH_DEMOTE = 3 };
    struct SizeClass {
        uint32_t body = 0;
        uint64_t stride = 0;
        uint64_t base_off = 0;
        int total_exps = 0;
        int n_slots = 0;
        int fill_cursor = 0;
        uint32_t hot_thresh = 0;
        std::vector<int> owner;
        std::vector<uint64_t> stamp;
        std::vector<uint64_t> pstamp;
        std::vector<uint64_t> pinned;
        std::vector<uint8_t> from_prompt;
        std::vector<int16_t> pref_layer;
        std::vector<uint8_t> prot;
        int prot_cnt = 0;
        int prot_cap = 0;
        int free_hint = -1;

        // Tier-2 CPU RAM victim cache metadata
        uint64_t l2_base_off = 0;
        int l2_slots = 0;
        int l2_fill_cursor = 0;
        std::vector<int> l2_owner;
        std::vector<uint64_t> l2_stamp;
    };
    struct Job {
        int id;
        int slot;
        int layer;
        uint64_t step;
        JobKind kind;
        int l2_slot;
        int old_id;
        bool is_prompt;
    };

    static double now_ms() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    }

    int try_pick_l2_victim_locked(int cid) const {
        const auto& sc = cls_[(size_t)cid];
        int best = -1;
        uint64_t best_st = UINT64_MAX;
        for (int s = 0; s < sc.l2_slots; ++s) {
            const int ow = sc.l2_owner[(size_t)s];
            if (ow < 0) return s;
            if (l2_inflight_[(size_t)ow]) continue;
            if (sc.l2_stamp[(size_t)s] < best_st) {
                best_st = sc.l2_stamp[(size_t)s];
                best = s;
            }
        }
        return best;
    }

    int try_pick_victim_locked(int cid, uint64_t g, int cur_l, bool is_prompt, bool allow_hot) const {
        const auto& sc = cls_[(size_t)cid];
        const uint32_t hth = sc.hot_thresh;
        if (sc.free_hint >= 0 && sc.free_hint < sc.n_slots && sc.owner[(size_t)sc.free_hint] < 0 && sc.pinned[(size_t)sc.free_hint] != g) {
            return sc.free_hint;
        }

        if (is_prompt && pmru_) {
            int best_p = -1, best_d = -1, best_ph = -1;
            uint64_t best_pst = 0, best_dst = UINT64_MAX, best_ph_st = UINT64_MAX;
            for (int s = 0; s < sc.n_slots; ++s) {
                if (sc.pinned[(size_t)s] == g) continue;
                const int ow = sc.owner[(size_t)s];
                if (ow < 0) return s;
                if (inflight_[(size_t)ow]) continue;
                if (sc.from_prompt[(size_t)s]) {
                    if (sc.pstamp[(size_t)s] >= best_pst) {
                        best_pst = sc.pstamp[(size_t)s];
                        best_p = s;
                    }
                } else if (best_p < 0) {
                    if (slru_ && sc.prot[(size_t)s]) {
                        if (sc.stamp[(size_t)s] < best_ph_st) {
                            best_ph_st = sc.stamp[(size_t)s];
                            best_ph = s;
                        }
                    } else if (sc.stamp[(size_t)s] < best_dst) {
                        best_dst = sc.stamp[(size_t)s];
                        best_d = s;
                    }
                }
            }
            return best_p >= 0 ? best_p : (best_d >= 0 ? best_d : best_ph);
        }

        int best_sp = -1, best_lru = -1, best_hot = -1;
        uint64_t best_sp_st = UINT64_MAX, best_lru_st = UINT64_MAX, best_hot_st = UINT64_MAX;
        for (int s = 0; s < sc.n_slots; ++s) {
            if (sc.pinned[(size_t)s] == g) continue;
            const int ow = sc.owner[(size_t)s];
            if (ow < 0) return s;
            if (inflight_[(size_t)ow]) continue;
            const uint64_t st = sc.stamp[(size_t)s];
            const int pl = (int)sc.pref_layer[(size_t)s];
            if (pl >= 0 && pl != cur_l + 1 && pl != cur_l + 2) {
                if (st < best_sp_st) { best_sp_st = st; best_sp = s; }
            } else if (slru_) {
                if (sc.prot[(size_t)s]) {
                    if (allow_hot && st < best_hot_st) { best_hot_st = st; best_hot = s; }
                } else {
                    if (st < best_lru_st) { best_lru_st = st; best_lru = s; }
                }
            } else if (hth > 0 && freq_[(size_t)ow] >= hth && !sc.from_prompt[(size_t)s] && pl < 0) {
                if (allow_hot && st < best_hot_st) { best_hot_st = st; best_hot = s; }
            } else {
                if (st < best_lru_st) { best_lru_st = st; best_lru = s; }
            }
        }
        if (best_sp >= 0) return best_sp;
        if (best_lru >= 0) return best_lru;
        return best_hot;
    }

    int pick_victim_locked(int cid, uint64_t g, int cur_l, bool is_prompt, std::unique_lock<std::mutex>& lk) {
        for (;;) {
            int v = try_pick_victim_locked(cid, g, cur_l, is_prompt, /*allow_hot=*/true);
            if (v >= 0) return v;
            cv_done_.wait(lk);
        }
    }

    void pread_all_fd(int fd, uint8_t* dst, size_t len, uint64_t off) const {
        size_t got = 0;
        while (got < len) {
            ssize_t r = ::pread(fd, dst + got, len - got, (off_t)(off + got));
            if (r <= 0) {
                std::fprintf(stderr, "strata metal sx_stream: pread failed at off=%llu len=%zu\n",
                             (unsigned long long)(off + got), len - got);
                std::exit(6);
            }
            got += (size_t)r;
        }
    }

    void pread_all(uint8_t* dst, size_t len, uint64_t off) const {
        pread_all_fd(fd_, dst, len, off);
    }

    void worker_loop() {
        std::vector<uint8_t> tmp;
        if (l2_ptr_ && max_body_ > 0) tmp.resize(max_body_);
        for (;;) {
            Job job{-1, -1, -1, 0, JobKind::SSD_READ, -1, -1, false};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || !ram_q_.empty() || !demand_q_.empty() || !pref_q_.empty(); });
                if (stop_ && ram_q_.empty() && demand_q_.empty()) break;
                if (!ram_q_.empty()) {
                    job = ram_q_.front();
                    ram_q_.pop_front();
                } else if (!demand_q_.empty()) {
                    job = demand_q_.front();
                    demand_q_.pop_front();
                } else if (!pref_q_.empty()) {
                    job = pref_q_.front();
                    pref_q_.pop_front();
                } else {
                    continue;
                }
            }
            const auto& sc = cls_[(size_t)exp_cls_[(size_t)job.id]];
            const auto& od = orig_[(size_t)job.id];
            uint8_t* l1_dst = arena_ptr_ + sc.base_off + (uint64_t)job.slot * sc.stride;
            if (job.kind == JobKind::RAM_PROMOTE) {
                const uint8_t* l2_src = l2_ptr_ + sc.l2_base_off + (uint64_t)job.l2_slot * sc.stride;
                std::memcpy(l1_dst, l2_src, (size_t)od.body);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    inflight_[(size_t)job.id] = 0;
                    l2_inflight_[(size_t)job.id] = 0;
                }
                cv_done_.notify_all();
            } else if (job.kind == JobKind::RAM_SWAP) {
                uint8_t* l2_buf = l2_ptr_ + sc.l2_base_off + (uint64_t)job.l2_slot * sc.stride;
                const size_t ob = (size_t)orig_[(size_t)job.old_id].body;
                std::memcpy(tmp.data(), l1_dst, ob);
                std::memcpy(l1_dst, l2_buf, (size_t)od.body);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    inflight_[(size_t)job.id] = 0;
                }
                cv_done_.notify_all();
                std::memcpy(l2_buf, tmp.data(), ob);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    l2_inflight_[(size_t)job.old_id] = 0;
                }
                cv_done_.notify_all();
            } else if (job.kind == JobKind::SSD_WITH_DEMOTE) {
                uint8_t* l2_dst = l2_ptr_ + sc.l2_base_off + (uint64_t)job.l2_slot * sc.stride;
                std::memcpy(l2_dst, l1_dst, (size_t)orig_[(size_t)job.old_id].body);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    l2_inflight_[(size_t)job.old_id] = 0;
                }
                cv_done_.notify_all();
                const int rfd = (decode_cache_ && !job.is_prompt && fd_dec_ >= 0) ? fd_dec_ : fd_;
                pread_all_fd(rfd, l1_dst, (size_t)od.body, fo4_ + od.off);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    inflight_[(size_t)job.id] = 0;
                }
                cv_done_.notify_all();
            } else {
                const int rfd = (decode_cache_ && !job.is_prompt && fd_dec_ >= 0) ? fd_dec_ : fd_;
                pread_all_fd(rfd, l1_dst, (size_t)od.body, fo4_ + od.off);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    inflight_[(size_t)job.id] = 0;
                }
                cv_done_.notify_all();
            }
        }
    }

    int fd_ = -1, fd_dec_ = -1;
    int layers_ = 0, n_exp_ = 0, pre_k_ = 10, pre_k2_ = 0, pre_max_ = 8;
    bool pmru_ = true, decode_cache_ = false, pre_pertok_ = false, slru_ = false, post_pre_ = false, last_pre_done_ = false;
    uint64_t last_gen_ = 0;
    double hot_frac_ = 0.0, prob_frac_ = 0.20;
    size_t max_body_ = 0;
    uint64_t fo4_ = 0, arena_bytes_ = 0, l2_bytes_ = 0, tick_ = 0, ptick_ = 0, l2_tick_ = 0, gen_ = 0;
    uint8_t* arena_ptr_ = nullptr;
    uint8_t* l2_ptr_ = nullptr;
    SxDescHost* sxd_ptr_ = nullptr;
    std::vector<SxDescHost> orig_;
    std::vector<SizeClass> cls_;
    std::vector<int> exp_cls_;
    std::vector<int> where_, l2_where_;
    std::vector<uint8_t> inflight_, l2_inflight_;
    std::vector<uint8_t> prefetched_;
    std::vector<uint32_t> freq_;
    std::string hot_path_;

    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::deque<Job> ram_q_, demand_q_, pref_q_;
    std::vector<std::thread> workers_;
    bool stop_ = false;

    uint64_t dec_steps_ = 0, dec_hits_ = 0, dec_pre_hits_ = 0, dec_l2_hits_ = 0, dec_misses_ = 0, dec_miss_bytes_ = 0;
    double dec_wait_ms_ = 0.0;
};

} // namespace strata::metal_engine
