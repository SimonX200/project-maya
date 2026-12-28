// src/ds4/ds4_lane_ccd.hpp - C11 (Research/improve-cpu-code/PLAN-ds4-gpu-cpu-lane.md): the CCD-affine
// CPU lane (MAYA_DS4_LANE_CCD=1) - whole experts to the L3 / CCD groups of the lane's CPUs, so an
// expert's rows stay in one CCD's L3 across tokens instead of spreading over every CCD's.
//
// CPU-only (no GPU headers): shared by src/ds4/ds4_model.cu and tests/ds4_lane_ccd_test.cpp.  The
// grouping mirrors project-maya-Tools/maya_cache_bench.cpp (ccd_groups, lines 167-182; the contiguous
// balanced slices of pass_ccd, lines 808-835).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

/// The gate: only "1" enables (the convention of lane_wave_enabled in ds4_lane_wave.hpp).
inline bool lane_ccd_enabled(const char* env_val) {
    return env_val != nullptr && std::strcmp(env_val, "1") == 0;
}

/// The L3 domain of a CPU: its cpu's index3 shared_cpu_list (the CPUs sharing that L3), trimmed;
/// empty where sysfs does not say (a non-Linux host, or no index3 there).
inline std::string lane_ccd_l3_domain(int cpu) {
    const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                          "/cache/index3/shared_cpu_list";
    std::FILE* f = std::fopen(p.c_str(), "r");
    if (f == nullptr) return {};
    char buf[4096];
    const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
    std::fclose(f);
    if (!ok) return {};
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

/// Group CPUs by their L3 domain, groups ordered by their first CPU (maya_cache_bench.cpp's
/// ccd_groups).  `domain` gives a CPU's group key; an empty key anywhere (sysfs did not say) yields
/// no groups at all - the CCD lane stays off and the lane runs as before.
inline std::vector<std::vector<int>> lane_ccd_group_by(
    const std::vector<int>& cpus, const std::function<std::string(int)>& domain) {
    std::vector<std::pair<std::string, std::vector<int>>> keyed;
    for (int c : cpus) {
        const std::string d = domain(c);
        if (d.empty()) return {};
        bool placed = false;
        for (auto& g : keyed)
            if (g.first == d) {
                g.second.push_back(c);
                placed = true;
                break;
            }
        if (!placed) keyed.emplace_back(d, std::vector<int>{ c });
    }
    std::vector<std::vector<int>> groups;
    groups.reserve(keyed.size());
    for (auto& g : keyed) groups.push_back(std::move(g.second));
    return groups;
}

/// The lane's CPUs grouped by their L3 / CCD (sysfs index3/shared_cpu_list); empty where sysfs does
/// not say - the CCD lane stays off (the fallback path).
inline std::vector<std::vector<int>> lane_ccd_groups(const std::vector<int>& cpus) {
    return lane_ccd_group_by(cpus, lane_ccd_l3_domain);
}

/// Whether the groups can carry the CCD lane: at least two of them, every one with at least two CPUs
/// (one for its driver, at least one for a worker).
inline bool lane_ccd_groups_usable(const std::vector<std::vector<int>>& groups) {
    if (groups.size() < 2) return false;
    for (const auto& g : groups)
        if (g.size() < 2) return false;
    return true;
}

/// The smallest lane call (in entries) the CCD path takes.  A group's pool is that L3 domain's CPUs
/// only - 6 of a 48-CPU lane's - so a call of fewer entries than groups leaves the other groups idle
/// and computes on ne x (group - 1) threads instead of every lane CPU: decode hands the lane one or
/// two experts a layer, and there the CCD division is a several-fold loss (measured on l28, EPYC
/// 7Y43: lane_ms 3.9 -> 46).  Below the threshold the call runs on the stock pools over all the lane's
/// CPUs, as it does with the gate off - the same rows a job, the same bits.
/// MAYA_DS4_LANE_CCD_MIN=N overrides: `0` takes every call (C11's first behaviour), any other number is
/// that many entries; unset or not a whole number: one entry a group.  Fewer than two groups: 0 (no CCD lane).
inline int lane_ccd_min_ne(const char* env_val, int groups) {
    if (groups < 2) return 0;
    if (env_val != nullptr && *env_val != '\0') {
        char* end = nullptr;
        const long v = std::strtol(env_val, &end, 10);
        if (end != env_val && *end == '\0') return v < 0 ? 0 : (int) v;
    }
    return groups;
}

/// Whole-entry assignment (C11): `ne` entries over `G` groups as contiguous balanced slices - the
/// first `rem` groups take base + 1, the rest base (maya_cache_bench.cpp's pass_ccd) - so every entry
/// stays whole on one group and one row block.  Groups beyond the entries get nothing (ne < G: only
/// ne groups are active).
inline std::vector<std::vector<int>> lane_ccd_slices(int ne, int G) {
    std::vector<std::vector<int>> slices((size_t) std::max(0, G));
    if (ne <= 0 || G <= 0) return slices;
    const int base = ne / G, rem = ne % G;
    int at = 0;
    for (int g = 0; g < G; ++g) {
        const int cnt = base + (g < rem ? 1 : 0);
        for (int i = 0; i < cnt; ++i) slices[(size_t) g].push_back(at + i);
        at += cnt;
    }
    return slices;
}

/// The sticky gate (MAYA_DS4_LANE_CCD_STICKY=1, alias DS4_LANE_CCD_STICKY): only "1" enables; off by
/// default (contiguous slices, lane_ccd_slices).
inline bool lane_ccd_sticky_enabled(const char* env_val) { return lane_ccd_enabled(env_val); }

/// Deterministic expert -> group map for the sticky mode (C11).  With counts: the experts in
/// descending count (ties by expert id) each take the group with the least assigned count so far
/// (ties: the lowest group id) - the profile's hot experts spread one per group before the rest fill
/// in, balanced by the counts.  Without counts (none given, or all zero): FNV-1a 64 of the expert id
/// over G - deterministic, no profile needed.  Pure: `counts` is read, never written (the expert
/// profile stays read-only).
inline std::vector<int> lane_ccd_sticky_map(int n_exp, int G, const uint64_t* counts) {
    std::vector<int> map((size_t) std::max(0, n_exp), 0);
    if (n_exp <= 0 || G <= 1) return map;
    uint64_t total = 0;
    if (counts != nullptr)
        for (int e = 0; e < n_exp; ++e) total += counts[(size_t) e];
    if (counts == nullptr || total == 0) {   // (the hash fallback)
        for (int e = 0; e < n_exp; ++e) {
            const uint64_t ev = (uint64_t) (uint32_t) e;   // (avoid shifting a signed int past its width)
            uint64_t h = 14676698179346656037ULL;   // FNV-1a 64, as maya_cache_bench's hash gate
            for (int b = 0; b < 8; ++b) {
                h ^= (ev >> (8 * b)) & 0xff;
                h *= 1099511628211ULL;
            }
            map[(size_t) e] = (int) (h % (uint64_t) G);
        }
        return map;
    }
    std::vector<int> ord((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) ord[(size_t) e] = e;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return counts[(size_t) a] > counts[(size_t) b]; });
    std::vector<uint64_t> used((size_t) G, 0);
    for (int e : ord) {
        int best = 0;
        for (int g = 1; g < G; ++g)
            if (used[(size_t) g] < used[(size_t) best]) best = g;
        map[(size_t) e] = best;
        // +1: an uncounted expert still weighs something, so zero-count experts spread over the
        // groups instead of all landing in the least-weighted one
        used[(size_t) best] += counts[(size_t) e] + 1u;
    }
    return map;
}

/// One group's job table for one call (C11): its entries whole, the row blocks of the gate / up and
/// the down steps, and the row ranges of cpu_experts_iq's step0 / step2 with NH == 1 (one part: a
/// group's rows are the expert's rows) - r0 = band * R clamped to the rows, r1 = min(rows, r0 + R) -
/// so every row of every entry belongs to exactly one job, whichever group and block size runs it
/// (the same sums, bit for bit).  The flow's waits follow the same split (flow_gu_wait /
/// flow_q_wait): an entry's gate / up jobs count GB, its h quant waits for all of them and counts 1,
/// and every down job waits for that 1 - all within the group.
struct LaneCcdJobs {
    std::vector<int> ents;   // the group's entries (indices into the call's ents), whole
    int RB = 0, RD = 0;      // rows a gate / up, a down job covers
    int GB = 0, DB = 0;      // blocks per entry: gate / up, down
    int gu_r0(int j) const { return GB > 0 ? (j % GB) * RB : 0; }
    int gu_r1(int j, int rows) const { return std::min(rows, gu_r0(j) + RB); }
    int down_r0(int j) const { return DB > 0 ? (j % DB) * RD : 0; }
    int down_r1(int j, int rows) const { return std::min(rows, down_r0(j) + RD); }
    int gu_jobs() const { return (int) ents.size() * GB; }
    int down_jobs() const { return (int) ents.size() * DB; }
    int flow_gu_wait() const { return GB; }   // (an entry's h quant waits for its gate / up jobs)
    int flow_q_wait() const { return 1; }     // (its down jobs wait for its h quantized)
};

/// The job table of one group: `RB` / `RD` the row blocks of the group's call (lane_row_block with
/// the group's thread count, stock 64), GB / DB their block counts over `rows_gu` / `rows_down` rows
/// (ceil), the entries whole.
inline LaneCcdJobs lane_ccd_make_jobs(std::vector<int> ents, int rows_gu, int rows_down, int RB, int RD) {
    LaneCcdJobs j;
    j.ents = std::move(ents);
    j.RB = RB;
    j.RD = RD;
    j.GB = RB > 0 ? (rows_gu + RB - 1) / RB : 0;
    j.DB = RD > 0 ? (rows_down + RD - 1) / RD : 0;
    return j;
}

}  // namespace maya::ds4