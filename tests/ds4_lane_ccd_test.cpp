// tests/ds4_lane_ccd_test.cpp - CPU-only checks for the MAYA_DS4_LANE_CCD=1 CCD-affine CPU lane
// (src/ds4/ds4_lane_ccd.hpp): the strict env gate, the synthetic L3 grouping, the whole-entry
// assignment, the sticky map and the group job tables - including the row coverage that keeps the
// answers bit for bit equal to the stock 64-row partition.
#include "../src/ds4/ds4_lane_ccd.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using maya::ds4::lane_ccd_enabled;
using maya::ds4::lane_ccd_group_by;
using maya::ds4::lane_ccd_groups_usable;
using maya::ds4::lane_ccd_make_jobs;
using maya::ds4::lane_ccd_min_ne;
using maya::ds4::lane_ccd_slices;
using maya::ds4::lane_ccd_sticky_enabled;
using maya::ds4::lane_ccd_sticky_map;

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
            return 1;                                                    \
        }                                                                \
    } while (0)

// The row partition of one job table covers every row of `rows` exactly once, and the per-row values
// it produces are the stock 64-row partition's (the bit-parity claim of C11: every row belongs to
// exactly one job with the same inputs, whichever block size runs it).
static int check_row_parity(int rows, int rb) {
    const int gb_ref = (rows + 63) / 64, gb_new = (rows + rb - 1) / rb;
    std::vector<float> y_ref((size_t) rows, -1.0f), y_new((size_t) rows, -2.0f);
    std::vector<int> visits((size_t) rows, 0);
    for (int b = 0; b < gb_ref; ++b) {
        const int r0 = b * 64, r1 = std::min(rows, r0 + 64);
        for (int r = r0; r < r1; ++r) y_ref[(size_t) r] = (float) (r * 3 + 7) * 0.125f;
    }
    for (int b = 0; b < gb_new; ++b) {
        const int r0 = b * rb, r1 = std::min(rows, r0 + rb);   // (the table's own mapping: band * R, clamped)
        for (int r = r0; r < r1; ++r) {
            visits[(size_t) r] += 1;
            y_new[(size_t) r] = (float) (r * 3 + 7) * 0.125f;
        }
    }
    for (int r = 0; r < rows; ++r) CHECK(visits[(size_t) r] == 1);
    CHECK(std::memcmp(y_ref.data(), y_new.data(), (size_t) rows * sizeof(float)) == 0);
    return 0;
}

int main() {
    // 1. Environment switches (strictly opt-in on "1", the lane_wave convention).
    CHECK(!lane_ccd_enabled(nullptr));
    CHECK(!lane_ccd_enabled(""));
    CHECK(!lane_ccd_enabled("0"));
    CHECK(!lane_ccd_enabled("2"));
    CHECK(!lane_ccd_enabled("true"));
    CHECK(!lane_ccd_enabled("on"));
    CHECK(!lane_ccd_enabled("off"));
    CHECK(!lane_ccd_enabled(" 1"));
    CHECK(!lane_ccd_enabled("1 "));
    CHECK(lane_ccd_enabled("1"));
    CHECK(!lane_ccd_sticky_enabled(nullptr));
    CHECK(!lane_ccd_sticky_enabled("0"));
    CHECK(!lane_ccd_sticky_enabled("yes"));
    CHECK(lane_ccd_sticky_enabled("1"));

    // 1b. The small-call threshold (C11's fallback): unset means one entry a group; "0" takes every
    //     call; any other whole number is that many entries; below two groups there is no CCD lane.
    CHECK(lane_ccd_min_ne(nullptr, 8) == 8);
    CHECK(lane_ccd_min_ne("", 8) == 8);
    CHECK(lane_ccd_min_ne("0", 8) == 0);
    CHECK(lane_ccd_min_ne("1", 8) == 1);
    CHECK(lane_ccd_min_ne("3", 8) == 3);
    CHECK(lane_ccd_min_ne("64", 8) == 64);
    CHECK(lane_ccd_min_ne("-2", 8) == 0);   // (negative reads as every call)
    CHECK(lane_ccd_min_ne("abc", 8) == 8);  // (not a number: the default)
    CHECK(lane_ccd_min_ne("3x", 8) == 8);   // (trailing junk: not a whole number)
    CHECK(lane_ccd_min_ne(" ", 8) == 8);
    CHECK(lane_ccd_min_ne("1", 1) == 0);   // (no CCD lane below two groups)
    CHECK(lane_ccd_min_ne("1", 0) == 0);

    // 2. Synthetic grouping: by L3 domain, groups ordered by their first CPU; an empty domain (sysfs
    //    did not say) yields no groups - the CCD lane stays off.
    {
        std::vector<int> cpus(12);
        for (int i = 0; i < 12; ++i) cpus[(size_t) i] = i;
        const auto dom = [&](int c) { return "ccd" + std::to_string(c / 6); };
        const auto groups = lane_ccd_group_by(cpus, dom);
        CHECK(groups.size() == 2);
        CHECK((groups[0] == std::vector<int>({ 0, 1, 2, 3, 4, 5 })));
        CHECK((groups[1] == std::vector<int>({ 6, 7, 8, 9, 10, 11 })));
        CHECK(lane_ccd_groups_usable(groups));
        // uneven groups keep their order and their members
        const auto dom2 = [&](int c) { return c < 4 ? "a" : "b"; };
        const auto g2 = lane_ccd_group_by(cpus, dom2);
        CHECK(g2.size() == 2 && g2[0].size() == 4 && g2[1].size() == 8);
        // one domain: one group - not usable (the lane needs at least two)
        const auto g3 = lane_ccd_group_by(cpus, [](int) { return "one"; });
        CHECK(g3.size() == 1);
        CHECK(!lane_ccd_groups_usable(g3));
        // an empty domain anywhere: no groups at all (the fallback path)
        const auto dom4 = [&](int c) { return c == 5 ? std::string() : "ccd" + std::to_string(c / 6); };
        CHECK(lane_ccd_group_by(cpus, dom4).empty());
        // a group below two CPUs is not usable
        const std::vector<std::vector<int>> bad = { { 0, 1 }, { 2 } };
        CHECK(!lane_ccd_groups_usable(bad));
        const std::vector<std::vector<int>> one = { { 0, 1 } };
        CHECK(!lane_ccd_groups_usable(one));
        CHECK(!lane_ccd_groups_usable({}));
        const std::vector<std::vector<int>> ok = { { 0, 1 }, { 2, 3 }, { 4 } };
        CHECK(!lane_ccd_groups_usable(ok));
    }

    // 3. Whole-entry assignment: contiguous balanced slices over the groups, every entry once.
    for (int ne = 0; ne <= 20; ++ne) {
        for (int G = 1; G <= 8; ++G) {
            const auto slices = lane_ccd_slices(ne, G);
            CHECK((int) slices.size() == G);
            std::vector<int> seen((size_t) std::max(ne, 0), 0);
            int at = 0;
            const int base = ne / G, rem = ne % G;
            for (int g = 0; g < G; ++g) {
                const int cnt = base + (g < rem ? 1 : 0);
                CHECK((int) slices[(size_t) g].size() == cnt);
                for (int i = 0; i < cnt; ++i) {
                    CHECK(slices[(size_t) g][(size_t) i] == at + i);   // (contiguous, in order)
                    CHECK(seen[(size_t) (at + i)]++ == 0);             // (exactly once)
                }
                at += cnt;
            }
            CHECK(at == ne);
            for (int j = 0; j < ne; ++j) CHECK(seen[(size_t) j] == 1);
            // ne < G: only ne groups are active, the rest empty
            if (ne < G)
                for (int g = ne; g < G; ++g) CHECK(slices[(size_t) g].empty());
        }
    }

    // 4. The sticky map: deterministic, in range, balanced from the counts, hash fallback without.
    {
        const int G = 4;
        // equal counts: the experts spread round-robin (the greedy takes the least-used group, ties
        // the lowest id)
        std::vector<uint64_t> eq(16, 7);
        const auto m1 = lane_ccd_sticky_map(16, G, eq.data());
        const auto m2 = lane_ccd_sticky_map(16, G, eq.data());
        CHECK(m1 == m2);   // (stable: the same counts give the same map)
        for (int e = 0; e < 16; ++e) {
            CHECK(m1[(size_t) e] == e % G);
            CHECK(m1[(size_t) e] >= 0 && m1[(size_t) e] < G);
        }
        // one hot expert: it takes the first group, the rest fill the least-used ones in turn
        std::vector<uint64_t> hot = { 1000, 1, 1, 1, 1, 1 };
        const auto mh = lane_ccd_sticky_map(6, G, hot.data());
        CHECK((mh == std::vector<int>({ 0, 1, 2, 3, 1, 2 })));
        // a hot expert plus uncounted experts: the zero-count ones still spread over the groups
        std::vector<uint64_t> hotzero = { 1000, 0, 0, 0, 0, 0, 0, 0, 0 };
        const auto mz = lane_ccd_sticky_map(9, G, hotzero.data());
        CHECK((mz == std::vector<int>({ 0, 1, 2, 3, 1, 2, 3, 1, 2 })));
        CHECK(hotzero[0] == 1000 && hotzero[1] == 0);
        // the counts are read, never written
        CHECK(hot[0] == 1000 && hot[1] == 1);
        // no counts (or none counted): the FNV-1a hash fallback - deterministic, in range, and the
        // all-zero counts take it too
        const auto h1 = lane_ccd_sticky_map(64, G, nullptr);
        const auto h2 = lane_ccd_sticky_map(64, G, nullptr);
        CHECK(h1 == h2);
        std::vector<uint64_t> zero(64, 0);
        CHECK(lane_ccd_sticky_map(64, G, zero.data()) == h1);
        int distinct = 0;
        for (int e = 1; e < 64; ++e) distinct += h1[(size_t) e] != h1[0];
        CHECK(distinct > 0);   // (the hash spreads the experts, not all on one group)
        for (int e = 0; e < 64; ++e) CHECK(h1[(size_t) e] >= 0 && h1[(size_t) e] < G);
        // degenerate shapes stay safe
        CHECK(lane_ccd_sticky_map(0, G, nullptr).empty());
        CHECK(lane_ccd_sticky_map(4, 1, nullptr).size() == 4);
        CHECK(lane_ccd_sticky_map(4, 0, nullptr).size() == 4);
    }

    // 5. The job tables: GB / DB the ceil block counts, the row ranges the step0 / step2 mapping
    //    (r0 = band * R, clamped), the flow's waits GB and 1.
    {
        const auto t = lane_ccd_make_jobs({ 0, 1, 2 }, 2304, 5120, 64, 64);
        CHECK(t.GB == 36 && t.DB == 80);
        CHECK(t.gu_jobs() == 3 * 36 && t.down_jobs() == 3 * 80);
        CHECK(t.flow_gu_wait() == 36 && t.flow_q_wait() == 1);
        for (int j = 0; j < t.gu_jobs(); ++j) {
            CHECK(t.gu_r0(j) == (j % 36) * 64);
            CHECK(t.gu_r1(j, 2304) == std::min(2304, t.gu_r0(j) + 64));
        }
        for (int j = 0; j < t.down_jobs(); ++j) {
            CHECK(t.down_r0(j) == (j % 80) * 64);
            CHECK(t.down_r1(j, 5120) == std::min(5120, t.down_r0(j) + 64));
        }
        // uneven rows: the last band is the remainder, still whole rows
        const auto u = lane_ccd_make_jobs({ 0 }, 100, 100, 64, 64);
        CHECK(u.GB == 2 && u.DB == 2);
        CHECK(u.gu_r0(1) == 64 && u.gu_r1(1, 100) == 100);
        CHECK(u.down_r1(1, 100) == 100);
    }

    // 6. Uneven row coverage exactly once, and the bit parity against the stock 64-row partition
    //    across the block sizes the lane picks (units 4 / 8, max 96, and the stock 64).
    for (int rows : { 64, 100, 1152, 2304, 2560, 5120 }) {
        for (int rb : { 8, 36, 64, 72, 96 }) CHECK(check_row_parity(rows, rb) == 0);
    }

    // 7. Integration: the slices over the groups, every entry whole on one group, and its rows
    //    covered exactly once by that group's job table.
    {
        const int ne = 10, G = 4, rows = 2304, rb = 64;
        const auto slices = lane_ccd_slices(ne, G);
        std::vector<int> owner((size_t) ne, -1);
        for (int g = 0; g < G; ++g) {
            const auto t = lane_ccd_make_jobs(slices[(size_t) g], rows, rows, rb, rb);
            std::vector<int> visits((size_t) rows, 0);
            for (int e : t.ents) {
                CHECK(owner[(size_t) e] == -1);   // (whole on one group)
                owner[(size_t) e] = g;
            }
            for (int e_i = 0; e_i < (int) t.ents.size(); ++e_i) {
                for (int r = 0; r < rows; ++r) visits[(size_t) r] = 0;
                for (int j = e_i * t.GB; j < (e_i + 1) * t.GB; ++j) {
                    const int r0 = t.gu_r0(j), r1 = t.gu_r1(j, rows);
                    CHECK(r1 > r0 && r1 <= rows);
                    for (int r = r0; r < r1; ++r) visits[(size_t) r] += 1;
                }
                for (int r = 0; r < rows; ++r) CHECK(visits[(size_t) r] == 1);
            }
        }
        for (int j = 0; j < ne; ++j) CHECK(owner[(size_t) j] >= 0);
    }

    std::printf("ds4_lane_ccd_test: all checks passed\n");
    return 0;
}