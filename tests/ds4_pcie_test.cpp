#include "../src/ds4/ds4_pcie.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace pcie = maya::ds4::pcie;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    // A persisted device-lane verdict remains the pre-placement baseline. Experimental ZC flags are deliberately not
    // inputs to this decision: they cannot change staging allocation or the expert placement that follows it.
    CHECK(pcie::baseline_lane_off("", "off"));
    CHECK(!pcie::baseline_lane_off("", "on"));
    CHECK(!pcie::baseline_lane_off("", ""));
    CHECK(!pcie::baseline_lane_off("7", "off"));   // explicit forced routing keeps its original override

    const std::vector<char> none, zeros(4, 0), partial{0, 0, 1, 0};
    for (bool requested : {false, true})
        for (bool forced : {false, true})
            for (bool hold : {false, true})
                for (bool zc : {false, true}) {
                    const bool expected = requested && !forced && !hold && zc;
                    CHECK(pcie::zc_all_usable(requested, forced, hold, zc, partial) == expected);
                    CHECK(!pcie::zc_all_usable(requested, forced, hold, zc, none));
                    CHECK(!pcie::zc_all_usable(requested, forced, hold, zc, zeros));
                }

    // DS4_STREAM_ZC_NOWAIT consumes this same effective flag in the model, so requesting it without usable ZC-all is
    // inert too. Partial coverage permits ZC-all, while its separate layer-wide predicate still protects no-wait.
    CHECK(pcie::zc_all_usable(true, false, false, true, partial));
    CHECK(!pcie::zc_all_usable(true, false, false, false, partial));   // DS4_STREAM_ZC=0
    CHECK(!pcie::zc_all_usable(true, false, true, true, partial));    // MAYA_DS4_STREAM=2
    CHECK(!pcie::zc_all_usable(true, true, false, true, partial));    // DS4_STREAM_FORCE

    // #551: a 48 GB L40S beside 28 Xeon threads, MXFP4 experts all in RAM (--mmap-experts off): warm, the split never
    // streams; cold (a disk read on both lanes) it always does - which kept the one-GPU path on.  Where no pick can be
    // cold the warm case alone decides; where one can, as before
    pcie::Costs l40s;
    l40s.c = 0.080, l40s.oc = 0.042, l40s.p = 0.872, l40s.op = 1.199, l40s.g = 0.026, l40s.disk = 9.40;
    for (int slots : {4, 8, 16}) {
        CHECK(pcie::table(l40s, slots, 6) == "0 0 0 0 0 0 0");
        CHECK(pcie::streams_any(l40s, slots, 6));          // (some expert may be cold: unchanged)
        CHECK(pcie::streams_any(l40s, slots, 6, true));
        CHECK(!pcie::streams_any(l40s, slots, 6, false));  // (every expert in VRAM or RAM: nothing streams)
    }
    // a slow CPU lane: the warm split streams, whether or not a pick can be cold
    pcie::Costs slow;
    slow.c = 0.5, slow.oc = 0.05, slow.p = 0.3, slow.op = 0.1, slow.g = 0.02, slow.disk = 5.0;
    CHECK(pcie::split(slow, 6, 0u, 8) != 0u);
    CHECK(pcie::streams_any(slow, 8, 6, false) && pcie::streams_any(slow, 8, 6, true));
    CHECK(!pcie::streams_any(slow, 0, 6, true));   // (no staging slots: nothing streams)
    // decode's checks: the cold kind counts only where a pick can be cold (unmeasured there forever otherwise)
    CHECK(pcie::verdicts_allow(0, 0, true) && pcie::verdicts_allow(0, 0, false));
    CHECK(pcie::verdicts_allow(-1, 0, true));      // (cold requests still being measured: as before)
    CHECK(!pcie::verdicts_allow(-1, 0, false));    // (#551: warm measured slower, no cold request can come: off)
    CHECK(!pcie::verdicts_allow(-1, -1, true) && !pcie::verdicts_allow(-1, 1, false));
    CHECK(pcie::verdicts_allow(1, -1, false) && pcie::verdicts_allow(-1, 1, true));

    // decode's checks (#697): a tie keeps streaming; only 3% slower twice in a row turns it off
    const auto run = [](std::initializer_list<double> gains) {
        int wins = 0, good = 0, bad = 0, v = 0;
        for (double g : gains)
            if ((v = pcie::ab_window(wins, good, bad, g)) != 0) break;
        return v;
    };
    CHECK(run({-0.5}) == 0);                              // (the first window only warms up)
    CHECK(run({0.0, -0.001, -0.008}) == 1);               // (an RTX 3090's +0.1% / +0.8%: it keeps streaming)
    CHECK(run({0.0, 0.05, 0.04}) == 1);                   // (faster: as before)
    CHECK(run({0.0, -0.045, -0.03}) == -1);               // (slower twice in a row: off, as before)
    CHECK(run({0.0, -0.045, 0.01}) == 0);                 // (not twice in a row yet)
    CHECK(run({0.0, -0.045, 0.01, -0.04, 0.0, -0.05, 0.02, -0.06, 0.0}) == 1);   // (undecided after 9: keeps it)
    CHECK(run({0.0, -0.045, 0.01, -0.04, 0.0, -0.05, 0.02, -0.06}) == 0);
    CHECK(run({0.0, 0.01, -0.04, -0.04}) == -1);          // (a tie, then slower twice: off)

    // #956: a layer split takes the rule before #697 - 3% faster twice in a row keeps streaming, anything else off
    const auto run_split = [](std::initializer_list<double> gains) {
        int wins = 0, good = 0, bad = 0, v = 0;
        for (double g : gains)
            if ((v = pcie::ab_window(wins, good, bad, g, false)) != 0) break;
        return v;
    };
    CHECK(run_split({-0.5}) == 0);                        // (the first window only warms up)
    CHECK(run_split({0.0, 0.013, 0.017}) == -1);          // (2x RTX A4000's whole steps, -1.3% / -1.7%: off)
    CHECK(run_split({0.0, -0.018, 0.022}) == -1);         // (4x RTX 3090: ties both ways, off)
    CHECK(run_split({0.0, 0.05, 0.04}) == 1);             // (faster: it streams)
    CHECK(run_split({0.0, 0.05, 0.01, 0.04, 0.03}) == 1); // (a tie between: not twice in a row yet, then faster twice)
    CHECK(run_split({0.0, -0.045, -0.03}) == -1);         // (slower twice: off)
    CHECK(run_split({0.0, 0.05, 0.0, 0.05, 0.0, 0.05, 0.0, 0.05, 0.0}) == -1);   // (undecided after 9: off)
    CHECK(run_split({0.0, 0.05, 0.0, 0.05, 0.0, 0.05, 0.0, 0.05}) == 0);
    CHECK(run_split({0.0, 0.03, 0.03}) == 1 && run_split({0.0, 0.0299, 0.0299}) == -1);   // (the 3% edge, as before)

    // #920: a one-GPU PC whose CPU lane is far faster than its link for experts in RAM (the reporter's timed costs: an
    // RTX PRO 5000 over a 7.2 GB/s link, a Ryzen AI Max+ 395): nothing streams warm, only disk reads split - with most
    // of the CPU lane copied into RAM the one-GPU path ends; mostly in place, or a warm stream: kept as before
    const pcie::Costs fast_cpu{0.107, 0.037, 1.907, 0.163, 0.006, 3.54};
    CHECK(!pcie::streams_any(fast_cpu, 16, 6, false));
    CHECK(pcie::streams_any(fast_cpu, 16, 6, true));   // (the cold split: what kept the path on)
    CHECK(!pcie::one_gpu_keep(true, false, 9910, 11536));
    CHECK(!pcie::one_gpu_keep(true, false, 5768, 11536));       // (exactly half copied: still the warm rule)
    CHECK(pcie::one_gpu_keep(true, false, 5767, 11536));        // (most in place: as before)
    CHECK(pcie::one_gpu_keep(true, false, 0, 11536) && pcie::one_gpu_keep(true, false, 0, 0));
    CHECK(pcie::one_gpu_keep(true, true, 9910, 11536));         // (a warm stream: the measured case, kept)
    CHECK(!pcie::one_gpu_keep(false, true, 9910, 11536) && !pcie::one_gpu_keep(false, false, 0, 11536));
    CHECK(pcie::one_gpu_keep(true, pcie::streams_any(slow, 8, 6, false), 9910, 11536));

    // #1752: a direct-reading (integrated) layer device runs stream_fetch_kernel with copy=0 and never copies weights
    // into a landing slot, so land_dst must refuse before reserving any slot; discrete / copy-mode devices stay allowed.
    CHECK(pcie::land_allowed(true, 16, 1, 7, -1, false, false));
    CHECK(!pcie::land_allowed(true, 16, 1, 7, -1, false, true));   // direct device refused
    CHECK(!pcie::land_allowed(false, 16, 1, 7, -1, false, false)); // DS4_LAND off
    CHECK(!pcie::land_allowed(true, 0, 1, 7, -1, false, false));   // no recent slots
    CHECK(!pcie::land_allowed(true, 16, 2, 7, -1, false, false));  // TP > 1
    CHECK(!pcie::land_allowed(true, 16, 1, 7, 7, false, false));   // pending swap owns expert
    CHECK(!pcie::land_allowed(true, 16, 1, 7, -1, true, false));   // recent slots lent to prompt
    // direct-read mode requires integrated + host_dev and is incompatible with zero-copy / pinned ExpertStore
    CHECK(pcie::direct_allowed(true, true, false, false));
    CHECK(!pcie::direct_allowed(false, true, false, false));
    CHECK(!pcie::direct_allowed(true, false, false, false));
    CHECK(!pcie::direct_allowed(true, true, true, false));
    CHECK(!pcie::direct_allowed(true, true, false, true));
    CHECK(!pcie::direct_allowed(true, true, true, true));

    // C6: the extended cost model (PLAN-ds4-gpu-cpu-lane.md).  Default shape {overlap=false, members=1} must equal
    // the original table and decisions - placement stays unchanged until an arm sets DS4_SPLIT_MODEL.
    {
        const pcie::Costs k{0.0407, 0.0842, 0.5009, 0.2349, 0.0165, 4.5619};   // a row of l28's lane-times.txt
        const pcie::Shape plain{false, 1};
        for (int n = 1; n <= 8; ++n)
            for (unsigned cold = 0; cold < (1u << n); ++cold)
                for (unsigned mask = 0; mask < (1u << n); ++mask)
                    CHECK(std::fabs(pcie::split_time_shape(k, n, cold, mask, plain) -
                                    pcie::split_time(k, n, cold, mask)) < 1e-12);
        for (int n = 1; n <= 6; ++n) {
            double t_old = 0, t_new = 0;
            const unsigned mo = pcie::split(k, n, 0u, 8, &t_old);
            const uint64_t mn = pcie::split_ext(k, n, 0u, 8, &t_new, plain);
            CHECK(mo == mn && std::fabs(t_old - t_new) < 1e-12);
        }
        CHECK(pcie::table_shape(k, 8, 6, plain) == pcie::table(k, 8, 6));
        // overlap: g*s hides behind the copy / read window instead of trailing after both lanes
        const pcie::Costs fast_cpu2{0.5, 0.05, 0.3, 0.1, 0.02, 5.0};
        const pcie::Shape ov{true, 1};
        const unsigned mask1 = 1u, mask3 = 7u;
        const double old1 = pcie::split_time(fast_cpu2, 6, 0u, mask1);
        CHECK(pcie::split_time_shape(fast_cpu2, 6, 0u, mask1, ov) <= old1 + 1e-12);
        CHECK(std::fabs(pcie::split_time_shape(fast_cpu2, 6, 0u, mask1, ov) - std::fmax(0.05 + 5 * 0.5, 0.1 + 0.3)) <
              1e-12);   // g*1=0.02 hides under tp=0.4; old = max(...)+0.02
        CHECK(std::fabs(pcie::split_time_shape(fast_cpu2, 6, 0u, mask3, ov) - std::fmax(0.05 + 3 * 0.5, 0.1 + 3 * 0.3)) <
              1e-12);   // g*3=0.06 < tp=1.0 here too
        // members: a TP layer's m member GPUs compute / pull 1/m of each streamed expert in parallel
        const pcie::Shape m2{false, 2};
        CHECK(std::fabs(pcie::split_time_shape(fast_cpu2, 6, 0u, mask1, m2) -
                        (std::fmax(0.05 + 5 * 0.5, 0.1 + 0.3 / 2) + 0.02 / 2)) < 1e-12);
        // n > 8: greedy (the 8-bit table cannot hold more than 8 picks, 2^n masks too many)
        const pcie::Costs wide{0.2, 0.01, 0.5, 0.02, 0.001, 4.0};
        double t_g = 0;
        const uint64_t gmask = pcie::split_ext(wide, 12, 0u, 4, &t_g, plain);
        double bt = pcie::split_time(wide, 12, 0u, 0u);
        for (unsigned m = 1; m < (1u << 12); ++m) {
            int s = 0;
            for (unsigned v = m; v != 0; v &= v - 1) ++s;
            if (s > 4) continue;
            bt = std::fmin(bt, pcie::split_time(wide, 12, 0u, m));
        }
        CHECK(std::fabs(t_g - bt) < 1e-9);
        int sg = 0;
        for (uint64_t v = gmask; v != 0; v &= v - 1) ++sg;
        CHECK(sg <= 4);
        CHECK(pcie::split_time_shape(wide, 12, 0u, (unsigned) gmask, plain) <= bt + 1e-9);
    }
    std::puts("DS4 PCIe gates: persisted lane off, no/zero/partial pinning, force and hold cases passed; the warm-only "
              "decision where no pick can be cold (#551) passed; decode's checks keep streaming on a tie on one GPU "
              "(#697), a layer split turns a tie off (#956); the one-GPU path's warm rule (#920) passed; direct-mode "
              "landing and zero-copy guards (#1752) passed; the C6 extended model (overlap, TP members, >8 picks) "
              "passed with the default shape identical to the old table");
}
