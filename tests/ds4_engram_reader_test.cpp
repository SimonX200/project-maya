// maya-ds4's Engram reader (src/ds4/ds4_engram_io.hpp): a batch read ahead (submit low) waits behind the others - a
// prompt's next part's rows behind the decode's - and every read gives the file's bytes either way.  A file in the
// temp folder, the reader's own threads; no model, no GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_engram_io.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <unistd.h>
#include <vector>

using maya::ds4::EgBatch;
using maya::ds4::EgRead;
using maya::ds4::EgReader;

namespace {

constexpr uint32_t kRow = 64;
std::vector<uint8_t> data;

// n rows of the file into dst, row i from a hashed offset
void fill(EgBatch& b, std::vector<uint8_t>& dst, int n, uint64_t salt) {
    dst.assign((size_t) n * kRow, 0);
    b.clear();
    for (int i = 0; i < n; ++i) {
        EgRead r;
        r.file = 0;
        r.off = ((uint64_t) i * 2654435761u + salt) % (data.size() - kRow);
        r.n = kRow;
        r.dst = dst.data() + (size_t) i * kRow;
        b.reads.push_back(r);
    }
}
bool same(const EgBatch& b) {
    for (size_t i = 0; i < b.reads.size(); ++i)
        if (!b.ok[i] || std::memcmp(b.reads[i].dst, data.data() + b.reads[i].off, kRow) != 0) return false;
    return true;
}

}  // namespace

int main() {
    char name[] = "/tmp/maya-engram-reader-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0);
    close(fd);
    data.resize(4 << 20);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) ((i * 131) ^ (i >> 9));
    {
        std::ofstream f(name, std::ios::binary);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    // one thread: a large batch read ahead, then a small one asked for - the small one is done first (it waits for at
    // most the job the thread is on), the large one after it; both the file's bytes
    {
        EgReader rd;
        rd.start({name}, 1);
        auto ahead = std::make_unique<EgBatch>();
        auto now = std::make_unique<EgBatch>();
        std::vector<uint8_t> a, b;
        fill(*ahead, a, 20000, 7);
        fill(*now, b, 64, 99);
        rd.submit(*ahead, true);
        rd.submit(*now);
        rd.wait(*now);
        rd.wait(*ahead);
        assert(same(*now) && same(*ahead));
        assert(now->t1.load() <= ahead->t1.load());
        rd.stop();
    }
    // several threads: batches read ahead alone (nothing else queued) are read at once; mixed ones all land
    {
        EgReader rd;
        rd.start({name}, 4);
        std::vector<std::unique_ptr<EgBatch>> bs;
        std::vector<std::vector<uint8_t>> dst(6);
        for (int i = 0; i < 6; ++i) {
            bs.emplace_back(new EgBatch());
            fill(*bs.back(), dst[(size_t) i], 3000 + 500 * i, (uint64_t) i * 1000003u);
            rd.submit(*bs.back(), i % 2 == 0);
        }
        for (auto& b : bs) rd.wait(*b);
        for (auto& b : bs) assert(same(*b));
        auto alone = std::make_unique<EgBatch>();
        std::vector<uint8_t> c;
        fill(*alone, c, 5000, 12345);
        rd.submit(*alone, true);
        rd.wait(*alone);
        assert(same(*alone));
        auto none = std::make_unique<EgBatch>();   // (an empty batch: done at once, either queue)
        rd.submit(*none, true);
        rd.wait(*none);
        rd.stop();
    }
    // C16: the readers' CPUs from the environment: a comma list in order, words skipped, the alias, off/unset empty
    {
        unsetenv("MAYA_DS4_ENGRAM_CPUS");
        unsetenv("DS4_ENGRAM_CPUS");
        const char* env_name = nullptr;
        assert(EgReader::env_cpus(&env_name).empty());
        setenv("MAYA_DS4_ENGRAM_CPUS", "3, 5, xx, 7", 1);
        const std::vector<int> got = EgReader::env_cpus(&env_name);
        assert((got == std::vector<int>{3, 5, 7}));
        assert(env_name != nullptr && std::strcmp(env_name, "MAYA_DS4_ENGRAM_CPUS") == 0);
        setenv("MAYA_DS4_ENGRAM_CPUS", "off", 1);
        assert(EgReader::env_cpus().empty());
        unsetenv("MAYA_DS4_ENGRAM_CPUS");
        setenv("DS4_ENGRAM_CPUS", "1,2", 1);
        const std::vector<int> alias = EgReader::env_cpus(&env_name);
        assert((alias == std::vector<int>{1, 2}));
        assert(env_name != nullptr && std::strcmp(env_name, "DS4_ENGRAM_CPUS") == 0);
        unsetenv("DS4_ENGRAM_CPUS");
    }
    // C17: direct (unbuffered) rows on small batches and buffered on a prompt-sized one: the same bytes either way
    // (a file system refusing O_DIRECT falls back buffered inside the reader, so this holds everywhere)
    {
        EgReader rd;
        rd.start({name}, 2, {1});
        auto small = std::make_unique<EgBatch>();
        std::vector<uint8_t> small_dst;
        fill(*small, small_dst, 64, 555);
        rd.submit(*small);
        rd.wait(*small);
        assert(small->direct_rows);
        assert(same(*small));
        auto large = std::make_unique<EgBatch>();
        std::vector<uint8_t> large_dst;
        fill(*large, large_dst, 300, 777);
        rd.submit(*large);
        rd.wait(*large);
        assert(!large->direct_rows);
        assert(same(*large));
        rd.stop();
    }
    std::remove(name);
    std::printf("ds4_engram_reader_test: all checks passed\n");
    return 0;
}
