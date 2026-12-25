// Checked images only. Both implementations have private thread-local scratch.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

using Word = uint32_t;
extern "C" void __real_topdown_iq_info_dpic(unsigned, const Word *, Word *);
extern "C" void ranked_iq(unsigned, const Word *, Word *);
static std::atomic<uint64_t> calls, entries, eligible;

extern "C" void __wrap_topdown_iq_info_dpic(unsigned n, const Word *in, Word *out) {
    static thread_local std::vector<Word> expected;
    const size_t words = (size_t(n) + 3) / 4;
    expected.resize(words + 1);
    __real_topdown_iq_info_dpic(n, in, expected.data());
    ranked_iq(n, in, out);
    if (std::memcmp(expected.data(), out, words * sizeof(Word))) {
        std::fprintf(stderr, "IQ output mismatch at call %lu n=%u\n", calls.load(), n);
        std::abort();
    }
    const auto *bytes = reinterpret_cast<const unsigned char *>(in);
    unsigned k = 0;
    for (unsigned i = 0; i < n; ++i, bytes += 9) k += bytes[0] && bytes[6] && !bytes[8];
    ++calls; entries += n; eligible += k;
}

__attribute__((destructor)) static void finish() {
    if (!calls.load()) return;
    auto *log = std::fopen("iq.tsv", "wx");
    if (!log || std::fprintf(log, "%lu %lu %lu\n",calls.load(),entries.load(),eligible.load()) < 0 || std::fclose(log)) std::abort();
}
