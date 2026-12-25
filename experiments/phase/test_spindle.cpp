#include "spindle.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>

namespace {

[[noreturn]] void failCheck(const char *expr, int line) {
    std::fprintf(stderr, "test_spindle CHECK failed at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::_Exit(1);
}

#define CHECK(cond) do { if (!(cond)) failCheck(#cond, __LINE__); } while (0)

std::atomic<int> g_nextTid{1};
thread_local int tl_tid = 0;
thread_local bool tl_isHelper = false;
thread_local long long tl_piecesRun = 0;

int threadId() {
    if (tl_tid == 0) {
        tl_tid = g_nextTid.fetch_add(1, std::memory_order_relaxed);
    }
    return tl_tid;
}

uint64_t encodeValue(uint64_t tag, unsigned site, unsigned idx) {
    // tag >= 1 so encoded values are never 0 (initial slot state).
    return (tag << 32) | (uint64_t(site) << 16) | uint64_t(idx);
}

struct TestModel {
    std::atomic<uint64_t> siteTag[4];
    std::atomic<uint64_t> value[4][16];
    std::atomic<long long> execCount[4][16];
    std::atomic<int> executor[4][16];
    std::atomic<bool> byHelper[4][16];

    std::atomic<int> blockMode{0}; // 0 none, 1 only (blockSite, blockIndex), 2 all of blockSite
    std::atomic<unsigned> blockSite{0};
    std::atomic<unsigned> blockIndex{0};
    std::atomic<bool> inBlockCallback{false};
    std::atomic<bool> releaseBlock{false};

    TestModel() {
        for (unsigned s = 0; s < 4; ++s) {
            siteTag[s].store(1, std::memory_order_relaxed);
            for (unsigned i = 0; i < 16; ++i) {
                value[s][i].store(0, std::memory_order_relaxed);
                execCount[s][i].store(0, std::memory_order_relaxed);
                executor[s][i].store(0, std::memory_order_relaxed);
                byHelper[s][i].store(false, std::memory_order_relaxed);
            }
        }
    }
};

template <unsigned S, unsigned I>
void pieceThunk(void *vp) {
    static_assert(S < 4 && I < 16, "piece coordinates in table range");
    auto *m = static_cast<TestModel *>(vp);
    uint64_t tag = m->siteTag[S].load(std::memory_order_acquire);
    m->value[S][I].store(encodeValue(tag, S, I), std::memory_order_release);

    int mode = m->blockMode.load(std::memory_order_acquire);
    if (mode != 0) {
        unsigned bs = m->blockSite.load(std::memory_order_relaxed);
        unsigned bi = m->blockIndex.load(std::memory_order_relaxed);
        bool blockThis = (mode == 1 && S == bs && I == bi) || (mode == 2 && S == bs);
        if (blockThis) {
            m->inBlockCallback.store(true, std::memory_order_release);
            while (!m->releaseBlock.load(std::memory_order_acquire)) {
                // Atomic-only coordination; no sleep or scheduling assumptions.
            }
        }
    }

    m->executor[S][I].store(threadId(), std::memory_order_relaxed);
    if (tl_isHelper) {
        ++tl_piecesRun;
        m->byHelper[S][I].store(true, std::memory_order_relaxed);
    }
    m->execCount[S][I].fetch_add(1, std::memory_order_acq_rel);
}

struct TableHolder {
    Piece rows[4][16];
    const Piece *table[4];

    TableHolder() {
        initAll(std::make_index_sequence<4>{});
        for (int s = 0; s < 4; ++s) {
            table[s] = rows[s];
        }
    }

private:
    template <size_t... Ss>
    void initAll(std::index_sequence<Ss...>) {
        (initRow<Ss>(std::make_index_sequence<16>{}), ...);
    }
    template <size_t S, size_t... Is>
    void initRow(std::index_sequence<Is...>) {
        ((rows[S][Is] = &pieceThunk<static_cast<unsigned>(S), static_cast<unsigned>(Is)>), ...);
    }
};

struct ExpectedState {
    long long count[4][16];
    uint64_t tag[4][16];

    ExpectedState() {
        for (int s = 0; s < 4; ++s) {
            for (int i = 0; i < 16; ++i) {
                count[s][i] = 0;
                tag[s][i] = 0;
            }
        }
    }
};

// Verifies after a run returns: every expected piece ran exactly once, no other
// site or out-of-range piece ran, and every slot still holds its last round's value.
void verifyAfterRun(TestModel &m, ExpectedState &ex, unsigned site, unsigned n, uint64_t tag) {
    for (unsigned i = 0; i < n; ++i) {
        ex.count[site][i] += 1;
        ex.tag[site][i] = tag;
    }
    for (unsigned s = 0; s < 4; ++s) {
        for (unsigned i = 0; i < 16; ++i) {
            long long got = m.execCount[s][i].load(std::memory_order_acquire);
            CHECK(got == ex.count[s][i]);
            uint64_t val = m.value[s][i].load(std::memory_order_acquire);
            if (ex.count[s][i] == 0) {
                CHECK(val == 0);
            } else {
                CHECK(val == encodeValue(ex.tag[s][i], s, i));
            }
        }
    }
}

// A) No helper threads: single-threaded submission with 1 and 16 pieces.
void testA() {
    TestModel model;
    Spindle team; // declared after model so team destructs first
    TableHolder th;
    ExpectedState ex;

    const unsigned sites[] = {0, 3, 1, 2, 0, 3};
    const unsigned ns[] = {1, 16, 1, 16, 16, 1};
    for (int r = 0; r < 6; ++r) {
        unsigned site = sites[r];
        unsigned n = ns[r];
        uint64_t tag = 1000 + uint64_t(r);
        model.siteTag[site].store(tag, std::memory_order_release);
        team.run(&model, th.table, site, n);
        verifyAfterRun(model, ex, site, n, tag);
    }
}

// B) Owner frozen inside first callback; helpers must assist remaining pieces;
// all results observable before owner can return from run.
void runBOnce(unsigned site, unsigned n, uint64_t tag) {
    TestModel model;
    Spindle team;
    TableHolder th;

    model.siteTag[site].store(tag, std::memory_order_release);
    model.blockMode.store(1, std::memory_order_release);
    model.blockSite.store(site, std::memory_order_release);
    model.blockIndex.store(0, std::memory_order_release);

    std::atomic<bool> ownerDone{false};
    std::thread owner([&] {
        team.run(&model, th.table, site, n);
        ownerDone.store(true, std::memory_order_release);
    });

    while (!model.inBlockCallback.load(std::memory_order_acquire)) {
    }
    CHECK(model.execCount[site][0].load(std::memory_order_acquire) == 0);

    std::atomic<bool> stopHelpers{false};
    std::atomic<long long> totalAssistTrue{0};
    constexpr int H = 4;
    std::thread helpers[H];
    for (int h = 0; h < H; ++h) {
        helpers[h] = std::thread([&] {
            tl_isHelper = true;
            tl_piecesRun = 0;
            long long localTrue = 0;
            while (!stopHelpers.load(std::memory_order_acquire)) {
                if (team.assist(&model, th.table)) {
                    ++localTrue;
                }
            }
            CHECK(localTrue == tl_piecesRun);
            totalAssistTrue.fetch_add(localTrue, std::memory_order_relaxed);
        });
    }

    // Wait until every remaining piece 1..n-1 has completed (piece 0 is frozen).
    for (unsigned i = 1; i < n; ++i) {
        while (model.execCount[site][i].load(std::memory_order_acquire) < 1) {
        }
    }

    // Before releasing piece 0 / owner return, all n piece results are observable.
    CHECK(!ownerDone.load(std::memory_order_acquire));
    CHECK(model.execCount[site][0].load(std::memory_order_acquire) == 0);
    bool remainingAssisted = false;
    for (unsigned i = 0; i < n; ++i) {
        CHECK(model.value[site][i].load(std::memory_order_acquire) == encodeValue(tag, site, i));
        if (i >= 1) {
            CHECK(model.execCount[site][i].load(std::memory_order_acquire) == 1);
            if (model.byHelper[site][i].load(std::memory_order_acquire)) {
                remainingAssisted = true;
            }
        }
    }
    CHECK(remainingAssisted);

    // Quiesce helpers while piece 0 is still frozen; verify exact once and values.
    stopHelpers.store(true, std::memory_order_release);
    for (int h = 0; h < H; ++h) {
        helpers[h].join();
    }
    CHECK(totalAssistTrue.load(std::memory_order_acquire) >= 1);
    CHECK(!ownerDone.load(std::memory_order_acquire));

    for (unsigned s = 0; s < 4; ++s) {
        for (unsigned i = 0; i < 16; ++i) {
            long long expectedCount = (s == site && i < n && i >= 1) ? 1 : 0;
            CHECK(model.execCount[s][i].load(std::memory_order_acquire) == expectedCount);
            uint64_t expectedVal = (s == site && i < n) ? encodeValue(tag, s, i) : uint64_t(0);
            CHECK(model.value[s][i].load(std::memory_order_acquire) == expectedVal);
        }
    }

    model.releaseBlock.store(true, std::memory_order_release);
    owner.join();
    CHECK(ownerDone.load(std::memory_order_acquire));
    CHECK(model.execCount[site][0].load(std::memory_order_acquire) == 1);
    CHECK(model.value[site][0].load(std::memory_order_acquire) == encodeValue(tag, site, 0));
}

void testB() {
    runBOnce(1, 16, 2001);
    runBOnce(2, 4, 2002);
}

// C) While site 1 owner is blocked inside a callback, a second owner on site 2
// completes locally on its own thread without deadlock.
void testC() {
    TestModel model;
    Spindle team;
    TableHolder th;

    model.siteTag[1].store(3001, std::memory_order_release);
    model.siteTag[2].store(3002, std::memory_order_release);
    model.siteTag[3].store(3003, std::memory_order_release);
    model.blockMode.store(2, std::memory_order_release);
    model.blockSite.store(1, std::memory_order_release);

    std::atomic<bool> site1Returned{false};
    std::thread site1Owner([&] {
        team.run(&model, th.table, 1, 1);
        site1Returned.store(true, std::memory_order_release);
    });

    while (!model.inBlockCallback.load(std::memory_order_acquire)) {
    }
    CHECK(!site1Returned.load(std::memory_order_acquire));

    // Main thread is the second owner; site 2 group must run entirely locally.
    int mainTid = threadId();
    team.run(&model, th.table, 2, 16);
    CHECK(!site1Returned.load(std::memory_order_acquire));
    CHECK(model.execCount[1][0].load(std::memory_order_acquire) == 0);
    CHECK(model.value[1][0].load(std::memory_order_acquire) == encodeValue(3001, 1, 0));
    for (unsigned i = 0; i < 16; ++i) {
        CHECK(model.execCount[2][i].load(std::memory_order_acquire) == 1);
        CHECK(model.value[2][i].load(std::memory_order_acquire) == encodeValue(3002, 2, i));
        CHECK(model.executor[2][i].load(std::memory_order_relaxed) == mainTid);
    }

    // Still blocked on site 1; another group on site 3 also completes locally.
    team.run(&model, th.table, 3, 4);
    CHECK(!site1Returned.load(std::memory_order_acquire));
    CHECK(model.execCount[1][0].load(std::memory_order_acquire) == 0);
    for (unsigned i = 0; i < 16; ++i) {
        CHECK(model.execCount[2][i].load(std::memory_order_acquire) == 1);
        CHECK(model.value[2][i].load(std::memory_order_acquire) == encodeValue(3002, 2, i));
    }
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(model.execCount[3][i].load(std::memory_order_acquire) == 1);
        CHECK(model.value[3][i].load(std::memory_order_acquire) == encodeValue(3003, 3, i));
        CHECK(model.executor[3][i].load(std::memory_order_relaxed) == mainTid);
    }
    for (unsigned i = 4; i < 16; ++i) {
        CHECK(model.execCount[3][i].load(std::memory_order_acquire) == 0);
    }
    CHECK(!site1Returned.load(std::memory_order_acquire));

    model.releaseBlock.store(true, std::memory_order_release);
    site1Owner.join();
    CHECK(site1Returned.load(std::memory_order_acquire));
    CHECK(model.execCount[1][0].load(std::memory_order_acquire) == 1);
    CHECK(model.value[1][0].load(std::memory_order_acquire) == encodeValue(3001, 1, 0));
    for (unsigned i = 1; i < 16; ++i) {
        CHECK(model.execCount[1][i].load(std::memory_order_acquire) == 0);
    }
}

// D) Multiple short rounds with 8 helper threads plus owner; n cycles 1/4/16 and
// site cycles 0..3. Per-slot round tags and monotonic execution counts catch
// cross-round writes, wrong-site execution, replay, duplicates and early return.
void testD() {
    TestModel model;
    Spindle team;
    TableHolder th;
    ExpectedState ex;

    std::atomic<bool> stop{false};
    constexpr int H = 8;
    std::thread helpers[H];
    for (int h = 0; h < H; ++h) {
        helpers[h] = std::thread([&] {
            tl_isHelper = true;
            tl_piecesRun = 0;
            long long localTrue = 0;
            while (!stop.load(std::memory_order_acquire)) {
                if (team.assist(&model, th.table)) {
                    ++localTrue;
                }
            }
            CHECK(localTrue == tl_piecesRun);
        });
    }

    const unsigned ns[3] = {1, 4, 16};
    for (int r = 1; r <= 24; ++r) {
        unsigned site = static_cast<unsigned>(r % 4);
        unsigned n = ns[r % 3];
        uint64_t tag = 4000 + uint64_t(r);
        model.siteTag[site].store(tag, std::memory_order_release);
        team.run(&model, th.table, site, n);
        verifyAfterRun(model, ex, site, n, tag);
    }

    stop.store(true, std::memory_order_release);
    for (int h = 0; h < H; ++h) {
        helpers[h].join();
    }

    // Re-verify after all helpers have stopped to catch any late replay or straggler write.
    for (unsigned s = 0; s < 4; ++s) {
        for (unsigned i = 0; i < 16; ++i) {
            CHECK(model.execCount[s][i].load(std::memory_order_acquire) == ex.count[s][i]);
            uint64_t expectedVal = ex.count[s][i] ? encodeValue(ex.tag[s][i], s, i) : uint64_t(0);
            CHECK(model.value[s][i].load(std::memory_order_acquire) == expectedVal);
        }
    }
}

} // namespace

int main() {
    testA();
    testB();
    testC();
    testD();
    std::printf("test_spindle: A/B/C/D passed\n");
    return 0;
}
