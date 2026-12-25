#pragma once
#include <atomic>
#include <cstdint>
#include <immintrin.h>

using Piece=void(*)(void*);

// One active lease per DUT. At most 16 pieces, high bits hold site+1, so
// even the completed site zero cannot be mistaken for an idle lease.
// A successful claim clears only the available bit. Its outstanding bit pins
// the lease through the callback, so the owner cannot retire it prematurely.
class alignas(64) Spindle {
    using Word=std::uint64_t;
    std::atomic<Word> state{0};
    static constexpr Word available=0xffff, outstanding=available<<16;
    bool take(Word seen,void* model,const Piece *const *table){
        if(!(seen&available))return false;
        Word bit=seen&-seen;
        if(!state.compare_exchange_strong(seen,seen^bit,std::memory_order_acquire,std::memory_order_relaxed))return false;
        // Even if a later invocation reuses the same encoding, no job data
        // has been read before this acquire. The table and DUT are invariant.
        table[(seen>>32)-1][__builtin_ctzll(bit)](model);
        state.fetch_and(~(bit<<16),std::memory_order_release);
        return true;
    }
public:
    bool assist(void *model,const Piece *const *table){
        return take(state.load(std::memory_order_relaxed),model,table);
    }
    void run(void *model,const Piece *const *table,unsigned site,unsigned n){
        Word bits=(Word{1}<<n)-1, idle=0;
        Word start=((Word(site)+1)<<32)|(bits<<16)|bits;
        if(!state.compare_exchange_strong(idle,start,std::memory_order_release,std::memory_order_relaxed)){
            for(unsigned i=0;i<n;++i)table[site][i](model);
            return;
        }
        // Only RMWs intervene between releases, so the terminal acquire
        // observes every piece before returning to the original publisher.
        for(;;){
            Word seen=state.load(std::memory_order_acquire);
            if(!(seen&outstanding))break;
            if(!take(seen,model,table))_mm_pause();
        }
        state.store(0,std::memory_order_release);
    }
};
