#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {
#ifdef IND_AUDIT
extern const unsigned char pulse_audit=1;
#else
extern const unsigned char pulse_audit=0;
#endif
using Word=std::uint64_t;
void pulse_check(const Word *entry,void (*calc)(Word*),unsigned words){
    if(!pulse_audit || words>64 || entry[0]!=1)std::abort();
    alignas(64) Word local[64];
    for(unsigned i=0;i<words;++i)local[i]=entry[i];
    calc(local);
    if(std::memcmp(entry,local,words*sizeof(Word))){
        std::fprintf(stderr,"pulse mismatch: %p, %u words\n",(void*)calc,words);
        std::abort();
    }
    static std::atomic<unsigned long> total;
    auto n=1+total.fetch_add(1,std::memory_order_relaxed);
    if((n&(n-1))==0)std::fprintf(stderr,"pulse verified %lu hits\n",n);
}
}
