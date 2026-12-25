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
    if(!pulse_audit || words>256 || entry[0]!=1)std::abort();
    alignas(64) Word local[256];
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
static std::atomic<unsigned long> hits{},fills{};
void arc_check(const Word *entry,void (*calc)(Word*),unsigned words,unsigned miss){
    if(miss){fills.fetch_add(1,std::memory_order_relaxed);return;}
    pulse_check(entry,calc,words);
    hits.fetch_add(1,std::memory_order_relaxed);
}
#ifdef IND_AUDIT
__attribute__((destructor)) static void arc_counts(){
    if(hits.load()+fills.load())std::fprintf(stderr,"arc verified %lu hits %lu fills\n",hits.load(),fills.load());
}
#endif
}
