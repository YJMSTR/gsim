#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Byte=unsigned char;
#ifdef IND_AUDIT
struct alignas(64) Counts {uint64_t cycles,total,stored,clean;};
static Counts report[BANKS];
__attribute__((destructor)) static void summary(){
    if(!report[0].cycles)return;
    FILE *f=fopen("banks.tsv","wx");if(!f)abort();
    for(unsigned i=0;i<BANKS;++i){
        const auto &s=report[i];
        if(fprintf(f,"%u %lu %lu %lu %lu\n",i,s.cycles,s.total,s.stored,s.clean)<0)abort();
    }
    if(fclose(f))abort();
}
#endif

// No field inference and no dirty-bit speculation. Both ranges belong to
// this bank, and the caller has just performed all its reset assignments.
extern "C" void commit_bank(void *__restrict q,const void *__restrict d,size_t bytes,unsigned id){
#ifdef IND_AUDIT
    if(id>=BANKS)abort();
    auto &stats=report[id];++stats.cycles;stats.total+=bytes;
#endif
#ifdef BULK
    memcpy(q,d,bytes);
#ifdef IND_AUDIT
    stats.stored+=bytes;
#endif
#else
    auto *dest=static_cast<Byte*>(q);
    auto *from=static_cast<const Byte*>(d);
    size_t i=0;
    for(;i+256<=bytes;i+=256){
        __m512i data[4];unsigned diff[4];
#pragma clang loop unroll(full)
        for(unsigned k=0;k<4;++k){
            data[k]=_mm512_loadu_si512(from+i+64*k);
            diff[k]=_mm512_cmpneq_epi64_mask(data[k],_mm512_loadu_si512(dest+i+64*k));
        }
        // Four independent outstanding reads; a whole clean group retires
        // through one branch and never requests exclusive cache ownership.
        if(!(diff[0]|diff[1]|diff[2]|diff[3])){
#ifdef IND_AUDIT
            ++stats.clean;
#endif
            continue;
        }
#pragma clang loop unroll(full)
        for(unsigned k=0;k<4;++k)if(diff[k]){
            _mm512_storeu_si512(dest+i+64*k,data[k]);
#ifdef IND_AUDIT
            stats.stored+=64;
#endif
        }
    }
    for(;i+64<=bytes;i+=64){
        auto v=_mm512_loadu_si512(from+i);
        if(_mm512_cmpneq_epi64_mask(v,_mm512_loadu_si512(dest+i))){
            _mm512_storeu_si512(dest+i,v);
#ifdef IND_AUDIT
            stats.stored+=64;
#endif
        }
    }
    if(i!=bytes)memcpy(dest+i,from+i,bytes-i);
#ifdef IND_AUDIT
    stats.stored+=bytes-i;
#endif
#endif
#ifdef IND_AUDIT
    if(memcmp(q,d,bytes)){
        fprintf(stderr,"bank mismatch id=%u generation=%lu\n",id,stats.cycles);abort();
    }
#endif
}
