#include "SimTop.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>
using Byte=unsigned char;
using U=uint64_t;
static unsigned first,last,lo,hi,count;
static std::vector<Byte> prev;
static FILE *events;
static U transitions;
static std::vector<unsigned> delta;
void stv_enter(SSimTop *&d){
    if(!last){
        first=std::stoul(getenv("ACC_FIRST"));last=std::stoul(getenv("ACC_LAST"));
        lo=uintptr_t(&d->mtRegisterSrcW0)-uintptr_t(d);hi=uintptr_t(&d->_var_end)-uintptr_t(d);
        prev.resize(hi);events=fopen("toggle.bin","wbx");if(!events)abort();
    }
    if(d->cycles<first||d->cycles>=last)return;
    auto p=(const Byte*)d;
    if(!count++){memcpy(prev.data()+lo,p+lo,hi-lo);return;}
    delta.clear();unsigned i=lo;
    for(;i+64<=hi;i+=64){
        auto a=_mm512_loadu_si512(p+i);auto b=_mm512_loadu_si512(prev.data()+i);
        U m=_mm512_cmpneq_epi8_mask(a,b);
        if(m){
            for(;m;m&=m-1)delta.push_back(i+__builtin_ctzll(m));
            _mm512_storeu_si512(prev.data()+i,a);
        }
    }
    for(;i<hi;i++)if(prev[i]!=p[i]){delta.push_back(i);prev[i]=p[i];}
    unsigned n=delta.size();transitions+=n;
    if(!fwrite(&n,4,1,events)||fwrite(delta.data(),4,n,events)!=n)abort();
}
void stv_release(SSimTop *d){
    if(count!=last-first||fclose(events))abort();
    FILE *s=fopen("totals","wx");if(!s)abort();
    fprintf(s,"%u %u %u %lu\n",lo,hi,count-1,transitions);if(fclose(s))abort();
    delete d;
}
