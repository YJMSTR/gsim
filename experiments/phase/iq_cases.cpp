#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using Word = uint32_t;
extern "C" void topdown_iq_info_dpic(unsigned, const Word *, Word *);
extern "C" void ranked_iq(unsigned, const Word *, Word *);

// The reference counts every pair independently, never sorting or ranking.
static void test(unsigned n, unsigned kind, std::mt19937 &rng) {
    std::vector<Word> data((n*9+3)/4+1, ~Word(0));
    auto *p = reinterpret_cast<unsigned char *>(data.data());
    for (unsigned i=0;i<n;++i) {
        auto *x=p+9*i;
        x[0]=kind==0 ? 0 : kind<4 ? 1 : rng()&3;
        uint16_t index=kind==1 ? 65535 : kind==2 ? i/2 : kind==3 ? rng() : rng()%11;
        std::memcpy(x+1,&index,2);
        x[3]=kind<3 ? i&1 : rng();
        x[4]=kind==1 ? i%3 : rng()%23;
        x[5]=rng(); x[6]=kind<4 ? 1 : rng()&3;
        x[7]=kind<3 ? 255 : kind==3 ? rng() : rng()&3;
        x[8]=kind<4 ? 0 : rng()&1;
    }
    std::vector<Word> scalar((n+3)/4+2,0), orig(scalar.size(),0x55555555), fast(scalar.size(),0xaaaaaaaa);
    scalar.front()=scalar.back()=orig.front()=orig.back()=fast.front()=fast.back()=0xbaddecaf;
    auto *out=reinterpret_cast<unsigned char *>(scalar.data()+1);
    for(unsigned i=0;i<n;++i){
        auto *x=p+9*i;
        unsigned count=0;
        for(unsigned j=0;j<n;++j){
            auto *y=p+9*j;
            if(i==j || !y[0] || !y[6] || y[8] || x[7]!=y[7])continue;
            unsigned a=x[1]+256*x[2], b=y[1]+256*y[2];
            count+=((x[3]^y[3])&1)^(b<a);
        }
        out[i]=x[0] && (x[8] || (x[6] && count<x[4]));
    }
    const auto before=data;
    topdown_iq_info_dpic(n,data.data(),orig.data()+1);
    ranked_iq(n,data.data(),fast.data()+1);
    if(orig!=scalar || fast!=scalar || data!=before){
        std::fprintf(stderr,"IQ mismatch original=%d fast=%d n=%u case=%u\n",orig!=scalar,fast!=scalar,n,kind);
        std::abort();
    }
}

int main(){
    std::mt19937 rng(17286511); unsigned total=0;
    for (unsigned n: {0,1,2,3,4,5,31,63,64,65,127,128,129,255,256,257,512,1001}){
        for (unsigned k=0;k<9;++k){test(n,k,rng); ++total;}
    }
    for (unsigned i=0;i<512;++i){test(rng()%263,i%7,rng); ++total;}
    std::printf("RANK verified %u trials\n",total);
}
