"""Issue bounded address hints during inter-generation idle time, never a load."""
import sys


KERNEL = r'''
static_assert(W == std::size(harbor_banks));
constexpr bool harbor_coverage_witness(){
    for(const auto &b:harbor_banks){
        if(!b.n || b.q>sizeof(Model) || b.d>sizeof(Model) ||
           b.n>sizeof(Model)-b.q || b.n>sizeof(Model)-b.d)return false;
        size_t first=0;
        for(size_t i=0;i<b.lines;i+=8){
            size_t end=i+(b.lines-i<8?b.lines-i:8);
            if(first!=i*64 || (end-1)*64>=b.n)return false;
            first=end*64;
        }
        if(first<b.n || first-b.n>=64)return false;
    }
    return true;
}
static_assert(harbor_coverage_witness());
template<bool WithQ> inline void harbor_idle(Model *d,unsigned w,unsigned &cursor){
    const auto &b=harbor_banks[w];
    if(cursor>=b.lines)return;
    const char *p=reinterpret_cast<const char*>(d);
    const unsigned left=b.lines-cursor;
    const unsigned stop=cursor+(left<8?left:8);
    for(;cursor<stop;++cursor){
        size_t off=size_t(cursor)*64;
        __builtin_prefetch(p+b.d+off,0,3);
        if constexpr(WithQ)__builtin_prefetch(p+b.q+off,0,3);
    }
}
'''


def emit(banks, width, out):
    assert len(banks) == width > 0
    ranges, rows = [], []
    for q, d, n in banks:
        assert 0 <= min(q, d) and n > 0 and max(q, d)+n <= 2*sys.maxsize+1
        lines = (n+63)//64
        assert lines < 1<<32
        ranges.extend(((q, q+n), (d, d+n)))
        rows.append((q, d, n, lines))
    ranges.sort()
    assert all(x[1] <= y[0] for x, y in zip(ranges, ranges[1:]))
    with (out/'harbor.inc').open('x') as f:
        print('struct HintBank {size_t q,d,n; unsigned lines;};', file=f)
        print('constexpr HintBank harbor_banks[]={', file=f)
        for row in rows:
            print('{%d,%d,%d,%d},' % row, file=f)
        print('};', KERNEL, file=f)
    return dict(bytes=sum(b[2] for b in rows), lines=sum(b[3] for b in rows),
                tail_banks=sum(b[2]%64 != 0 for b in rows), max_batches=max((b[3]+7)//8 for b in rows))
