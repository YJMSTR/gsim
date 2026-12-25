#include "SimTop.h"
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <string>
#include <utility>

// Only training. Every observed byte is either a bitwise OR of changes or the
// intersection of values; no instruction/address trace is an input to codegen.
using Byte = unsigned char;
static std::vector<Byte> anyOne, anyZero, last;
static unsigned long long transitions;
static unsigned first, stop, count, low, high;
static unsigned cursor;
static std::vector<std::pair<unsigned,unsigned>> ranges;
static void exclude(unsigned start, unsigned n) {
  if(start<cursor || start+n>high) std::abort();
  if(cursor<start) ranges.emplace_back(cursor,start);
  cursor=start+n;
}
#include "banks.inc"
void stv_enter(SSimTop *&d) {
  if (!stop) {
    first = std::stoul(getenv("PH_FIRST")); stop = std::stoul(getenv("PH_STOP"));
    auto base = reinterpret_cast<Byte*>(d);
    low = reinterpret_cast<Byte*>(&d->mtRegisterSrcW0) - base;
    high = reinterpret_cast<Byte*>(&d->_var_end) - base;
    anyOne.resize(high); anyZero.resize(high); last.resize(high);
    FILE *fp = fopen("layout.txt", "wx"); if (!fp) std::abort();
    fprintf(fp, "region %u %u %zu\n",low,high,size_t(reinterpret_cast<Byte*>(&d->_var_start)-base));
    cursor=low;
    describe(d,fp); exclude(high,0); if (fclose(fp)) std::abort();
  }
  if (d->cycles < first || d->cycles >= stop) return;
  auto src = reinterpret_cast<const Byte*>(d);
  auto * __restrict a=anyOne.data(), * __restrict b=anyZero.data(), * __restrict prev=last.data();
  unsigned differences = 0;
  for (auto [lo,hi] : ranges) for (unsigned j=lo;j<hi;++j) {
    Byte v=src[j]; a[j]|=v; b[j]|=~v; differences += prev[j]!=v; prev[j]=v;
  }
  if (count++) transitions += differences;
}
void stv_release(SSimTop *d) {
  if(count!=stop-first || count<2) std::abort();
  d->mtStopWorkers();
  FILE *fp=fopen("changes.bin","wx"); if (!fp) std::abort();
  for (auto* v:{&anyOne,&anyZero}) if (fwrite(v->data(),1,high,fp)!=high) std::abort();
  if(fclose(fp)) std::abort();
  unsigned stable=0, fixed=0, scanned=0;
  for (auto [lo,hi] : ranges) for (unsigned j=lo;j<hi;++j) {
    ++scanned;
    int changed=anyOne[j]&anyZero[j]; stable+=!changed; fixed+=8-__builtin_popcount(changed);
  }
  fp=fopen("stats.txt","wx"); if(!fp) std::abort();
  fprintf(fp,"%u %u %u %u %u %u %.2f\n",low,high,count,stable,fixed,scanned,double(transitions)/(count-1));
  if (fclose(fp)) std::abort();
  delete d;
}
