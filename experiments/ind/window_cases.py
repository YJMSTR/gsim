"""Reject malformed limits before DUT execution; exercise boundary arithmetic separately."""
import json, os, subprocess, sys
from pathlib import Path
from bench import P,X,E,W,APPS,src,verified,prior,load,sha,save,START,SPAN
stage='build'+sys.argv[1];exe=X/stage/str(W)/'native'
assert sha(exe)==load(prior(stage)/str(W)/'built.json')['models']['native']
source=r'''#include "instruction_window.h"
#include <cassert>
int main(){
  CycleWindow c; assert(!c.advance_to(5)); c.period=64;
  assert(!c.advance_to(63));assert(c.advance_to(64));assert(c.base==64);
  assert(!c.advance_to(64));assert(!c.advance_to(65));
  assert(c.advance_to(195));assert(c.base==192);assert(!c.advance_to(196));
  assert(c.advance_to(256));assert(c.base==256);
  InstructionWindow i;i.period=4;assert(!i.add(0));assert(!i.add(3));assert(i.add(2));
  assert(i.remainder==1);assert(!i.add(2));assert(i.add(9));assert(i.remainder==0);
  CycleWindow ticks;ticks.period=1;InstructionWindow each;
  for(unsigned j=1;j<=128;j++){assert(ticks.advance_to(j));assert(each.add(j));}
}'''
path=Path(os.environ['OUT'])/'window'
subprocess.run(['clang++-23','-std=c++17','-I'+str(P/'trees/window/src/test/csrc/difftest'),'-x','c++','-','-o',path],input=source,text=True,check=True)
subprocess.run([path],check=True)
cmd=[exe,'-i',verified(src['apps'][APPS[0]]),'--diff',verified(src['nemu']),'-b','0','-e','0','-C','1']
checks=[]
for env,reason in [({'DIFFTEST_N':'1','DIFFTEST_CYCLES':'1'},'mutually exclusive')]+[({kind:v},kind+' requires a positive')for kind in ('DIFFTEST_CYCLES','DIFFTEST_N') for v in ('','0','-1','64x','18446744073709551616')]:
    # GSIM sees the reset cycles before DiffTest parses its CLI.
    runtime=dict(GSIM_MT_EXECUTOR='dense',GSIM_THREADS=str(W),STV_WARM=str(START),STV_SPAN=str(SPAN))
    result=subprocess.run(cmd,cwd=path.parent,env=os.environ|env|runtime,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10)
    assert result.returncode==2 and reason.encode() in result.stdout,(env,result.returncode,result.stdout[-1000:])
    checks.append(dict(options=env,rc=result.returncode,diagnostic=reason))
save(E/'invalid.json',checks);print('window arithmetic passed, invalid CLI cases:',len(checks))
