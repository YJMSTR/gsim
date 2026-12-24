"""Link the immutable task bodies. Only the physical executor and host hooks change."""
from plan import *
import shutil


def observer():
    api=A['helpers'];calls=load(verified(api['events.json']))
    text=verified(api['observe.inc']).read_text().split('static void adjust(')[0]
    text=text.replace('if(core>=NUM_CORES','if(!event)return;\n  if(core>=NUM_CORES')
    shutil.copyfile(verified(api['calls.inc']),OUT/'calls.inc')
    inject='''
void trace_begin(){
  state=fopen("state.bin","wbx");event=fopen("events.bin","wbx");diff=fopen("nstep.bin","wbx");owner=pthread_self();
  if(!state||!event||!diff)abort();
}
void trace_reset(){
  ++step;commits=fused=exceptions=interrupts=traps=order=0;memset(events,0,sizeof events);
}
void trace_end(SSimTop* s){
  joined();auto start=(unsigned char*)&s->mtRegisterSrcW0;
  auto mid=(unsigned char*)&s->_var_start;auto last=(unsigned char*)&s->_var_end;
  Digest a=XXH3_128bits(start,mid-start),b=XXH3_128bits(mid,last-mid);
  U e[]={s->cycles,commits,fused,exceptions,interrupts,traps,order};
  if(fwrite(&a,16,1,state)!=1||fwrite(&b,16,1,state)!=1||fwrite(e,sizeof e,1,event)!=1||fwrite(events,sizeof events,1,event)!=1)abort();
}
void trace_close(){if(fclose(state)||fclose(event)||fclose(diff))abort();}
extern "C" int __real__Z14difftest_nstepib(int,bool);
extern "C" int __wrap__Z14difftest_nstepib(int n,bool enable){
  int result=__real__Z14difftest_nstepib(n,enable);
  if(diff){
    if(n<0||!enable||!pthread_equal(owner,pthread_self()))abort();
    U record[]={step,unsigned(n),enable,U(result)};
    if(fwrite(record,sizeof record,1,diff)!=1)abort();
  }
  return result;
}
'''
    (OUT/'observer.cpp').write_text(f'#define EVENT_KINDS {len(calls)}\n'+text+inject)
    (OUT/'off.cpp').write_text('#include "SimTop.h"\nvoid trace_begin(){abort();}void trace_reset(){abort();}void trace_end(SSimTop*){abort();}void trace_close(){abort();}\n')
    return calls


def build(bind,phase):
    begin=time.monotonic();generate(bind,OUT,phase);calls=observer()
    assert 'bool SSimTop::mtAnyAsyncResetAsserted() {\n  return false;' in verified(A['ctrl']).read_text()
    stock=load(ROOT/'evidence/reference.json')['stock'];stock['path']=str(ROOT.parent/stock['path'])
    run('reference',['llvm-objcopy-23','--redefine-sym','__wrap__ZN7SSimTop7mtStartEv=old_start',
                     '--redefine-sym','__wrap__ZN7SSimTop6stepMtEv=old_step',verified(stock),OUT/'stock.o'])
    flags=['clang++-23','-std=c++17','-pthread','-DGSIM_STV','-DKMH_INSTR_BATCH','-I'+str(OUT),*[x.replace('@DT',str(DT)) for x in A['compile']]]
    cs=DT/'src/test/csrc'
    sources={'engine':SRC/'engine.cpp','observer':OUT/'observer.cpp','off':OUT/'off.cpp',
             'gsim':cs/'gsim/gsim.cpp','difftest':cs/'difftest/difftest.cpp','emu':cs/'emu/emu.cpp'}
    vector_objs=[]
    if phase>=2:
        from lanes import vectors
        vector_objs=vectors(bind,bind.parent/'lower/units')
    with ThreadPoolExecutor(3)as pool:
        jobs=[pool.submit(run,k,[*flags,'-DSTV_PHASE='+str(phase),'-c',source,'-o',OUT/(k+'.o')]) for k,source in sources.items()]
        for job in jobs:job.result()
    objs=[OUT/Path(p).name if Path(p).stem in sources else Path(p) for p in A['objects']]
    assert len(objs)==len(set(objs))
    ld=['clang++-23','-pthread','-Wl,--wrap=_ZN7SSimTop7mtStartEv','-Wl,--wrap=_ZN7SSimTop6stepMtEv',OUT/'stock.o',OUT/'engine.o']
    ld+=vector_objs
    for exe in ('check','native'):
        instrument=[OUT/'observer.o',*['-Wl,--wrap='+name for name in ['_Z14difftest_nstepib',*calls]]]if exe=='check'else [OUT/'off.o']
        run('link-'+exe,[*ld,*instrument,*objs,*A['link'],OUT/exe])
    summary=dict(phase=phase,models={x:sha(OUT/x) for x in ('native','check')},seconds=time.monotonic()-begin,events=calls,compiled=list(sources),control=stock)
    print(summary['models'],summary['seconds']);save(OUT/'built.json',summary)
if __name__=='__main__':build(Path(sys.argv[1]),int(sys.argv[2]))
