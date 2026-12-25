"""Wrap the PH success edge, not the task's dependency/publish protocol."""
import json,sys
from frontend import E,X,OUT,P,read,run,sha,width
from fold import prior
from host import link,sources


def assembly(tasks):
    code=['.text'];emit=code.append
    # Runtime flag, R and W belong to the unique executing lane. The x86
    # masked loads access only the certified bytes, never the whole line.
    for t,row in sorted(tasks.items(),key=lambda p:(p[1]['lane'],p[0])):
        masks=row['masks'];storage=f'.Lcache{t}';fail=f'.Lmiss{t}';test=f'.Lkey{t}'
        fn=f'__wrap_phase_body_{t}';body=f'__real_phase_body_{t}'
        emit(f'.local {storage}\n.comm {storage},{64*(len(masks)+1)},64')
        emit(f'.section .text.{fn},"ax",@progbits\n.p2align 5\n.globl {fn}\n.hidden {fn}\n.type {fn},@function\n{fn}:')
        emit(f'lea {storage}(%rip),%rsi; cmpb $0,(%rsi); je {fail}')
        emit(f'#ifdef IND_AUDIT\nxor %r11d,%r11d\n{test}:\n#endif')
        def walk(save):
            last=None
            for j,(a,bits) in enumerate(masks):
                pos=64*(j+1);size=bits.bit_count();at=(bits&-bits).bit_length()-1
                if size in (1,2,4,8) and bits>>at==(1<<size)-1:
                    suffix,reg={1:('b','%al'),2:('w','%ax'),4:('l','%eax'),8:('q','%rax')}[size]
                    emit(f'mov{suffix} {a+at}(%rdi),{reg}')
                    if save:emit(f'mov{suffix} {reg},{pos+at}(%rsi)')
                    else:emit(f'cmp{suffix} {reg},{pos+at}(%rsi); jne {fail}')
                    continue
                mask=''
                if size<64:
                    if bits!=last:
                        emit(f'movabsq ${bits},%rcx; kmovq %rcx,%k1');last=bits
                    mask='{%k1}{z}'
                emit(f'vmovdqu8 {a}(%rdi),%zmm0{mask}')
                if save:emit(f'vmovdqa64 %zmm0,{pos}(%rsi)')
                else:emit(f'vpcmpneqb {pos}(%rsi),%zmm0,%k2; kortestq %k2,%k2; jne {fail}')
        walk(False)
        emit('vzeroupper')
        emit(f'''#ifdef IND_AUDIT
 test %r11d,%r11d; jne .Lverified{t}
 push %rdi; call {body}; pop %rdi; lea {storage}(%rip),%rsi
 mov $1,%r11d; jmp {test}
.Lverified{t}: incq echo_hits+{64*t}(%rip)
#endif
 ret
{fail}:
#ifdef IND_AUDIT
 cmpb $0,(%rsi); je .Lfill{t}
 test %r11d,%r11d; je .Lfill{t}
 mov ${t},%edi; jmp echo_mismatch
.Lfill{t}:
#endif
 vzeroupper; push %rdi; call {body}; pop %rdi; lea {storage}(%rip),%rsi''')
        walk(True)
        emit(f'movb $1,(%rsi); vzeroupper; ret\n.size {fn},.-{fn}')
    emit('.section .note.GNU-stack,"",@progbits')
    (OUT/'echo.S').write_text('\n'.join(code)+'\n')


def build(stage,threshold):
    doc=read(prior(stage)/'tiles.json');base=doc['base'];tag=doc['build'];image=X/tag
    assert base==read(prior(tag)/'built.json') and base['width']==width
    gate=tag.removesuffix('Build')+'Gate'
    assert read(prior(gate)/'passed.json')['compiled']==base
    assert read(prior(tag.removesuffix('Build')+'Audit')/'frame-audit.json')['ok']
    for k,digest in base['images'].items():assert sha(image/k)==digest
    cuts=read(prior(base['overlay'])/'cuts.json');origin=X/cuts['image'];out=X/base['plan']
    assert read(prior(base['plan'])/'witness.json')['check']['ok']
    assert sha(out/'all.bin')==base['needs'] and sha(X/base['reduce']/'prediction')==base['pattern']
    obs,host,ld,kept=sources();assert kept==base['kept']
    tasks={int(t):r for t,r in doc['tasks'].items() if r['score']>=float(threshold)};assert tasks
    assembly(tasks)
    (OUT/'audit.cpp').write_text('''#include <cstdio>
#include <cstdlib>
extern "C" {
struct alignas(64) Counter {unsigned long hits;};
Counter echo_hits['''+str(base['tasks'])+'''];
void echo_mismatch(unsigned t){fprintf(stderr,"echo mismatch %u\\n",t);abort();}
}
__attribute__((destructor)) static void report(){
    FILE *out=nullptr;
    for(unsigned t=0;t<sizeof(echo_hits)/sizeof(Counter);++t){
        if(!echo_hits[t].hits)continue;
        if(!out)out=fopen("reuse.tsv","wx");
        if(!out||fprintf(out,"%u %lu\\n",t,echo_hits[t].hits)<0)abort();
    }
    if(out&&fclose(out))abort();
}
''')
    run('audit',['clang++-23','-c','-O2','audit.cpp','-o','echo-audit.o'])
    extra=['-Wl,--wrap=phase_body_'+str(t)for t in tasks]
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',out/'tables.o',image/'packed.o',*extra]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    observer=[OUT/'echo-audit.o',host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for arm in ('native','checked'):
        audit=arm=='checked';obj=arm+'-echo.o'
        run('asm-'+arm,['clang-23','-c','echo.S',*(['-DIND_AUDIT'] if audit else []),'-o',obj])
        images[arm]=link(arm,ld,[origin/(arm+'.o'),image/(arm+'-verify.o'),OUT/obj,*common,*(observer if audit else [])])
    echo=dict(stage=stage,threshold=float(threshold),count=len(tasks),ir=sum(r['work'] for r in tasks.values()),
              bytes=sum((len(r['masks'])+1)*64 for r in tasks.values()),source=sha(OUT/'echo.S'),packed=sha(image/'packed.o'))
    print(echo);identity=dict(base,images=images,sizes={k:(OUT/k).stat().st_size for k in images},echo=echo)
    (E/'built.json').write_text(json.dumps(identity,indent=1))


def audit(gate):
    result=read(prior(gate)/'passed.json');cfg=result['compiled']['echo'];doc=read(prior(cfg['stage'])/'tiles.json')
    checked={}
    for line in (prior(gate)/'gate.jsonl').read_text().splitlines():
        rec=json.loads(line)
        if rec['arm']!='phase':continue
        row=rec['rows'][0];assert row['check']['ok']
        hits={};weight=0
        for record in (P/row['folder']/'reuse.tsv').read_text().splitlines():
            t,n=record.split();n=int(n);task=doc['tasks'][t]
            assert task['score']>=cfg['threshold'] and t not in hits and 0<n<=rec['cycles']+4
            hits[t]=n;weight+=n*task['work']
        assert hits and weight and rec['case'] not in checked
        print(rec['case'],len(hits),sum(hits.values()),weight/(rec['cycles']+4),flush=True)
        checked[rec['case']]=dict(hits=hits,work=weight)
    assert set(checked)==set(doc['apps'])
    (E/'echo.json').write_text(json.dumps(checked))

if __name__=='__main__':
    if len(sys.argv)==2:audit(sys.argv[1])
    else:build(*sys.argv[1:])
