"""Replace only the local comparison code of a verified Relay image."""
from pathlib import Path
import json,re,sys
from frontend import E,X,OUT,read,run,sha,width
from fold import prior
from host import build,sources


def repack(parent,plan):
    source=prior(parent+'Build');meta=read(source/'built.json')
    assert meta==read(prior(parent+'Gate')/'passed.json')['compiled'] and meta['width']==width
    assert read(prior(parent+'Audit')/'frame-audit.json')['ok'] and meta['relay']['mode']=='pack'
    old=meta['plan'];guard0=read(prior(old)/'guard.json');guard1=read(prior(plan)/'guard.json')
    count0=guard0['counts'].pop('comparisons');count1=guard1['counts'].pop('comparisons')
    assert guard0==guard1 and read(prior(plan)/'witness.json')['check']['ok']
    for name in ('expected.bin','all.bin','edges.bin','selected.inc','schedule.inc','tables.o'):
        assert sha(X/old/name)==sha(X/plan/name),name
    asm=(X/plan/'guard.S').read_text()
    asm,n=re.subn(r'^\.p2align 4\n\.globl (phase_check_\d+)$',r'.section .text.\1,"ax",@progbits\n\g<0>',asm,flags=re.M)
    assert n==guard1['counts']['checked_tasks']
    (OUT/'check.S').write_text(asm);run('guards',['clang-23','-c','check.S','-o','check.o'])
    pick=meta['relay']['stage'];opts=read(prior(pick)/'selection.json');base=opts['base']
    overlay=X/pick;prev=overlay/'packed.o';assert sha(prev)==opts['hashes']['packed.o']==meta['echo']['packed']
    objects=[]
    for unit in read(prior(base)/'objects.json'):
        obj=unit['unit']+'.o';file=X/base/obj;assert sha(file)==unit['digest']
        objects.append(overlay/obj if unit['unit'] in opts['changed'] else file)
    flags=['ld','-r','-T',X/base/'order.ld','-o']
    # Rebuild a control object first. Any difference means some input moved.
    run('control',[*flags,'control.o',X/base/'check.o',*objects,overlay/'transfers.o'])
    assert sha(OUT/'control.o')==meta['echo']['packed']
    run('vector',[*flags,'packed.o','check.o',*objects,overlay/'transfers.o'])
    obs,host,ld,kept=sources();assert meta['kept']==kept
    images={}
    for tag,digest in meta['images'].items():
        cmd=read(source/(tag+'-link.cmd.json'));args=cmd['argv'];image=X/(parent+'Build')/tag
        assert cmd['rc']==0 and sha(image)==digest and args.count(str(prev))==1
        assert args[args.index('-o')+1]==str(image)
        args[args.index(str(prev))]=str(OUT/'packed.o');args[args.index('-o')+1]=str(OUT/tag)
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    cv=dict(parent=parent,old=count0,new=count1,vectors=asm.count('vpcmpneqb'),
            guard_before=(X/old/'guards.o').stat().st_size,guard_after=(X/plan/'guards.o').stat().st_size)
    print('COVENANT',width,cv)
    result=dict(meta,plan=plan,images=images,sizes={tag:(OUT/tag).stat().st_size for tag in images},
                echo=dict(meta['echo'],packed=sha(OUT/'packed.o')),covenant=cv)
    (E/'built.json').write_text(json.dumps(result,indent=1))

if __name__=='__main__':repack(*sys.argv[1:])
