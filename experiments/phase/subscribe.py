"""Change only the driver; the warm and from-reset checks use one image."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import P,X,E,OUT,read,sha,width
from fold import prior
from host import sources,build
src=P/'trees/tandem/experiments/phase'


def assemble(base,quill,label):
    control=prior(base+'Build');folder=X/control.name
    sealed=read(control/'stride.json');assert sealed['width']==width and label not in sealed['labels']
    incumbent,frozen=sealed['labels'];meta=sealed['recipes'][frozen]
    other=read(prior(quill+'Build')/'stride.json')
    assert other['labels']==[incumbent,quill] and other['width']==width
    assert other['observer']==sealed['observer']
    if other['reference']!=sealed['reference']:
        ref=read(prior(sealed['reference']+'Build')/'stride.json')
        assert ref['reference']==other['reference'] and ref['width']==width
        assert ref['images'][incumbent]==other['images'][incumbent]
        assert ref['recipes'][incumbent]==other['recipes'][incumbent]
    assert other['images'][incumbent]==sealed['images'][incumbent]
    assert other['recipes'][incumbent]==sealed['recipes'][incumbent]
    assert other['runtime']==sha(src/'runtime.cpp') and other['recipes'][quill]['quill']['parent']==incumbent
    assert read(prior(quill+'Gate'+quill)/'pass.json')['audit']['ok']
    assert len({incumbent,frozen,quill,label})==4
    for stage,doc,name in ((quill,other,quill),(base,sealed,frozen)):
        for tag,digest in doc['images'][name].items():
            image=X/(stage+'Build')/(name+'-'+tag)
            assert sha(image)==digest
            (OUT/image.name).symlink_to(image)
    assert E.name==label+'Build' and meta==read(prior(frozen+'Gate')/'passed.json')['compiled']
    assert read(prior(frozen+'Audit')/'frame-audit.json')['ok'] and meta['relay']['mode']=='pack'
    previous=read(prior(base+'Gate'+frozen)/'pass.json')
    assert previous['audit']['ok'] and previous['spec']['images']==sealed['images']
    assert sealed['observer']==sha(P/'trees/laskip/experiments/phase/las_audit.cpp')
    assert sealed['runtime']==sha(P/'trees/stride/experiments/phase/runtime.cpp')
    assert sha(X/meta['plan']/'all.bin')==meta['needs'] and sha(X/meta['reduce']/'prediction')==meta['pattern']
    assert read(prior(meta['plan'])/'witness.json')['check']['physical_lanes']==width
    obs,host,ld,kept=sources();assert kept==meta['kept'] and len(obs['events'])==meta['events']
    for obj,digest in sealed['inputs'].items():assert sha(Path(obj))==digest
    def compile_one(tag):
        args=['-I'+str(X/meta['plan'])]+(['-DIND_AUDIT'] if tag=='checked' else [])
        build.compile_one((tag,src/'runtime.cpp','gsim',args))
    images={};inputs=sealed['inputs'].copy()
    with ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,('native','checked')))
    for tag,digest in sealed['images'][frozen].items():
        name=frozen+'-'+tag;exe=folder/name
        assert sha(exe)==digest
        command=read(control/(name+'-link.cmd.json'));args=command['argv']
        assert command['rc']==0 and args[:2]==[ld[0],'-pthread'] and Path(args[2]).parent==folder
        assert args[args.index('-o')+1]==str(exe)
        args[2]=str(OUT/(tag+'.o'));args[args.index('-o')+1]=str(OUT/tag)
        for obj in args[3:]:
            if not obj.endswith('.o') or obj in inputs:continue
            assert tag=='checked' and Path(obj)==folder/'observer.o'
            inputs[obj]=sha(Path(obj))
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
        (OUT/(label+'-'+tag)).symlink_to(tag)
    source=sha(src/'runtime.cpp')
    candidate=dict(meta,images=images,sizes={t:(OUT/t).stat().st_size for t in images},quill=dict(parent=frozen,driver=source))
    (E/'built.json').write_text(json.dumps(candidate,indent=1))
    result=dict(width=width,labels=[incumbent,quill,frozen,label],
                recipes={**sealed['recipes'],quill:other['recipes'][quill],label:candidate},
                images={**sealed['images'],quill:other['images'][quill],label:images},inputs=inputs,
                reference=sealed['reference'],observer=sealed['observer'],runtime=source,controls=[base,quill])
    (E/'stride.json').write_text(json.dumps(result,indent=1))
    print('QUILL',width,frozen,label,images)


if __name__=='__main__':assemble(*sys.argv[1:])
