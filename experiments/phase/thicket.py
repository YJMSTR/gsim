"""Change only the GSIM IQ callback, without changing the frequency of any call."""
from pathlib import Path
import json,sys
from frontend import P,E,X,OUT,width,read,sha,run,commands
from host import build,src
from fold import prior

plugin=P/'trees/thicket/src/test/csrc/plugin/topdown'


def image(base):
    parent=prior(base+'Image');meta=read(parent/'built.json');assert meta['width']==width
    original=read(prior(base+'Build')/'stride.json')
    assert original['recipes'][base]==meta and read(prior(base+'Gate'+base)/'pass.json')['audit']['ok']
    assert sha(P/'trees/laskip/experiments/phase/las_audit.cpp')==original['observer']
    assert sha(X/meta['plan']/'all.bin')==meta['needs'] and sha(X/meta['reduce']/'prediction')==meta['pattern']
    cmd=read(commands/'topdown_iq_info.o.json');old=Path(cmd[1]);obj=Path(cmd[-1]);new=plugin/old.name
    assert cmd[-3:-1]==['-c','-o'] and cmd[0]=='clang++-23' and obj.name=='topdown_iq_info.o'
    assert sha(old.with_name('topdown_dpi.h'))==sha(plugin/'topdown_dpi.h')
    assert sha(old)=='af22364cd2eef303477c29b4aacd8af5b409096f715a42e67765eca3ba642eb7'
    common=[cmd[0],*cmd[2:-3]]
    build.run('plugin',[cmd[0],str(new),*cmd[2:-1],str(OUT/'rank.o')])
    build.run('renamed',[*common,'-Dtopdown_iq_info_dpic=ranked_iq','-c',str(new),'-o',str(OUT/'verify.o')])
    build.run('shadow',[*common,'-c',str(src/'iq_shadow.cpp'),'-o',str(OUT/'shadow.o')])
    build.run('cases',[*common,str(src/'iq_cases.cpp'),str(obj),str(OUT/'verify.o'),'-o',str(OUT/'cases')])
    run('trials',[OUT/'cases']);result=(OUT/'trials.log').read_text();assert result.startswith('RANK verified ')
    print(result,flush=True);(E/'cases.txt').write_text(result)
    images={};inputs={}
    for tag,h in meta['images'].items():
        exe=X/parent.name/tag;assert sha(exe)==h
        cmd=read(parent/(tag+'-link.cmd.json'));args=cmd['argv']
        assert not cmd['rc'] and args[args.index('-o')+1]==str(exe) and args.count(str(obj))==1
        for item in args:
            if item.endswith('.o') and item not in inputs:inputs[item]=sha(Path(item))
        if tag=='native':args[args.index(str(obj))]=str(OUT/'rank.o')
        else:
            assert tag=='checked'
            args[2:2]=['-Wl,--wrap=topdown_iq_info_dpic',str(OUT/'verify.o'),str(OUT/'shadow.o')]
        args[args.index('-o')+1]=str(OUT/tag)
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    tk=dict(parent=base,source=sha(new),header=sha(plugin/'topdown_dpi.h'),prior=sha(old),prior_obj=sha(obj),
            shadow=sha(src/'iq_shadow.cpp'),cases=sha(src/'iq_cases.cpp'),target=sha(OUT/'rank.o'))
    out=dict(meta,thicket=tk,images=images,sizes={k:(OUT/k).stat().st_size for k in images})
    (E/'inputs.json').write_text(json.dumps(inputs));(E/'built.json').write_text(json.dumps(out,indent=1))
    print('THICKET',tk,images)


def check(label,stage):
    meta=read(prior(label+'Image')/'built.json');base=meta['thicket']['parent'];warm=stage==label+'Gate'
    def rows(tag):
        if not warm:return [json.loads((prior(tag)/'runs.jsonl').read_text())['row']]
        return [doc['rows'][0] for doc in map(json.loads,(prior(tag)/'gate.jsonl').read_text().splitlines()) if doc['arm']=='phase']
    left=rows(base+'Gate' if warm else base+'Gate'+base);right=rows(stage)
    assert len(left)==(2 if warm else 1)
    audit={}
    for old,new in zip(left,right,strict=True):
        assert old['endpoint']==new['endpoint'];a=P/old['folder'];b=P/new['folder']
        for f in ('weft.tsv','reuse.tsv','state.bin','ordered.bin','nstep.bin'):assert sha(a/f)==sha(b/f),f
        calls,n,k=map(int,(b/'iq.tsv').read_text().split());assert calls>=(1028 if warm else 100004) and 0<=k<=n and n>0
        audit[new['folder']]=dict(calls=calls,entries=n,ranked=k,share=k/n)
    (E/'exact.json').write_text(json.dumps(audit,indent=1));print('RANKED',stage,audit)


def league(base,label):
    doc=read(prior(base+'Build')/'stride.json');r,s,eager,delta=doc['labels'];assert delta==base
    assert doc['width']==width and E.name==label+'Build'
    folder=prior(label+'Image');meta=read(folder/'built.json');assert meta['thicket']['parent']==base
    assert read(prior(label+'Gate')/'passed.json')['compiled']==meta and read(prior(label+'Audit')/'frame-audit.json')['ok']
    assert read(prior(label+'Check')/'exact.json') and sha(plugin/'topdown_iq_info.cpp')==meta['thicket']['source']
    for group in ('images','recipes'):del doc[group][eager]
    for item,h in read(folder/'inputs.json').items():assert sha(Path(item))==h and doc['inputs'].setdefault(item,h)==h
    for arm in (s,base):
        for tag,h in doc['images'][arm].items():
            path=X/(base+'Build')/(arm+'-'+tag);assert sha(path)==h
            (OUT/path.name).symlink_to(path)
    for tag,h in meta['images'].items():
        path=X/folder.name/tag;assert sha(path)==h
        (OUT/(label+'-'+tag)).symlink_to(path)
    doc['labels']=[r,s,base,label];doc['images'][label]=meta['images'];doc['recipes'][label]=meta
    (E/'stride.json').write_text(json.dumps(doc,indent=1));print('THICKET',doc['labels'])


if __name__=='__main__':{'image':image,'check':check,'league':league}[sys.argv[1]](*sys.argv[2:])
