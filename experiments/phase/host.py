"""Only the driver varies. All builds contain the original ready model and host objects."""
import re, sys
from frontend import P, X, E, OUT, width, commands, model, read, sha
from pathlib import Path
src = Path(__file__).resolve().parent
sys.path.insert(0,str(P/'trees/engine/experiments/ind'))
import build

def sources():
    common,original,manifest = ('common01','source01',P/'inputs/manifest.json') if width==8 else ('commonW1/16','wideSource/16',P/'evidence/commonW1/16/manifest.json')
    observer = read(manifest)
    assert Path(observer['model_dir'])==model and observer['worker_count']==width
    host=X/common
    for name,val in read(P/'evidence'/common/'common.json')['objects'].items(): assert sha(host/(name+'.o'))==val
    ld = read(commands/'emu.json'); hashes = read(P/'evidence'/original/'objects.json'); kept=0
    for i,arg in enumerate(ld):
        obj=Path(arg)
        if obj.suffix!='.o': continue
        assert sha(obj)==hashes[arg]
        if obj.stem in ('emu','difftest','gsim'): ld[i]=str(host/obj.name)
        else: kept+=1
    assert kept==len(hashes)-3
    return observer,host,ld,kept

def link(name,ld,extras):
    ld=ld.copy(); ld[ld.index('-o')+1]=str(OUT/name)
    build.run(name+'-link',[ld[0],'-pthread',*extras,*ld[1:]])
    return sha(OUT/name)

def banks(observer):
    lines=['static void describe(SSimTop *d, FILE* f){',
           'auto off=[d](auto &field){return size_t((char*)&field-(char*)d);};']
    for b in observer['banks']:
        q,d=b['src_name'],b['name']
        lines.append(f'fprintf(f,"bank %zu %zu %zu\\n",off(d->{q}),off(d->{d}),sizeof(d->{q}));')
    header=(model/'SimTop.h').read_bytes()
    ports=re.findall(rb'^void set_([\w$]+)\(',header,re.M);assert ports and len(ports)==len(set(ports))
    for p in ports:
        k=p.decode();lines.append(f'fprintf(f,"input %zu %zu\\n",off(d->{k}),sizeof(d->{k}));')
    # Large backing arrays are never constant candidates: avoid streaming
    # memories that are looked up by a runtime address through the profiler.
    tail=header.split(b'uint32_t _var_start;',1)[1].split(b'uint32_t _var_end;',1)[0]
    for k,n in re.findall(rb'^.*? ([\w$]+)\[(\d+)\]; // width',tail,re.M):
        if int(n)>=256:
            field=k.decode()
            lines.append(f'exclude(off(d->{field}),sizeof(d->{field}));')
    lines.append('}')
    (OUT/'banks.inc').write_text('\n'.join(lines)+'\n')

def trainer():
    obs,host,ld,n=sources();banks(obs)
    build.compile_one(('train',src/'train.cpp','gsim',['-I'+str(OUT)]))
    digest=link('train',ld,[OUT/'train.o'])
    builddata=dict(width=width,model=str(model),kept=n,exe=digest)
    (E/'trainer.json').write_text(build.json.dumps(builddata,indent=2))
    print(builddata)

if __name__=='__main__': trainer()
