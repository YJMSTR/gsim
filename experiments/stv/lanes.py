"""Lane-lift closed integer functions. No speculative memory or LLVM poison flags."""
from base import *


def lift(t,spec,path,out):
    allowed={'load':set(), 'store':set()}
    for k,name in [('load','inputs'),('store','outputs')]:
        for addr,length,*rest in spec[name]:allowed[k].update(range(addr,addr+length))
    assert not allowed['load']&allowed['store']
    bits=[];cost=Counter()
    def reg(token,typed=True):
        size,val=token.split(':')
        if val.startswith('v'):
            assert bits[int(val[1:])]==size;data='%'+val
        else:data=f'<i{size} {val}, i{size} {val}>'
        return (f'<2 x i{size}> ' if typed else '')+data
    def put(text):print('  '+text,file=out)
    print(f'define void @pair{t}(ptr noalias %a, ptr noalias %b) nounwind {{',file=out)
    for j,line in enumerate(path.open()):
        name,w,*args=line.split();cost[name]+=1;vt=f'<2 x i{w}>';dest=f'%v{len(bits)} = '
        if name in allowed:
            addr=int(args[0]);size=int(w)//8
            assert all(o in allowed[name] for o in range(addr,addr+size))
            for lane,ch in enumerate(('a','b')):
                p=f'%{ch}{j}';value=f'%x{ch}{j}'
                put(f'{p} = getelementptr i8, ptr %{ch}, i64 {addr}')
                if name=='load':put(f'{value} = load i{w}, ptr {p}, align {size}')
                else:
                    put(f'{value} = extractelement {reg(args[1])}, i32 {lane}')
                    put(f'store i{w} {value}, ptr {p}, align {size}')
            if name=='store':continue
            put(f'%tmp{j} = insertelement {vt} poison, i{w} %xa{j}, i32 0')
            put(dest+f'insertelement {vt} %tmp{j}, i{w} %xb{j}, i32 1')
        elif name in ('trunc','sext','zext'):
            put(dest+f'{name} {reg(args[0])} to {vt}')
        elif name=='icmp':
            put(dest+f'icmp {args[0]} {reg(args[1])}, {reg(args[2],False)}')
        elif name=='select':
            put(dest+'select '+', '.join(map(reg,args)))
        else:
            assert name in ('add','sub','mul','shl','lshr','ashr','and','or','xor')
            put(dest+f'{name} {reg(args[0])}, {reg(args[1],False)}')
        bits.append(w)
    put('ret void');print('}',file=out)
    return cost


def vectors(bind,units):
    selected={int(k):v for k,v in load(bind/'bindings.json').items()if v['ir']}
    assert not selected.keys() & (DIAGNOSTIC|EXTERNAL)
    with (OUT/'vectors.inc').open('x') as out:
        print('using PairFn=void(*)(Model*,Model*);',file=out)
        for k in selected:print(f'extern "C" void pair{k}(Model*,Model*);',file=out)
        print('static constexpr PairFn pairFns[]={',','.join('pair'+str(i)if i in selected else 'nullptr'for i in range(N)),'};',file=out)
    def compile_part(part):
        path=OUT/f'pair{part}.ll';obj=path.with_suffix('.o');counts=Counter();ids=[]
        with path.open('x')as out:
            for i in sorted(selected)[part::4]:
                counts.update(lift(i,selected[i],units/f'{i}.ir',out));ids.append(i)
        run(f'vec{part}',['clang-23','-O2','-march=znver4','-c',path,'-o',obj])
        run(f'disasm{part}',['llvm-objdump-23','--no-show-raw-insn','-d',obj]);bucket=Counter()
        for line in (OUT/f'disasm{part}.log').read_text().splitlines():
            symbol=re.search(r'<pair(\d+)>:',line)
            if symbol:t=int(symbol[1]);continue
            if re.search(r'\b(v?p(?:add|sub|mul|sll|srl|sra|xor|and|or|cmp|ternlog|blend|avg|min|max)\w*)\s',line):bucket[t]+=1
        return obj,ids,counts,bucket
    with ThreadPoolExecutor(4) as pool:parts=list(pool.map(compile_part,range(4)))
    counts=sum((v[2]for v in parts),Counter());actual=sum((v[3]for v in parts),Counter());assert actual
    report=dict(tasks=sorted(selected),operations=dict(counts),packed_machine_ops=dict(actual),packed_machine_total=sum(actual.values()))
    print('pair LLVM',len(selected),'kernels, packed ALU opcodes',sum(actual.values()),'in',len(actual),'tasks',flush=True)
    save(OUT/'vector.json',report);return [v[0]for v in parts]
