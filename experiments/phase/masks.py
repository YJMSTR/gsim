"""Check exactly the same bytes on x86-64, including holes in shared lines."""
from collections import defaultdict


def pieces(addresses):
    if not addresses:return
    start=end=addresses[0]
    for pos in addresses[1:]+[None]:
        if pos!=end+1:
            while start<=end:
                n=1<<min(3,(end-start+1).bit_length()-1)
                yield start,n
                start+=n
            start=pos
        end=pos


def guards(stream,t,direct,pred,threshold):
    assert direct and threshold>=2
    fn=f'phase_check_{t}';bad=f'.Lbad{t}'
    out=[f'.p2align 4\n.globl {fn}\n{fn}:']
    by_line=defaultdict(list)
    for p in sorted(direct):
        assert 0<=p<len(pred);by_line[p&~63].append(p)
    vector=False;last_mask=None;last_key=None;constants={};scalar=[];count=0
    def flush():
        nonlocal count
        for a,n in pieces(scalar):
            k=int.from_bytes(pred[a:a+n],'little',signed=True)
            if n==8 and not -2**31<=k<2**31:
                out.append(f'movabsq ${k},%rax\ncmpq %rax,{a}(%rdi)')
            else:
                op={1:'b',2:'w',4:'l',8:'q'}[n];out.append(f'cmp{op} ${k},{a}(%rdi)')
            out.append(f'jne {bad}');count+=1
        scalar.clear()
    for line,addresses in by_line.items():
        if sum(1 for _ in pieces(addresses))<threshold:
            scalar.extend(addresses);continue
        flush();vector=True
        bits=sum(1<<(p-line)for p in addresses)
        value=bytearray(64)
        for a in addresses:value[a-line]=pred[a]
        key=bytes(value)
        if key!=last_key:
            if not any(key):out.append('vpxord %zmm0,%zmm0,%zmm0')
            else:
                label=constants.setdefault(key,f'.Lword{t}_{len(constants)}')
                out.append(f'vmovdqa64 {label}(%rip),%zmm0')
            last_key=key
        mask=''
        if bits!=2**64-1:
            if bits!=last_mask:
                out.append(f'movabsq ${bits},%rdx\nkmovq %rdx,%k1');last_mask=bits
            mask='{%k1}'
        # Mask the memory operand itself. Checking a masked result of a
        # full-line load could still race an unrelated writer or fault.
        out.append(f'vpcmpneqb {line}(%rdi),%zmm0,%k2{mask}\nkortestq %k2,%k2\njne {bad}')
        count+=1
    flush()
    clean='vzeroupper\n' if vector else ''
    out.append(f'{clean}movl $1,%eax\nret\n{bad}:\n{clean}xorl %eax,%eax\nret')
    if constants:
        out.append('.pushsection .rodata\n.p2align 6')
        for data,label in constants.items():out.append(label+':\n.byte '+','.join(map(str,data)))
        out.append('.popsection')
    print('\n'.join(out),file=stream)
    return count
