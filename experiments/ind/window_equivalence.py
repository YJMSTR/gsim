"""Correctness only. Compare new clocks to serial oracles already accepted in the gate."""
from contextlib import ExitStack
import os, re, socket, sys
from bench import APPS, E, P, W, X, Parent, SPAN, compare, inspect, load, prior, save, sha, spec

gate=load(prior(sys.argv[1])/'passed.json');assert W==gate['width']
exe=X/sys.argv[2]/str(W)/'checked';assert sha(exe)==gate['build']['models']['checked']
kinds=len(gate['build']['events']);cases={'every':1,'long':2**64-1}
answers=[]
with ExitStack() as scope:
    parents=[]
    for key,period in cases.items():
        spec['variants'][key]={'DIFFTEST_CYCLES':period}
        fd=os.memfd_create('equivalence');scope.callback(os.close,fd)
        with ExitStack() as pair:
            peers=socket.socketpair()
            for sock in peers:pair.enter_context(sock)
            for app,peer in zip(APPS,peers,strict=True):
                p=Parent(exe,key,app,fd,peer.fileno());scope.callback(p.close);parents.append(p)
    for p in parents:p.ready()
    for p in parents:
        p.prepare('oracle','serial',W,0,False);p.send();row=p.finish();inspect(row,p.policy,'serial')
        ref=gate['references']['strict'][p.name];ep=row['endpoint'];period=cases[p.policy]
        for k in ('pc','instr','cycles','instructions','packets','fused'):assert ep[k]==ref['endpoint'][k]
        text=(P/row['folder']/'emu.log').read_text()
        c={k:int(v)for k,v in re.findall(r'(\w+)=(\d+)',re.search(r'\[cycle\] (.*)',text)[1])}
        spent=int(re.search(r'Guest cycle spent: ([\d,]+)',text)[1].replace(',',''))
        assert c['period']==period and c['guest_clocks']==spent-1
        if p.policy=='every':
            assert ep['checks']==ref['endpoint']['checks']==c['cycle_boundaries'] and not ep['tail']
        else:
            assert c['open_clocks']==c['guest_clocks'] and not c['cycle_boundaries']
            assert ep['tail']==ep['checks']==1
        row['clock']=c;row['check']=compare(ref,row,kinds);answers.append(row)
        print(p.name,p.policy,'checks',ep['checks'],'tail',ep['tail'],'clocks',c['guest_clocks'])
save(E/'equivalent.json',answers)
