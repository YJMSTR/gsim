"""The last speculative position must not rely on the blocked head's acquire."""
from network import Network, E, save
from synth import frontier


def case(distance, same, local):
    # Publisher 0, consumer A, independent fillers, then consumer B of the same release.
    n = distance+2
    raw = dict(lanes=[[[0,1]],[[i,1] for i in range(1,n)]],waits=[2,2],ops=[])
    for i in range(n):
        a = int(i>1)
        b = a + int(i in (1,n-1))
        mask = (1<<(64-distance)) if local and i==n-1 else 0
        raw['ops'].append([i,a,b,2 if i==0 else 0,mask,0])
    rows = [dict(node=0,llc='2,5'),dict(node=0,llc='2,5' if same else '7,11')]
    def trim():
        return frontier(Network(raw,[1]*n,[{}]*n,set()),rows)
    protected = same or (distance<=16 and not local)
    output = trim()
    assert output['waits']==([2,2] if protected else [2])
    assert output['ops'][0][3]==2 and output['ops'][1][2]==1
    # A credit not carried by any retained predecessor must remain, even at distance 17.
    raw['waits']=[]
    for op in raw['ops']:
        op[1]=op[2]=0
    raw['ops'][-1][5]=1
    assert trim()['ops'][-1][5]==1
    raw['ops'][1][5]=1
    assert trim()['ops'][-1][5]==int(protected)
    return dict(distance=distance,same_llc=same,explicit_local=local,retained=protected)


if __name__=='__main__':
    cases=[case(d,same,mask) for d in (1,16,17,33,34) for same in (True,False)
           for mask in ((True,False) if d<=16 else (False,))]
    save(E/'boundaries.json',cases)
    print('PASS',len(cases),'boundary cases: token, last publication and covered / uncovered state')
