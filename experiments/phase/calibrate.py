"""Take a new holdout interval well after both prior calibration windows."""
import os, sys
from frontend import E, width, read
from fold import prior
from measure import train, b


def calibrate(host, early):
    pre=read(E/'pre.json')
    assert pre['individual_pinning'] and pre['cores']==sorted(os.sched_getaffinity(0)) and len(pre['cores'])==width
    before=prior(early)
    assert b.spec['drain']==4 and b.spec['warm']>=8192
    assert b.START==b.spec['reset']+b.spec['warm']
    # Keep both preceding joint samples. Grow the observation horizon
    # geometrically without turning the timed trials into calibration input.
    earlier=read(before/'calibration.json')
    assert earlier['host']==host and earlier['warm']==2*b.spec['warm']
    b.spec['warm']=4*earlier['warm']
    b.START=b.spec['reset']+b.spec['warm']
    train(host)
    assert (E/'layout.txt').read_bytes()==(before/'layout.txt').read_bytes()
    for app in b.APPS:
        old,new=(read(folder/(app+'.json')) for folder in (before,E))
        assert old['source']==new['source'] and old['argv'][:-1]==new['argv'][:-1]
        assert old['width']==new['width']==width and old['stats'][:3]==new['stats'][:3]
        for desc in (old,new):
            assert desc['diff']['n']==1 and desc['diff']['packets']==desc['diff']['checks']>0
            assert desc['env']['DIFFTEST_N']=='1' and desc['env']['GSIM_DIFF_BATCH']=='0'
        assert int(old['env']['PH_STOP'])<=int(new['env']['PH_FIRST'])
    b.save(E/'calibration.json',dict(early=early,host=host,warm=b.spec['warm'],apps=b.APPS))


if __name__=='__main__':calibrate(*sys.argv[1:])
