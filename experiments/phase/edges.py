"""Directed safety checks under the PI's existing offline admission guard."""
import sys
from frontend import E,X,OUT,read,run,sha,width
from fold import prior,src

stage=sys.argv[1]
selection=read(prior(stage)/'selection.json')
assert width==16 and sha(X/stage/'burst')==selection['hashes']['burst']
run('compiler-test',[sys.executable,'-Bu',src/'test_burst.py',X/stage/'burst'])
run('race-build',['clang++-23','-std=c++17','-pthread','-O3','-march=znver4',src/'test_spindle.cpp','-o','edge'])
run('race-test',['timeout','10',OUT/'edge'])
for key in ('compiler','race'):
    print(key,(OUT/(key+'-test.log')).read_text(),flush=True)
