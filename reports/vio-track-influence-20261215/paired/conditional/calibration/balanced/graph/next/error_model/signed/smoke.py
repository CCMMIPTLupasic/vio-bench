from models import *
from protected import replay_curve
from audit import one
from score import score
for n,gate in [('rosario',True),('winter',False)]:
    a=load(n,'main')
    p,y,*_=replay_curve(a,'signed',gate)
    result,_=score(n,a,p,y)
    target=one(read(n+'-main-results.csv'),run='gated' if gate else 'forced',model='signed')
    for metric in ('ape','end'):assert abs(result[metric]-float(target[metric]))<2.e-6
print('Signed replays matched on Rosario and winter FoMo.')
