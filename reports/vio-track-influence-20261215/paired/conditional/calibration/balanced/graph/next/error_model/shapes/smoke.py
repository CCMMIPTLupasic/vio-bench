from models import *
from protected import replay_curve
from trajectory import trial
from score import score
from summary import one
x=np.linspace(-.75,.75,600)
for kind,c in zip(models,[[.008,0,0],[0,.04,0],[-.008,.04,0],[.008,.04,-.03]]):
    np.testing.assert_allclose(solve(x,predict(c,x),kind),c,atol=2.e-5)
for n in ['rosario','winter']:
    a=load(n,'main')
    if n=='rosario':
        p,y,h,_,_=replay_curve(a,'linear',True)
        np.testing.assert_allclose(p,np.load(folder.parent/'rosario-main-checked.npz')['p'],rtol=0.,atol=2.e-7)
        p,y,h,_,_=replay_curve(a,'quad',True)
        target=one(read('rosario-main-gain.csv'),gate=1,model='quad')
    else:
        p,y,_,_=trial(a,graph(a),'prop','raw')
        target=one(read('winter-main-ape.csv'),mode='raw',model='prop')
    r,_=score(n,a,p,y)
    assert abs(r['ape']-float(target['ape']))<2.e-7
print('Synthetic fits and stream checks passed')
