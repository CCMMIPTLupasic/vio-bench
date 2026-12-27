"""Perturb only the graph angular rate seen by the gain estimator."""
from angular import *
from tools.native_joint.turn_gain import TurnGain
from run_stream import replay
from score import score
import sys
def simulate(n):
    a=load(n,'main')
    ref=np.load(root/(n+'-main-combined.npz'))
    original=TurnGain.observe
    results=[]
    for d in (-.05,.05,-.03,.03):
        def perturb(self,pose,raw):
            old=len(self.history)
            original(self,pose,raw)
            if len(self.history)>old:
                g,e=self.history[-1]
                e[1]+=d*(e[1]+g[1])
        TurnGain.observe=perturb
        try:
            for tag in ('turn','checked'):
                p,y,h=replay(a,'balanced-turn' if tag=='turn' else 'balanced-turn-check')
                np.testing.assert_array_equal(p[:,0],ref['p'][:,0])
                count=np.count_nonzero(h[:,-1])
                target=next(r for r in csv.DictReader(open('stress.csv')) if r['case']=='graph' and r['ds']==n and float(r['delta'])==d and r['method']==tag)
                assert count==int(target['active'])
                if not count:np.testing.assert_allclose(p,ref['p'],atol=1.e-7,rtol=0.)
                q,_=score(n,a,p,y)
                results.append(dict(ds=n,delta=d,method=tag,updates=count,ape=q['ape'],end=q['end']))
        finally:
            TurnGain.observe=original
        print(n,d,*[round(r['ape'],4) for r in results[-2:]],flush=True)
    save('fault-'+n+'.csv',results)
if __name__=='__main__':simulate(sys.argv[1])
