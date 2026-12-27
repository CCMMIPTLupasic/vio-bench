"""Rejection of known disturbances for the separate error-state observer."""
from error_state import *
from recovery_summary import collect
import recovery
def configs():
    yield 'nominal',Noise()
    # Nearby round values and the original selected point.
    for name in ['fit-241','fit-109','fit-033']:
        cfg=next(c for k,c in candidates_es() if k==name)
        yield name,cfg
    c=Noise(span=8.,smooth=.5,sigma=.004,walk=.014,gyro0=.002,gyrow=.00002,acc0=.005,accw=.001,tau=180.,bound=.065,ref=5.)
    yield 'round',c
    yield 'round_cap',replace(c,bound=.05)
    yield 'round_no_bias',replace(c,gyro0=1.e-6,gyrow=1.e-6,acc0=1.e-5,accw=1.e-5)
    yield 'round_short',replace(c,span=5.)
def estimators(a):
    z=prep(a)
    for k in ['pre','post','y']:yield k,a[k]
    yield 'vertical',corrected(a,'half')
    yield 'joint',compute(a,'half','bounded')
    for key,c in params:
        d,state=predict_es(a,z,c)
        y=rotate(a['post'],d)
        yield key,y
        if key in ['fit-241','round','round_cap','round_no_bias','round_short']:
            o=clipped(observations(a,y))
            h,_=history(a,o,Options(unc=2.),nlag=4)
            yield key+'-joint',aggregate(y,h,4)
params=list(configs())
def run(count):
    folder=root/'bias_response';folder.mkdir(exist_ok=True)
    inputs=[load(n,v) for v in ['main','wide'] for n in routes]
    cache={(a['ds'],a['variant']):dict(estimators(a)) for a in inputs}
    clean=[evaluate(a,y,k) for a in inputs for k,y in cache[a['ds'],a['variant']].items()]
    write('es-clean.csv',clean)
    old=recovery.estimator
    recovery.estimator=estimators
    try:
        for k in range(count):
            for case in ('pitch','roll','bump','turn','gyro','acc','accwalk','timing','mixed'):
                for a in inputs:
                    n,v=a['ds'],a['variant'];path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    seed=int.from_bytes(hashlib.sha256(f'cal-{n}-{case}-{k}'.encode()).digest()[:4],'little')
                    z=damaged(a,case,seed)
                    rows=recovery.record(a,cache[n,v],z,case,k)
                    ref=read(root/'final_response'/path.name)
                    for x,y in zip(rows[:4],ref[:4]):np.testing.assert_allclose(x['ape'],float(y['ape']),rtol=0.,atol=2.e-8)
                    write(path,rows)
                print(k,case,flush=True)
    finally:recovery.estimator=old
    collect('bias_response')
if __name__=='__main__':run(64)
