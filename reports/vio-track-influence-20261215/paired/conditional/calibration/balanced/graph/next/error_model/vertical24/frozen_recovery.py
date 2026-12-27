"""Measure incremental tilt rejection by the locked profile using the recovery protocol."""
import recovery
from finalist import *
def variants(a):
    for k in ['pre','post','y']:yield k,a[k]
    y=corrected(a,'half')
    yield 'vertical',y
    yield 'delay',corrected(a,'delay')
    o=observations(a,y)
    h,_=history(a,clipped(o),Options(unc=2.),nlag=4)
    yield 'joint',aggregate(y,h,4)
    yield 'fixed',aggregate(y,history(a,o,Options(prior='fixed'),nlag=4)[0],4)
def run(count):
    folder=root/'final_response';folder.mkdir(exist_ok=True)
    inputs=[load(n,v) for v in ['main','wide'] for n in routes]
    cache={(a['ds'],a['variant']):dict(variants(a)) for a in inputs}
    old=recovery.estimator
    recovery.estimator=variants
    try:
        for k in range(count):
            for case in ('pitch','roll','bump','turn','gyro','acc','accwalk','timing','mixed'):
                for a in inputs:
                    n,v=a['ds'],a['variant'];path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    seed=int.from_bytes(hashlib.sha256(f'cal-{n}-{case}-{k}'.encode()).digest()[:4],'little')
                    z=damaged(a,case,seed)
                    rows=recovery.record(a,cache[n,v],z,case,k)
                    ref=read(root/'recovery'/path.name)
                    for x,y in zip(rows[:3],ref[:3]):
                        np.testing.assert_allclose(x['ape'],float(y['ape']),rtol=0.,atol=2.e-8)
                    write(path,rows)
                print(k,case,flush=True)
    finally:recovery.estimator=old
if __name__=='__main__':run(64)
