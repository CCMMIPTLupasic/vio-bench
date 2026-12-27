"""Inject known nonconstant timestamp errors and carry them to packet scale and APE.
No extra search over diffusion coefficients. Same drift models as clock_experiments.
"""
from transfer import estimate
from reproduce import *
from signals import save,CAL
import fresh_run,os,io,sys,time
from clock_paths import posterior
from contextlib import redirect_stdout
ROUTES=FOUR+SPOT+['easy2','road1','plaza']
MODES=['median','constant','walk','mixture']
def run(n,mode,sign,prior):
    file=Path('drift_control')/f'{n}-{mode}-{sign}.csv'
    if file.exists():return read(file)
    a=observations(n);t=a['t'];s=a['stamps']
    ss=(s-t[0])/np.ptp(t)
    err=dict(clean=np.zeros_like(ss),ramp=np.clip(ss,0.,1.),jump=np.clip((ss-.5)*np.ptp(t)/.2,0.,1.),pulse=np.sin(2*np.pi*ss))[mode]*.004*sign
    s2=s+err
    assert np.all(np.diff(s2)>0)
    vis=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    q,_=posterior(t,s2,a['rates'],vis)
    fresh_run.data=observations
    fresh_run.FRAMES=Path('external/frames') if n in NEW else Path(os.environ.get('TWIG_FRAMES','../twig-scale-night-20261221/frames'))
    rows=[]
    for j,key in enumerate(MODES):
        def modify(b):
            if key=='median':b['stamps']=s2-prior
            else:b['stamps'],b['rates'],b['acc']=retime(t,s2,a['rates'],a['acc'],q[:,j-1]*.001)
        with redirect_stdout(io.StringIO()):
            val=fresh_run.fresh(n,key,savepath='',perturb=modify)
        if mode=='clean' and j<2:
            before=next(r for r in read('transfer.csv')if r['route']==n and r['model']==('median'if j==0 else 'online'))
            np.testing.assert_allclose(float(before['ape']),float(val['ape']),atol=2.e-5)
        rows.append(dict(val,scenario=mode,sign=sign))
    assert len({r['paired']for r in rows})==1
    save(file.with_suffix('.tmp'),rows);file.with_suffix('.tmp').replace(file)
    print(time.strftime('%H:%M:%S'),n,mode,sign,np.round([r['ape']for r in rows],4),flush=True)
    return rows
def aggregate(rows):
    save('drift_check.csv',rows)
    summary=[]
    for mode in ('clean','ramp','jump','pulse'):
        for family,subset in [('cars',FOUR),('spot',ROUTES[4:]),('all',ROUTES)]:
            v=[r for r in rows if r['scenario']==mode and r['route']in subset]
            x=np.array([float(r['ape'])for r in v]).reshape(-1,4)
            for j,tag in enumerate(MODES):
                delta=x[:,j]/x[:,0]
                summary.append(dict(scenario=mode,family=family,method=tag,n=len(x),wins=sum(delta<1),
                    vs_fixed=100*np.expm1(np.mean(np.log(delta))),vs_online=100*np.expm1(np.mean(np.log(x[:,j]/x[:,1])))))
    save('drift_summary.csv',summary)
if __name__=='__main__':
    Path('drift_control').mkdir(exist_ok=True)
    end=float(os.environ.get('STOP_AT','inf'))
    prior=np.median([estimate(k)[-1] for k in CAL])
    rows=[]
    for mode in ('clean','ramp','jump','pulse'):
        for sign in ([1]if mode=='clean'else [1,-1]):
            for n in ROUTES:
                if time.time()>end-85:sys.exit()
                rows.extend(run(n,mode,sign,prior))
    aggregate(rows)
