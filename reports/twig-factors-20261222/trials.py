"""Paired sensitivity to clocks, thermal drift, white noise, calibration and turn gain."""
import os,time,json,math,sys
from clocks import *
from fresh_run import fresh
from contextlib import redirect_stdout
import io
from scipy.signal import lfilter
ROUTES=FOUR+SPOT
ARMS=['raw','prior','online']
def design(n,j):
    # Antithetic draws. All arms get the same sensor history.
    m=ROUTES.index(n)
    sign=1 if j%2==1 else -1
    seed=220000+(j-1)//2*10+m
    rng=np.random.default_rng(seed)
    mode=['clock','constant','turn','drift','white','mixed'][((j-1)//2)%6]
    active=lambda key:float(mode==key or mode=='mixed')*sign
    tau=active('clock')*rng.uniform(1,6)
    bias=active('constant')*rng.uniform(.01,.06)
    gain=active('turn')*rng.uniform(.001,.005)
    sigma=active('drift')*rng.uniform(.01,.05)
    time_constant=rng.uniform(3.,60.)
    white=active('white')*rng.uniform(.02,.2)
    if not j:mode='clean';tau=bias=gain=sigma=white=0.
    return dict(draw=j,scenario=mode,seed=seed,skew_ms=tau,bias_dps=bias,gain=gain,drift_dps=sigma,tau_s=time_constant,white_dps=white)
def change(a,info):
    s=a['stamps'];w=a['rates'];up=-a['T'][:3,1]
    rng=np.random.default_rng(info['seed']+7000)
    phi=np.exp(-np.median(np.diff(s))/info['tau_s'])
    eps=rng.normal(size=len(s))
    drift=lfilter([np.sqrt(1.-phi**2)],[1.,-phi],eps,zi=[phi*rng.normal()])[0]
    projected=np.einsum('ij,j->i',w,up)
    extra=np.deg2rad(info['bias_dps']+info['drift_dps']*drift+info['white_dps']*rng.normal(size=len(s)))
    a['rates']=w+(projected*info['gain']+extra)[:,None]*up
    # Positive perturbation = timestamps assigned too late. Sensor values stay paired.
    a['stamps']=s+info['skew_ms']*.001
def perturb(n,a,config,arm,stats):
    change(a,config)
    if arm=='raw':stats['clock_ms']=0.
    elif arm=='prior':
        a['stamps']-=FIX;stats['clock_ms']=1000*FIX
    elif arm=='online':
        t=a['t'];s=a['stamps'];w=a['rates'];f=a['acc']
        obs=np.load('optical/'+n+'.npz')['pnp'][:,:3]
        lag=delay(t,s,w,obs)[:,0]
        a['stamps'],a['rates'],a['acc']=retime(t,s,w,f,lag)
        stats['clock_ms']=lag[-1]*1000
    else:raise ValueError(arm)
def execute(n,j):
    name=Path('sensitivity')/f'{n}-{j:04d}.csv'
    if name.exists():return read(name)
    info=design(n,j);rows=[];begin=time.perf_counter()
    for arm in ARMS:
        stats={}
        if not j and arm!='online':
            row=read(f"rebuild/{n}-{'base'if arm=='raw'else 'image'}.csv")[0]
            stats['clock_ms']=0. if arm=='raw'else FIX*1000
        else:
            def hook(a):perturb(n,a,info,arm,stats)
            with redirect_stdout(io.StringIO()):
                row=fresh(n,arm,savepath='sensitivity' if not j else '',perturb=hook)
        rows.append(dict(row,model=arm,**info,**stats))
    for r in rows:
        assert int(r['poses'])==int(rows[0]['poses'])and int(r['paired'])==int(rows[0]['paired'])
        r['pct']=100*(float(r['ape'])/float(rows[0]['ape'])-1)
    save(name.with_suffix('.tmp'),rows);name.with_suffix('.tmp').replace(name)
    print(time.strftime('%H:%M:%S'),n,j,info['scenario'],np.round([float(r['ape'])for r in rows],4),round(time.perf_counter()-begin,2),flush=True)
    return rows
if __name__=='__main__':
    Path('sensitivity').mkdir(exist_ok=True)
    until=float(os.environ.get('STOP_AT','inf'))
    for j in range(int(sys.argv[1])+1):
        for n in ROUTES:
            if time.time()>until-55 or Path('sensitivity/STOP').exists():sys.exit(0)
            execute(n,j)
