"""Exploratory post-hoc controls. Same CAL, same PnP, no reference for fitting."""
from transfer import estimate
from reproduce import *
from signals import save,CAL
import fresh_run,trials,time,os,io,sys
from contextlib import redirect_stdout
def control(n,j,typical):
    filename=Path('timing_controls')/f'{n}-{j:04d}.csv'
    if filename.exists():return read(filename)
    info=trials.design(n,j)
    fresh_run.data=observations
    if n in NEW:fresh_run.FRAMES=Path('external/frames')
    else:fresh_run.FRAMES=Path(os.environ.get('TWIG_FRAMES','../twig-scale-night-20261221/frames'))
    rows=[]
    for arm in (['raw','median','online'] if n in NEW else ['median']):
        stats={}
        def hook(a):
            if arm=='median':
                trials.change(a,info)
                a['stamps']-=typical
                stats['clock_ms']=typical*1e3
            else:trials.perturb(n,a,info,arm,stats)
        with redirect_stdout(io.StringIO()):
            val=fresh_run.fresh(n,arm,savepath='',perturb=hook)
        rows.append(dict(val,**info,**stats))
    save(filename.with_suffix('.tmp'),rows);filename.with_suffix('.tmp').replace(filename)
    print(time.strftime('%H:%M:%S'),n,j,np.round([r['ape']for r in rows],3),flush=True)
    return rows
def aggregate():
    groups=[]
    for j in range(1,217):
        if (j-1)%12 not in [0,1,10,11]:continue
        if not all(Path(f'timing_controls/{n}-{j:04d}.csv').exists()for n in trials.ROUTES):break
        if not all(Path(f'sensitivity/{n}-{j:04d}.csv').exists()for n in trials.ROUTES[:6]):break
        block=[]
        for n in trials.ROUTES:
            r=read(f'timing_controls/{n}-{j:04d}.csv')
            if n not in NEW:r+=read(f'sensitivity/{n}-{j:04d}.csv')
            assert len({(x['paired'],x['poses'],x['seed'],x['skew_ms'])for x in r})==1
            base,fixed,online=[float(next(z for z in r if z['model']==k)['ape'])for k in ('raw','median','online')]
            block.append(dict(route=n,draw=j,seed=r[0]['seed'],mode=r[0]['scenario'],paired=r[0]['paired'],skew_ms=r[0]['skew_ms'],raw=base,fixed=fixed,online=online,change=100*(online/fixed-1)))
        groups.extend(block)
    if not groups:return
    g=groups[:len(groups)//36*36]
    if not g:return
    save('controls.csv',g)
    out=[]
    for label,subset in [('cars',trials.ROUTES[:4]),('spot',trials.ROUTES[4:6]),('new',trials.ROUTES[6:]),('all',trials.ROUTES)]:
        for mode in ('clock','mixed','all'):
            d=[r for r in g if r['route']in subset and(mode=='all'or r['mode']==mode)]
            u=np.array([r['change']for r in d])
            out.append(dict(set=label,mode=mode,n=len(u),wins=(u<0).sum(),median=np.median(u),geo=100*np.expm1(np.mean(np.log1p(u/100))),p10=np.percentile(u,10),p90=np.percentile(u,90)))
    save('control_summary.csv',out)
if __name__=='__main__':
    Path('timing_controls').mkdir(exist_ok=True)
    trials.ROUTES=trials.ROUTES+['easy2','road1','plaza']
    if 'summary'in sys.argv:aggregate();sys.exit()
    end=float(os.environ.get('STOP_AT','inf'))
    typical=np.median([estimate(k)[-1] for k in CAL])
    print('Median',typical,flush=True)
    for j in range(1,217):
        if (j-1)%12 not in [0,1,10,11]:continue
        for n in trials.ROUTES:
            if time.time()>end-20:aggregate();sys.exit()
            control(n,j,typical)
        if j%12==0:aggregate()
    aggregate()
