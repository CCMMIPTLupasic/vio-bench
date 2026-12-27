"""One global parameter domain. Select on 100-point runs, audit on 121.
Both use the same routes. This is a sensitivity test, not an independent test set.
"""
from joint_window import *
from scipy.stats import qmc
import itertools,time
def configs():
    yield 'nominal',Options()
    for k0,vals in dict(span=[1.,2.,4.,6.,10.],angle=[.0005,.0015,.006,.012],
                     tilt=[0.,.001,.004,.008],vel=[.005,.01,.04,.08],
                     velrel=[0.,.005,.01],sig=[.01,.02,.04,.06],
                     unc=[0.,.5,1.5,2.],gyro=[.0005,.003,.01,1.],
                     accel=[.04,.08,.2,.4],ba=[.01,.05,.3,.6],bg=[.0002,.001,.01,.04],
                     prior=['diag','isotropic','fixed']).items():
        for v in vals:yield f'{k0}_{v}',replace(Options(),**{k0:v})
    limits=dict(span=(1.,8.),angle=(.001,.009),tilt=(.0004,.006),vel=(.008,.06),
                velrel=(.0004,.008),sig=(.012,.05),unc=(.55,1.8),gyro=(.0008,.005),
                accel=(.055,.3),ba=(.025,.4),bg=(.0003,.012))
    for j,w in enumerate(qmc.Sobol(len(limits),seed=147).random_base2(8)):
        opt={k:lo*(hi/lo)**t for (k,(lo,hi)),t in zip(limits.items(),w)}
        yield 'joint'+str(j),Options(**opt)
def scan():
    specs=list(configs());write('specs.csv',[dict(model=k,**asdict(c)) for k,c in specs])
    instances=[]
    for v,n in itertools.product(['main','wide'],routes):
        a=load(n,v);y=combined(a,metric=None)
        instances.append((a,y,observations(a,y)))
    p=root/'scan';p.mkdir(exist_ok=True)
    for k,c in specs:
        path=p/(k+'.csv')
        if path.exists():continue
        start=time.perf_counter();rows=[]
        for a,y,o in instances:
            out=solve_all(a,o,c)
            for tag,turn in [('full',1.),('step',0.)]:
                z=apply(y,out,turn=turn)
                rows.append(dict(config=k,**evaluate(a,z,tag)))
        write(path,rows);print(k,'%.2f'%(time.perf_counter()-start),flush=True)
def pick():
    cases=list(itertools.product(['main','wide'],routes))
    controls=read('controls.csv')
    metrics=('ape','p95','end','vector10','step10')
    def mat(rows):
        dic={(r['variant'],r['ds']):r for r in rows}
        return np.array([[float(dic[t][k]) for t in cases] for k in metrics])
    ref=mat([r for r in controls if r['model']=='checked'])
    allrows=[];names=[]
    for p in sorted((root/'scan').glob('*.csv')):
        rows=read(p)
        for tag in ['full','step']:
            allrows.append(mat([r for r in rows if r['model']==tag]))
            names.append((p.stem,tag))
    data=np.array(allrows);d=data/ref[None,:,:]-1.
    def cost(idx):
        a,p,e,v,s=(d[:,j,idx] for j in range(5))
        return a.mean(1)+.6*np.maximum(0,a.max(1))+.12*p.mean(1)+.15*v.mean(1)+.1*s.mean(1)
    rank=cost(np.arange(6))
    idx=np.argsort(rank)
    results=[dict(config=names[j][0],tag=names[j][1],rank=rank[j],dev=d[j,0,:6].mean(),
                 worst=d[j,0,:6].max(),second=d[j,0,6:].mean(),worst2=d[j,0,6:].max(),
                 **{v+'_'+n:value for (v,n),value in zip(cases,data[j,0])}) for j in idx]
    write('selection.csv',results)
    for row in results[:5]:print(row['config'],row['tag'],'%.2f/%.2f'%(100*row['dev'],100*row['second']),np.round(list(row.values())[7:13],4))
    folds=[]
    # Keep both FoMo seasons and both ROVER runs together.
    for family,test in [('M3ED',[0]),('FoMo',[1,2]),('Rosario',[3]),('ROVER',[4,5])]:
        training=np.setdiff1d(np.arange(6),test)
        best=np.argmin(cost(training))
        for i in test:
            folds.append(dict(family=family,ds=routes[i],config=names[best][0],tag=names[best][1],
                          base=ref[0,i],ape=data[best,0,i],change=d[best,0,i],
                          base2=ref[0,i+6],ape2=data[best,0,i+6],change2=d[best,0,i+6]))
    write('folds.csv',folds)
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:scan()
    pick()
