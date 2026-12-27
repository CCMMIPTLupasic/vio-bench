"""Non-deployable comparisons. Oracle scale and temporally rearranged cues."""
from extended import *
from scipy.optimize import minimize_scalar
import csv
def constant(a,t,value):
    q=np.full_like(t,value)
    return capped(a,np.c_[t,q,q],'guard')[0]
def sim_scale(a,p):
    # Apply a single scale to IMU positions only. Same rotation, lever and timestamps.
    def cost(s):
        v=p.copy();v[:,1:4]=s*(p[:,1:4]-p[0,1:4])
        return e.score(a,v)['ape']
    opt=minimize_scalar(cost,method='bounded',bounds=(.6,1.4),options={'xatol':1.e-7})
    return opt.x,opt.fun
def controls(n):
    path=Path(f'oracle-{n}.csv')
    if path.exists():return
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    t=f['t'];t=t[:len(a['post'][2::2])]
    cue=np.column_stack([get_cues(f['t'],f,.20,b)[:len(t)] for b in (.30,0.)])
    rows=[]
    def record(label,param,p):
        r=e.score(a,p)
        rows.append(dict(route=n,tag=label,x=param,ape=r['ape'],along=r['along10'],across=r['across10']))
        return r['ape']
    y,s=capped(a,np.c_[t,cue],'soft')
    e.validate(y,np.load('paths/'+n+'-release-extended20.npz')['p'])
    record('base',0.,a['live']);record('new',0.,y)
    for k,p in [('scale_base',a['live']),('scale_new',y)]:
        x,v=sim_scale(a,p);u=p.copy();u[:,1:4]*=x;assert abs(record(k,x,u)-v)<1.e-7
    mu=np.mean(s[:,-1]);record('mean',mu,constant(a,t,mu))
    for k in (1,3,5,10,20,30):
        z=np.searchsorted(t,t-k,side='right')-1
        q=np.where(z[:,None]>=0,cue[z],0.)
        record('delay',k,capped(a,np.c_[t,q],'soft')[0])
    record('reverse',0.,capped(a,np.c_[t,cue[::-1]],'soft')[0])
    record('noimu',0.,capped(a,np.c_[t,cue],'guard')[0])
    record('free',0.,capped(a,np.c_[t,cue],'unlocked')[0])
    for step in range(-40,41):
        x=step*.005;p=constant(a,t,x)
        if step==0:e.validate(p,a['live'])
        record('constant',x,p)
    x=min((r['ape'],r['x']) for r in rows if r['tag']=='constant')[1]
    result=minimize_scalar(lambda v:e.score(a,constant(a,t,v))['ape'],method='bounded',bounds=(max(-.20,x-.005),min(.20,x+.005)),options={'xatol':.00001})
    xo=min([x,result.x],key=lambda v:e.score(a,constant(a,t,v))['ape'])
    record('oracle',xo,constant(a,t,xo))
    for k in range(1,100):
        shift=round(len(t)*k/100.)
        record('shift',shift,capped(a,np.c_[t,np.roll(cue,shift,axis=0)],'soft')[0])
    save(str(path),rows)
    print(time.strftime('%H:%M:%S'),n,'oracle',round(xo,5),round(result.fun,3),flush=True)
def summary():
    grid=[];out=[]
    for n in routes:
        data=list(csv.DictReader(open('oracle-'+n+'.csv')))
        def find(tag):return np.array([float(r['ape']) for r in data if r['tag']==tag])
        m=find('new')[0];b=find('base')[0]
        grid.append(find('constant')/b)
        x=np.array([float(r['x']) for r in data if r['tag']=='constant'])
        out.append(dict(route=n,base=b,new=m,sim_base=find('scale_base')[0],sim_new=find('scale_new')[0],mean=find('mean')[0],noimu=find('noimu')[0],free=find('free')[0],optimum=find('oracle')[0],constant_pct=100*next(float(r['x']) for r in data if r['tag']=='oracle'),reverse=find('reverse')[0],delay10=find('delay')[3],shift_med=np.median(find('shift')),shift_better=int(sum(find('shift')<m-1.e-9))))
    for i,r in enumerate(out):
        train=np.arange(len(routes))!=i
        for label,idx in [('all',train),('m3ed',train&(np.arange(len(routes))<4))]:
            k=np.log(np.array(grid)[idx]).mean(0).argmin()
            r['shared_'+label]=r['base']*grid[i][k];r['shared_pct_'+label]=100*x[k]
    save('oracle.csv',out)
if __name__=='__main__':
    for n in routes:controls(n)
    summary()
