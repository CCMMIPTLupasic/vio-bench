from phase import *
from restart import stereo
def reset(n,f):
    w=Replay(n,[421]);j=int((len(w.t)-1)*f);k=j*2
    ix=w.a['at'].searchsorted(w.t[j])
    for key in ('native','poses','gyro'):w.a[key]=w.a[key][k:]
    for key in ('log','cov'):w.a[key]=w.a[key][j:]
    for key in ('at','head'):w.a[key]=w.a[key][ix:]
    for key in ('pre','native','gyro'):w.ref[key]=w.ref[key][k:]
    w.ref['live']=w.ref['live'][ix:]
    w.t=w.t[j:];w.groups=w.groups[j:];w.raw=w.raw[k:]
    fit=dict(np.load(OLD/f'fits/{n}-fit.npz'))
    w.a['s']=stereo(w.t[1:],{l:x[j:]for l,x in fit.items()})
    w.w={421:get_weights(w.t,np.load(OLD/f'features/{n}.npz')['z'][j:])}
    w.expected={421:next(float(r['ape'])for r in read(OLD/'additional.csv')if r['route']==n and r['model']=='continuous' and float(r['start'])==f and r['seed']=='421')}
    w.b=poses(w.ref,np.load(OLD/f'result/{n}-angles.npz')['base'][k:],RobustTurn(rate_correction=gain()))[0]
    return w,k
def experiment(n,f):
    w,k=reset(n,f);w.evaluate('base');fit=json.load(open('fit.json'))['far']
    p=np.load('pairs/'+n+'.npz')['matches']
    glob=[p[(p[:,1]-p[:,0])==1]]
    for i in range(1,8):glob.append(np.load('shift/'+n+str(i)+'.npz')['matches'])
    obs=[]
    for phase in range(8):
        offset=(phase+k)//8;xx=glob[(phase+k)%8].copy()
        xx[:,:2]-=offset
        rows=inputs(n,w.ref,w.b,w.K,w.T,w.raw,phase,xx)
        obs+=rows
    for model in ['mixture','gyro']:
        d=np.array([change(r,'far',fit,model)for r in obs])/8.
        w.evaluate(model,spin(w.b,obs,d))
    for r in w.results:r.update(start=f,pct=100*(r['ape']/w.expected[421]-1))
    return w.results
def task(n):
    rows=sum([experiment(n,f)for f in [.25,.5,.75]],[])
    save('trace/'+n+'-restart.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('restarts.csv',sum(pool.map(task,['sand','ponds','m3ed','city']),[]))
