from full_est import *
from signals import observations
from stress import adjust
def controls(o):
    old=np.nan_to_num(o['old'])
    def gate(x):
        return AdaptiveTurn(x[:,1],x[:,0]-old,True)
    return [('static',gate(estimate(o,diffusion=0.))),('slow',gate(estimate(o,tau=5.)))]
def repeat(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        obs=read_obs(n)
        k=2*int(f*(len(obs['dt'])//2))
        conf=controls(read_obs(n,k))
        r=solve_part(n,f,conf,seeds=range(421,429) if not f else [421]);rows+=r
        print(n,f,np.round([np.mean([v['ape'] for v in r if v['model']==m]) for m,_ in conf],5),flush=True)
    save('result/'+n+'-controls.csv',rows)
    return rows
def stress_run(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    groups=np.split(o['rows'],o['cut'][:-1])
    w=get_weights(t,z)
    rows=[]
    b=np.load('result/'+n+'-epi.npz')
    for gain in [-.01,.01]:
        other,klt=adjust(ref,inc,gain)
        obs=observations(b['gyro'],ref['pre'],other['native'],ref['gyro'],ref['stamps'],ref['acc'],klt,b['epi'])
        vals=[]
        for tag,policy in configs(obs)[1:]+controls(obs):
            us,tr=poses(other,klt,policy)
            h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
            inp=dict(a,poses=us)
            est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
            path=run(inp,t,est,w)
            m=score(ref,path);cnt,v=independent(ref,path)
            assert m['paired']==cnt and abs(m['ape']-v)<1.e-6
            vals.append(v)
            rows.append(dict(route=n,model=tag,test='joint',gain=gain,**m))
        print(n,'stress',gain,np.round(vals,4),flush=True)
    save('result/'+n+'-joint.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        routes=['sand','ponds','summer','city','m3ed','winter','rosario']
        save('controls.csv',sum(pool.map(repeat,routes),[]))
        save('joint.csv',sum(pool.map(stress_run,routes),[]))
