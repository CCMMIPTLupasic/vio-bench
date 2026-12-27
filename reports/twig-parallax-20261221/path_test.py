from full_est import *
from diagnostics import load_runs
from prior import value
from robust_turn import RobustTurn
from stress import adjust
def evaluate(n,variants,fields,refcheck=True):
    rows=[]
    for f in [0,.25,.5,.75]:
        k=2*int(f*(len(variants[fields[0]])//2))
        tags=['reference']+fields if refcheck and not f else fields
        conf=[(m,RobustTurn(rate_correction=value()))for m in tags]
        inc={m:variants['base' if m=='reference' else m][k:]for m in tags}
        r=solve_part(n,f,conf,variants=inc,seeds=range(421,429) if not f else [421]);rows+=r
        for row in r:
            if row['model']=='reference':
                v=next(float(b['ape'])for b in read('additional')if b['model']=='continuous' and b['route']==n and b['start']=='0' and int(b['seed'])==row['seed'])
                np.testing.assert_allclose(row['ape'],v,atol=1.e-7,rtol=0.)
        print(n,f,np.round([np.mean([v['ape'] for v in r if v['model']==m]) for m,_ in conf],5),flush=True)
    return rows
def stress(n,variants,fields):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    w=get_weights(t,z)
    rows=[]
    for gain in [-.01,.01]:
        vals=[]
        for tag in fields:
            other,klt=adjust(ref,variants[tag],gain)
            us,tr=poses(other,klt,RobustTurn(rate_correction=value()))
            h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
            inp=dict(a,poses=us)
            est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
            path=run(inp,t,est,w)
            m=score(ref,path);cnt,v=independent(ref,path)
            assert m['paired']==cnt and abs(m['ape']-v)<1.e-6
            vals.append(v)
            rows.append(dict(route=n,model=tag,test='joint',gain=gain,**m))
        print(n,'stress',gain,np.round(vals,4),flush=True)
    return rows
def task(n):
    v=load_runs(n)
    return evaluate(n,v,['isotropic','parallel','gyro'])
def taskstress(n):
    return stress(n,load_runs(n),['isotropic','parallel'])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        routes=['city','sand','ponds','summer','m3ed','winter','rosario']
        save('parallax_runs.csv',sum(pool.map(task,routes),[]))
        save('parallax_stress.csv',sum(pool.map(taskstress,routes),[]))
