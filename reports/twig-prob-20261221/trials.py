from calibrate import load_obs,CAL,ROUTES,json,np,save
from probabilistic import estimate,YawTurn
from full_est import solve_part,ProcessPoolExecutor
from pathlib import Path
from robust_turn import RobustTurn
from prior import value
def data(n,f=0):
    c=json.load(open('parameters.json'))
    all_obs=load_obs(n)
    k=2*int(f*(len(all_obs['dt'])//2))
    o={name:v[k:]for name,v in all_obs.items() if name not in ('truth','pre','graph')}
    raw=np.load('result/'+n+'-epi.npz')['gyro'][k:]
    return o,raw,c
def models(n,f,tags):
    o,raw,c=data(n,f)
    out=[]
    for mode in tags:
        if mode=='standard':
            turn=RobustTurn(rate_correction=value())
        else:
            anchor=mode.startswith('anchor_');name=mode.replace('anchor_','')
            m=estimate(o,c,name)
            rates=m[:,0]-(o['old'] if anchor else 0.)
            turn=YawTurn(rates,raw,anchor)
        out.append((mode,turn))
    return out
def one(n):
    config=models(n,0,['standard','prior','joint','independent','plain','zero','fixed','ou','anchor_joint'])
    rows=solve_part(n,0,config)
    for r,(_,t) in zip(rows,config):r['end']=np.rad2deg(t.angle)
    save('runs/'+n+'.csv',rows)
    print(n,np.round([x['ape']for x in rows],4),flush=True)
    return rows
if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('pilot.csv',sum(pool.map(one,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
